"""Validate/reset the lift environment and run a bounded PPO smoke test."""

import argparse
import csv
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from lift_task import LiftTask
from lift_task_v2 import LiftTaskV2
from lift_task_v3 import LiftTaskV3, curriculum_hold
from lift_task_v4 import EVAL_SEEDS, GAMMA, HoldCurriculum, LiftTaskV4, START_HOLD_S
from lift_task_v5 import LiftTaskV5, PULL_MAX_N
from lift_task_v6 import DEFAULT_TAU_MS, TAUS_MS, LiftTaskV6
from lift_task_v7 import LiftTaskV7
from lift_task_v8 import LiftTaskV8
from lift_v8e_training import V8EOptions
from lift_bc_targets import read_bc_provenance
from lift_v5_training import BestLiftCheckpoint, LiftV5Curriculum, PPO_DEFAULTS, REPORT_SEEDS, linear_lr
from lift_v7_rules import VALIDATION_SEEDS
import lift_search


TASKS = {"v1": LiftTask, "v2": LiftTaskV2, "v3": LiftTaskV3, "v4": LiftTaskV4,
         "v5": LiftTaskV5, "v6": LiftTaskV6, "v7": LiftTaskV7, "v8": LiftTaskV8}
TAU_REPORT = Path(__file__).with_name("tau-sweep-v6.json")


def env_class(version):
    from lift_env import LiftEnv, LiftEnvV2, LiftEnvV3, LiftEnvV4, LiftEnvV5, LiftEnvV6, LiftEnvV7, LiftEnvV8
    return {"v1": LiftEnv, "v2": LiftEnvV2, "v3": LiftEnvV3, "v4": LiftEnvV4,
            "v5": LiftEnvV5, "v6": LiftEnvV6, "v7": LiftEnvV7, "v8": LiftEnvV8}[version]


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


def check(out, physics_only=False, version="v1", task_options=None):
    task_options = task_options or {}
    if not physics_only:
        from stable_baselines3.common.env_checker import check_env
        check_env(env_class(version)(**task_options), warn=True)
    env = TASKS[version](**task_options)
    obs, _ = env.reset(np.random.default_rng(33), {"randomize": False})
    assert obs.shape == env.observation_shape and np.isfinite(obs).all()
    rows = []
    for _ in range(env.end_tick):
        t = env.k * env.period
        obs, reward, done, truncated, info = env.step(np.zeros(env.action_shape, dtype=np.float32))
        rows.append({"time_s": t, "reward": reward, **info})
        if done or truncated:
            break
    start = 1. + env.baseline[4] + .15
    length = lift_search.WIN if lift_search.WIN > 0. else env.baseline[5]
    scored = [r for r in rows if start <= r["time_s"] <= start + length]
    baseline = lift_search.rollout(env.baseline, post=env.end_tick * env.period - 1.8)
    cap = np.array([r["right_cap_N"] for r in scored])
    shoe = np.array([r["right_shoe_N"] for r in scored])
    zero = {"fell": rows[-1]["fell"], "cap_mean": float(cap.mean()) if len(cap) else None,
            "shoe_mean": float(shoe.mean()) if len(shoe) else None,
            "unloaded_s": float(lift_search._longest(cap < 5.) * env.period),
            "final_caps": env.caps.tolist(), "replanted": rows[-1]["replanted"],
            "unloaded_seated_s": rows[-1]["unloaded_seated_s"],
            "peak_signed_clearance_mm": max((r["clearance_mm"] for r in scored), default=None)}
    result = {"check_env": "not run" if physics_only else "pass", "script": baseline, "zero_action": zero,
              "zero_action_return": sum(r["reward"] for r in rows)}
    if hasattr(env, "shoe_gap_ticks"):
        result["shoe_gap_ticks"] = env.shoe_gap_ticks
    if version != "v1":
        result["reward_sums"] = rows[-1]["reward_sums"]
        result["mean_abs_pull_N"] = rows[-1]["mean_abs_pull_N"]
        np.testing.assert_allclose(sum(result["reward_sums"].values()), result["zero_action_return"])
        randomized_check(env, out)
    if version in ("v3", "v4", "v5", "v6", "v7", "v8"):
        result["phases"] = list(dict.fromkeys(r["phase"] for r in rows))
        result["hold_goal_s"] = rows[-1]["hold_goal_s"]
        if version == "v8":
            from validate_v8 import check_phase_machine
        elif version == "v7":
            from validate_v7 import check_phase_machine
            result["pull_tau_ms"] = env.pull_tau_ms
        elif version == "v6":
            from validate_v6 import check_phase_machine
            result["pull_tau_ms"] = env.pull_tau_ms
        elif version == "v5":
            from validate_v5 import check_phase_machine
        elif version == "v4":
            from validate_v4 import check_phase_machine
        else:
            from validate_v3 import check_phase_machine
        result["phase_checks"] = check_phase_machine(env)
    save(out / "env-check.json", result)
    save(out / "zero-action-trace.json", rows)
    print(json.dumps(result), flush=True)
    if version in ("v5", "v6", "v7", "v8"):
        # The filtered policy adjustment should leave zero-action feedforward reproducible.
        env.reset(np.random.default_rng(33), {"randomize": False})
        for row in rows:
            obs, reward, done, truncated, info = env.step(np.zeros(env.action_shape, dtype=np.float32))
            assert obs.shape == env.observation_shape and np.isfinite(obs).all()
            assert reward == row["reward"] and info == {k: v for k, v in row.items() if k not in ("time_s", "reward")}
        assert done and not truncated
        if version == "v8" and task_options.get("bias_profile"):
            return
        assert not info["fell"] and info["replanted"]
    assert baseline["fell"] == zero["fell"]
    np.testing.assert_allclose(zero["final_caps"], baseline["final_caps"], atol=8.)
    np.testing.assert_allclose([zero["cap_mean"], zero["shoe_mean"]],
                               [baseline["cap_mean"], baseline["shoe_mean"]], atol=3.)
    assert abs(zero["unloaded_s"] - baseline["unloaded_s"]) <= env.period * 1.01


def randomized_check(env, out):
    cases = []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        obs, _ = env.reset(rng)
        assert obs.shape == env.observation_shape and np.isfinite(obs).all()
        score = 0.
        fixed_height = env.lift_height
        for _ in range(env.end_tick):
            action = rng.uniform(-1., 1., env.action_shape)
            obs, reward, done, truncated, info = env.step(action)
            assert obs.shape == env.observation_shape and np.isfinite(obs).all()
            assert np.isfinite(reward) and np.isfinite(list(info["reward_components"].values())).all()
            assert env.lift_height == fixed_height
            if isinstance(env, LiftTaskV5):
                assert 0. <= info["filtered_pull_N"] <= PULL_MAX_N
            score += reward
            if done or truncated:
                break
        assert done or truncated
        np.testing.assert_allclose(sum(info["reward_sums"].values()), score)
        cases.append({"seed": seed, "ticks": env.k, "return": score, **info})
    save(out / "randomized-check.json", cases)


def evaluate(model, env, seeds=None, observation_width=None):
    outcomes = []
    v4 = isinstance(env.task, LiftTaskV4)
    for seed in seeds if seeds is not None else (EVAL_SEEDS if v4 else range(701, 713)):
        obs, _ = env.reset(seed=seed)
        score = 0.
        while True:
            action, _ = model.predict(obs[:observation_width], deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            score += reward
            if done or truncated:
                if observation_width is not None:
                    info["clear_seated_hold_s"] = env.task.best_hold_ticks * env.task.period
                outcomes.append({"seed": seed, "return": score, **info})
                break
    result = {"mean_return": float(np.mean([r["return"] for r in outcomes])),
              "replants": sum(r["replanted"] for r in outcomes),
              "successes": sum(r["is_success"] for r in outcomes), "cases": outcomes}
    if "phase" in outcomes[0]:
        for key in ("hold_reached", "hold_met", "place_reached", "place_qualified", "recovery_reached"):
            result[key] = sum(r[key] for r in outcomes)
        result["hold_goal_s"] = outcomes[0]["hold_goal_s"]
    if v4:
        result.update(
            falls=sum(r["fell"] for r in outcomes),
            target_replants=sum(r["target_replanted"] for r in outcomes),
            hold_times_at_replant_s=[r["hold_time_at_replant_s"] for r in outcomes if r["replanted"]],
            cap_up_timeouts=sum(r["reward_sums"]["cap_up_timeout"] < 0. for r in outcomes),
        )
    if isinstance(env.task, LiftTaskV5):
        result["mean_pull_slew_rms_N_s"] = float(np.mean([r["pull_slew_rms_N_s"] for r in outcomes]))
        result["mean_pull_N"] = float(np.mean([r["mean_abs_pull_N"] for r in outcomes]))
    return result


INIT_FROM = None


def warm_start(model, path):
    """Copy policy weights, zero-padding columns for appended observation features."""
    import torch
    from stable_baselines3 import PPO
    old = PPO.load(path, device="cpu").policy.state_dict(); new = model.policy.state_dict()
    for k, w in old.items():
        if k not in new: continue
        if new[k].shape == w.shape:
            new[k] = w.clone()
        elif new[k].dim() == 2 and new[k].shape[0] == w.shape[0] and new[k].shape[1] > w.shape[1]:
            pad = torch.zeros_like(new[k]); pad[:, :w.shape[1]] = w; new[k] = pad
        else:
            raise ValueError(f"cannot warm-start {k}: {tuple(w.shape)} -> {tuple(new[k].shape)}")
    model.policy.load_state_dict(new)
    print(f"warm-started from {path}")


def train(out, workers, steps, version="v1", eval_every=0, abort_at=0, require_replant=False,
          ppo_config=None, task_options=None):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
    env_type = partial(env_class(version), **(task_options or {}))
    v6 = version == "v6"
    v5 = version in ("v5", "v6")
    v4 = version in ("v4", "v5", "v6")
    if v4:
        save(out / "config.json", {"version": version, "shoe_gap_ticks": (task_options or {}).get("shoe_gap_ticks", 0)})
    phased = version in ("v3", "v4", "v5", "v6")
    monitor_keys = ("unloaded_seated_s", "replanted", "fell", "is_success")
    phase_keys = ("hold_reached", "hold_met", "place_reached", "place_qualified", "recovery_reached")
    if phased:
        monitor_keys += ("phase", "hold_goal_s", *phase_keys)
    if v4:
        monitor_keys += ("target_replanted", "hold_time_at_replant_s")
    if v5:
        monitor_keys += ("pull_slew_rms_N_s",)
        defaults = {**PPO_DEFAULTS, "learning_rate": 3e-4, "final_learning_rate": 3e-5} if v6 else PPO_DEFAULTS
        config = {**defaults, **(ppo_config or {})}
        save(out / "ppo-config.json", config)
        if v6:
            save(out / "task-config.json", task_options or {"pull_tau_ms": DEFAULT_TAU_MS})
        ppo_kwargs = config.copy()
        ppo_kwargs["learning_rate"] = linear_lr(ppo_kwargs["learning_rate"], ppo_kwargs.pop("final_learning_rate"))
    else:
        ppo_kwargs = dict(n_steps=128, batch_size=workers * 16, n_epochs=5, ent_coef=.002)

    class LiftMetrics(BaseCallback):
        next_eval = eval_every
        hold_goal = START_HOLD_S if v4 else curriculum_hold(0)
        stop_reason = None
        total_replants = 0
        total_target_replants = 0

        def __init__(self):
            super().__init__()
            self.curriculum = LiftV5Curriculum() if v5 else HoldCurriculum() if v4 else None
            self.selector = BestLiftCheckpoint() if v5 else None
            self.rollback_events = []
            self.ppo_diagnostics = {"approx_kl": None, "clip_fraction": None}

        def _on_rollout_start(self):
            if v6:
                self.capture_ppo_diagnostics()

        def capture_ppo_diagnostics(self):
            for key in self.ppo_diagnostics:
                value = self.logger.name_to_value.get(f"train/{key}")
                if value is not None:
                    self.ppo_diagnostics[key] = float(value)

        def record_v5_eval(self, primary, step, label, model):
            # Ranking and rollback always compare the same 0.15 s task.
            assessment.set_hold_goal(START_HOLD_S)
            selection = dict(primary) if primary["hold_goal_s"] == START_HOLD_S else evaluate(model, assessment)
            held_out = evaluate(model, assessment, REPORT_SEEDS)
            improved, rollback = self.selector.record(selection, step)
            if improved:
                model.save(out / "best.zip")
                (out / "best-eval.json").write_text(
                    json.dumps({"steps": step, **selection}, indent=2), encoding="utf-8")
            if rollback:
                event = {"steps": step, "successes": selection["successes"],
                         "best_successes": self.selector.best["successes"],
                         "best_step": self.selector.best_step, "checkpoint": "best.zip"}
                self.rollback_events.append(event)
                with (out / "rollback.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(event) + "\n")
                print(f"Rollback flagged at {step:,}; retained best.zip from {self.selector.best_step:,}", flush=True)
            diagnostics = self.ppo_diagnostics if v6 else {}
            save(out / f"heldout-{label}.json", {"steps": step, **held_out, **diagnostics})
            return {"selection_015": selection, "best_step": self.selector.best_step,
                    "rollback_flagged": rollback}

        def _on_step(self):
            ended = [info for info, done in zip(self.locals["infos"], self.locals["dones"]) if done]
            if ended:
                for key in ("unloaded_seated_s", "replanted", "fell", "is_success"):
                    self.logger.record_mean(f"lift/{key}", float(np.mean([info[key] for info in ended])))
                if version != "v1":
                    for info in ended:
                        for key, value in info["reward_sums"].items():
                            self.logger.record_mean(f"reward_sums/{key}", value)
                        self.logger.record_mean("lift/mean_abs_pull_N", info["mean_abs_pull_N"])
            if phased:
                for info in ended:
                    self.total_replants += int(info["replanted"])
                    for phase in LiftTaskV3.phases:
                        self.logger.record_mean(f"phase_final/{phase}", float(info["phase"] == phase))
                    for key in phase_keys:
                        self.logger.record_mean(f"lift/{key}", float(info[key]))
                    if v4:
                        self.total_target_replants += int(info["target_replanted"])
                        self.logger.record_mean("lift/target_replanted", float(info["target_replanted"]))
                        if info["replanted"]:
                            self.logger.record_mean("lift/hold_time_at_replant_s", info["hold_time_at_replant_s"])
                    if v5:
                        self.logger.record_mean("lift/pull_slew_rms_N_s", info["pull_slew_rms_N_s"])
                goal = self.hold_goal if v4 else curriculum_hold(min(self.num_timesteps, steps - 1))
                if self.next_eval and self.num_timesteps >= self.next_eval:
                    assessment.set_hold_goal(self.hold_goal)
                    metrics = evaluate(self.model, assessment)
                    metrics.update(steps=self.num_timesteps, training_replants=self.total_replants)
                    if v6:
                        metrics.update(self.ppo_diagnostics)
                    for key in ("replants", "successes", "mean_return", "hold_goal_s", *phase_keys):
                        self.logger.record(f"eval/{key}", metrics[key])
                    if v4:
                        goal = self.curriculum.update(metrics["target_replants"], metrics["falls"])
                        metrics.update(next_hold_goal_s=goal, training_target_replants=self.total_target_replants)
                        if v5:
                            metrics.update(consecutive_gate_passes=self.curriculum.pass_streak)
                            metrics.update(self.record_v5_eval(metrics, self.num_timesteps,
                                                               f"{self.next_eval:07d}", self.model))
                            for key in ("mean_pull_N", "mean_pull_slew_rms_N_s", "rollback_flagged"):
                                self.logger.record(f"eval/{key}", metrics[key])
                        else:
                            metrics["consecutive_low_evals"] = self.curriculum.low_evals
                        for key in ("target_replants", "falls", "cap_up_timeouts", "next_hold_goal_s"):
                            self.logger.record(f"eval/{key}", metrics[key])
                        self.logger.dump(self.num_timesteps)
                        print(f"Target-qualified {metrics['target_replants']}/{len(EVAL_SEEDS)}, "
                              f"falls {metrics['falls']}, next hold {goal:.2f} s", flush=True)
                    save(out / f"eval-{self.next_eval:07d}.json", metrics)
                    self.model.save(out / f"ppo-{self.next_eval:07d}.zip")
                    print(f"Eval at {self.num_timesteps:,}: {metrics['replants']}/{len(metrics['cases'])} replants "
                          f"at a {self.hold_goal:.2f} s hold goal", flush=True)
                    evaluated_at = self.next_eval
                    self.next_eval += eval_every
                    if abort_at and evaluated_at == abort_at and metrics["replants"] == 0:
                        self.stop_reason = f"Zero held-out replants at {abort_at:,} steps"
                        self.logger.dump(self.num_timesteps)
                        return False
                if goal != self.hold_goal:
                    self.hold_goal = goal
                    self.training_env.env_method("set_hold_goal", goal)
            return True

    torch.set_num_threads(1)
    env = VecMonitor(SubprocVecEnv([env_type] * workers, start_method="spawn"),
                     filename=str(out / "train.monitor.csv"),
                     info_keywords=monitor_keys)
    assessment = env_type()
    if v4:
        assessment.task.sample_above_goal = False
    try:
        model = PPO("MlpPolicy", env, device="cpu", seed=33, gamma=GAMMA,
                    tensorboard_log=str(out / "tensorboard"), verbose=1,
                    policy_kwargs={"log_std_init": -.5} if version != "v1" else None, **ppo_kwargs)
        if INIT_FROM:
            warm_start(model, INIT_FROM)
        before = evaluate(model, assessment)
        metrics = LiftMetrics()
        if v5:
            before.update(metrics.record_v5_eval(before, 0, "before", model))
        if v6:
            before.update(metrics.ppo_diagnostics)
        save(out / "before.json", before)
        start = perf_counter()
        model.learn(total_timesteps=steps, callback=metrics, log_interval=5)
        elapsed = perf_counter() - start
        model.save(out / "ppo-smoke.zip")
        if phased:
            assessment.set_hold_goal(metrics.hold_goal)
        after = evaluate(model, assessment)
        if v6:
            metrics.capture_ppo_diagnostics()
            after.update(metrics.ppo_diagnostics)
        with (out / "train.monitor.csv").open(encoding="utf-8") as stream:
            next(stream)
            returns = [float(row["r"]) for row in csv.DictReader(stream)]
        result = {"steps": model.num_timesteps, "workers": workers, "elapsed_s": elapsed,
                  "steps_per_s": model.num_timesteps / elapsed, "completed_episodes": len(returns),
                  "first_50_mean_return": float(np.mean(returns[:50])),
                  "last_50_mean_return": float(np.mean(returns[-50:])),
                  "before": before, "after": after}
        if phased:
            result.update(training_replants=metrics.total_replants, stop_reason=metrics.stop_reason)
            if require_replant and after["replants"] == 0:
                result["stop_reason"] = f"Smoke gate failed: 0/{len(after['cases'])} held-out replants"
        if v4:
            result["training_target_replants"] = metrics.total_target_replants
        if v5:
            result.update(best_step=metrics.selector.best_step, rollback_events=metrics.rollback_events)
        save(out / "smoke-result.json", result)
        print(json.dumps({k: v for k, v in result.items() if k not in ("before", "after")},
                         indent=2), flush=True)
        print(f"Paired deterministic return {before['mean_return']:.3f} -> {after['mean_return']:.3f}", flush=True)
        if result.get("stop_reason"):
            raise SystemExit(result["stop_reason"])
    finally:
        assessment.close()
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "physics", "train"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--version", choices=(*TASKS, "v10", "v12"), default="v1")
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--abort-no-replant-at", type=int, default=0)
    parser.add_argument("--require-replant", action="store_true")
    parser.add_argument("--init-from", type=Path, default=None, help="warm-start from a trained PPO zip")
    parser.add_argument("--bias-profile", type=Path, help="v8 measured joint-bias JSON")
    parser.add_argument("--v8e", action="store_true", help="opt into v8e PPO; v8 physics is unchanged")
    parser.add_argument("--v8g-gate", type=Path, help="opt into oracle coordinates with a passing v8g gate JSON")
    parser.add_argument("--snapshot-pool", type=Path, help="v8h: frozen v8g snapshot pool (lift_v8h.py pool)")
    parser.add_argument("--snapshot-mix", default="0.5,0.25,0.25", help="v8h: full,lift-onset,mid-hold start weights")
    parser.add_argument("--no-lcb-stop", action="store_true", help="v8h: only the fall guard may stop early")
    std_args = parser.add_mutually_exclusive_group()
    std_args.add_argument("--init-std", type=float, help="replace the BC checkpoint std (v8e default 0.10)")
    std_args.add_argument("--init-std-from-demos", action="store_true",
                          help="use active target std from the BC checkpoint's sibling .npz")
    parser.add_argument("--critic-warmup-steps", type=int, help="freeze actor during initial v8e rollouts")
    parser.add_argument("--bc-beta", type=float, help="v8e initial mean-anchor weight")
    parser.add_argument("--bc-beta-min", type=float, help="v8e mean-anchor floor")
    parser.add_argument("--bc-decay-steps", type=int, help="v8e mean-anchor decay after critic warm-up")
    parser.add_argument("--pull-tau-ms", type=int, choices=TAUS_MS, help="override v6 pull-filter tau")
    parser.add_argument("--shoe-gap-ticks", type=int, help="consecutive out-of-band shoe ticks to bridge (v4–v8 default 0, v10 fixed 1)")
    parser.add_argument("--reference-profile", type=Path, help="v9 scripted reference override for v8")
    parser.add_argument("--curriculum-falls-allowed", type=int, help="maximum validation falls for promotion (v7/v8 default 0, v10 fixed 2)")
    parser.add_argument("--tau-sweep", type=Path, help="v6 tau-selection JSON (defaults to the standard sweep output)")
    parser.add_argument("--next-goal-probability", type=float, help="v10 probability of sampling the next unearned goal")
    parser.add_argument("--hold-goal-bonus", type=float, help="v10 optional one-shot hold bonus (default 0)")
    parser.add_argument("--start-distance", type=int,
                        help="v12 initial earned distance in millimetres")
    parser.add_argument("--residual-ema", type=float, help="v12 motor EMA weight on each new action (0 disables)")
    parser.add_argument("--action-rate-all", type=float, help="v12 all-phase raw action-rate penalty weight")
    parser.add_argument("--torso-rate", type=float, help="v12 clamped squared torso-rate penalty weight")
    parser.add_argument("--strict-step", action="store_true", help="v12 decoupled forward and lateral landing gate")
    reach = parser.add_mutually_exclusive_group()
    reach.add_argument("--reach-by-touchdown", action="store_true", help="v12 finish hold-first reach in early descent")
    reach.add_argument("--reach-ticks", type=int, help="v12 hold-first reach duration in control ticks (default 25)")
    parser.add_argument("--reach-reward", type=float, default=0.,
                        help="v12 forward shaping as a multiple of the nominal landing bonus")
    parser.add_argument("--carry-authority", type=float, default=0.,
                        help="v12 extra residual span in radians on three swing joints after the seated hold")
    parser.add_argument("--rungs", type=int, nargs="+", help="v12 increasing list of curriculum distances in mm")
    parser.add_argument("--rsi-pool", type=Path, help="v10 locally built reference-state pool")
    parser.add_argument("--rsi-mix", type=float, help="v10 probability of a reference-state reset (default 0.5 with pool)")
    parser.add_argument("--rsi-final-mix", type=float, help="v10 optional probability at end of training")
    parser.add_argument("--shrink-perturb", type=float, nargs=2, metavar=("LAMBDA", "SIGMA"),
                        help="v10 scale copied actor/critic weights and add Gaussian noise")
    parser.add_argument("--reset-last-layers", action="store_true", help="v10 keep fresh actor and critic output heads")
    for key, default in PPO_DEFAULTS.items():
        parser.add_argument("--" + key.replace("_", "-"), type=type(default),
                            help=f"v5/v6 PPO override (v5 default {default})")
    args = parser.parse_args()
    if args.version == "v12":
        from train_v12 import run

        if args.reach_ticks is not None and args.reach_ticks < 1:
            parser.error("--reach-ticks must be positive")
        if args.start_distance is None:
            args.start_distance = args.rungs[0] if args.rungs else 5 if args.strict_step else 0
        args.rsi_mix = .25 if args.rsi_mix is None else args.rsi_mix
        args.next_goal_probability = .25 if args.next_goal_probability is None else args.next_goal_probability
        run(args, parser)
        return
    if args.start_distance is not None:
        parser.error("--start-distance requires v12")
    if args.strict_step:
        parser.error("--strict-step requires v12")
    if args.reach_by_touchdown:
        parser.error("--reach-by-touchdown requires v12")
    if args.reach_ticks is not None:
        parser.error("--reach-ticks requires v12")
    if args.reach_reward or args.rungs is not None:
        parser.error("--reach-reward and --rungs require v12")
    if args.carry_authority:
        parser.error("--carry-authority requires v12")
    if any(value is not None for value in (args.residual_ema, args.action_rate_all, args.torso_rate)):
        parser.error("motor EMA and smoothing reward options require v12")
    if args.version == "v10":
        from lift_v10 import run

        run(args, parser)
        return
    if any(getattr(args, key) is not None for key in
           ("next_goal_probability", "hold_goal_bonus", "rsi_pool", "rsi_mix", "rsi_final_mix", "shrink_perturb")
           ) or args.reset_last_layers:
        parser.error("goal sampling, hold bonus, reference starts and plasticity options require v10")
    if args.shoe_gap_ticks is None:
        args.shoe_gap_ticks = 0
    if args.curriculum_falls_allowed is None:
        args.curriculum_falls_allowed = 0
    if args.reference_profile:
        if args.version != "v8" or args.snapshot_pool:
            parser.error("--reference-profile requires v8 without a legacy snapshot pool")
        from lift_reference_v9 import read_profile

        try:
            read_profile(args.reference_profile)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(str(exc))
    if (not 0 <= args.curriculum_falls_allowed <= len(VALIDATION_SEEDS)
            or (args.curriculum_falls_allowed and (args.mode != "train" or args.version not in ("v7", "v8")))):
        parser.error("--curriculum-falls-allowed must be 0–120 and positive values require v7/v8 training")
    if args.shoe_gap_ticks < 0 or (args.shoe_gap_ticks and args.version in ("v1", "v2", "v3")):
        parser.error("--shoe-gap-ticks must be nonnegative; positive values require v4–v8")
    if args.snapshot_pool and args.shoe_gap_ticks:
        parser.error("v8h snapshot training uses the archived gap-0 task")
    v8e_overrides = {key: getattr(args, key) for key in
                     ("init_std", "critic_warmup_steps", "bc_beta", "bc_beta_min", "bc_decay_steps")
                     if getattr(args, key) is not None}
    if args.init_std_from_demos:
        v8e_overrides["init_std_from_demos"] = True
    if (args.v8e and (args.version != "v8" or args.mode != "train")) or (v8e_overrides and not args.v8e):
        parser.error("v8e options require train --version v8 --v8e")
    if args.snapshot_pool and not args.v8g_gate:
        parser.error("--snapshot-pool requires --v8g-gate (v8h starts from the gated v8g policy)")
    if args.v8g_gate and (not args.v8e or args.init_std_from_demos):
        parser.error("--v8g-gate requires v8e training with a scalar initial std")
    try:
        v8e = V8EOptions(**v8e_overrides) if args.v8e else None
    except ValueError as exc:
        parser.error(str(exc))
    if args.version in ("v7", "v8") and args.mode == "train" and args.eval_every == 0:
        args.eval_every = 100_000
    elif args.version in ("v4", "v5", "v6") and args.mode == "train" and args.eval_every == 0:
        args.eval_every = 250_000
    global INIT_FROM
    INIT_FROM = args.init_from
    gated = args.eval_every or args.abort_no_replant_at or args.require_replant
    if gated and (args.version not in ("v3", "v4", "v5", "v6", "v7", "v8") or args.mode != "train"):
        parser.error("evaluation gates require v3–v8 train mode")
    if args.version in ("v7", "v8") and (args.abort_no_replant_at or args.require_replant):
        parser.error("v7/v8 stopping uses validation LCB")
    v8g = None
    if args.version == "v8" and args.mode == "train":
        if not args.bias_profile or not args.init_from:
            parser.error("v8 training requires --bias-profile and --init-from")
        try:
            if args.v8g_gate:
                from lift_v8g import require_gate

                v8g = require_gate(args.v8g_gate, args.init_from, args.bias_profile, args.shoe_gap_ticks)
            else:
                read_bc_provenance(args.init_from, args.bias_profile)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(str(exc))
    if args.bias_profile and args.version != "v8":
        parser.error("bias profiles require v8")
    ppo_config = {key: getattr(args, key) for key in PPO_DEFAULTS if getattr(args, key) is not None}
    if ppo_config and (args.version not in ("v5", "v6") or args.mode != "train"):
        parser.error("PPO overrides require v5 or v6 train mode")
    task_options = {}
    if args.reference_profile:
        task_options["reference_profile"] = args.reference_profile
    if args.version in ("v4", "v5", "v6", "v7", "v8"):
        task_options["shoe_gap_ticks"] = args.shoe_gap_ticks
    if args.version == "v6":
        tau = args.pull_tau_ms
        report = args.tau_sweep or TAU_REPORT
        if tau is None and (args.tau_sweep or args.mode == "train" or report.is_file()):
            try:
                tau = json.loads(report.read_text(encoding="utf-8"))["selected_tau_ms"]
            except (OSError, KeyError, ValueError) as exc:
                parser.error(f"cannot read v6 tau selection from {report}: {exc}")
            if tau not in TAUS_MS:
                parser.error(f"no eligible v6 tau in {report}")
        task_options["pull_tau_ms"] = DEFAULT_TAU_MS if tau is None else tau
    elif args.version in ("v7", "v8"):
        if args.pull_tau_ms not in (None, 0) or args.tau_sweep:
            parser.error("v7/v8 use a fixed 0 ms pull filter")
        if args.bias_profile:
            task_options["bias_profile"] = args.bias_profile
    elif args.pull_tau_ms is not None or args.tau_sweep:
        parser.error("pull tau options require v6 or v7")
    if min(args.eval_every, args.abort_no_replant_at) < 0 or (
        args.abort_no_replant_at and (not args.eval_every or
                                     args.abort_no_replant_at % args.eval_every or
                                     args.abort_no_replant_at > args.steps)
    ):
        parser.error("abort step must be a scheduled evaluation within the training budget")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.mode in ("check", "physics"):
        check(args.out, physics_only=args.mode == "physics", version=args.version, task_options=task_options)
    elif args.version in ("v7", "v8"):
        from lift_v7_train import train_v7
        train_v7(args.out, args.workers, args.steps, args.eval_every, args.init_from, args.bias_profile, v8e, v8g,
                 args.snapshot_pool, tuple(float(x) for x in args.snapshot_mix.split(',')), not args.no_lcb_stop,
                 shoe_gap_ticks=args.shoe_gap_ticks, curriculum_falls_allowed=args.curriculum_falls_allowed,
                 reference_profile=args.reference_profile)
    else:
        train(args.out, args.workers, args.steps, args.version, args.eval_every,
              args.abort_no_replant_at, args.require_replant, ppo_config, task_options)


if __name__ == "__main__":
    main()
