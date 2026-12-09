"""Parallel fixed-seed evaluation and PPO training for lift v7."""

import json
from dataclasses import asdict
from functools import partial
from time import perf_counter

import numpy as np

from lift_gaussian import MEAN_BOUND_WEIGHT, gaussian_mean
from lift_v8e_training import FallGuard
from lift_v5_training import PPO_DEFAULTS
from lift_v7_rules import INITIAL_GOAL, TEST_SEEDS, VALIDATION_SEEDS, PPOStage, ValidationRules, assist_at, wilson_lcb


def evaluate_parallel(model, pool, seeds, goal, track_raw=False, action_noise=None, per_action_saturation=False):
    n = pool.num_envs
    for i in range(n):
        pool.env_method("assign_cases", seeds[i::n], goal, indices=i)
    observations = pool.reset()
    returns = np.zeros(n)
    cases = {}
    if track_raw:
        shape = (n, model.action_space.shape[0] - 1)
        raw_sum = np.zeros(shape)
        raw_abs = np.zeros(shape)
        raw_outside = np.zeros(shape)
        counts = np.zeros(n, dtype=int)
        active = np.zeros(n, dtype=bool)
    while len(cases) < len(seeds):
        if track_raw or action_noise is not None:
            raw = gaussian_mean(model, observations)
            actions = (action_noise.apply(raw) if action_noise is not None
                       else np.clip(raw, model.action_space.low, model.action_space.high))
        else:
            actions, _ = model.predict(observations, deterministic=True)
        if track_raw:
            motor = raw[active, :-1]
            raw_sum[active] += motor
            raw_abs[active] += np.abs(motor)
            raw_outside[active] += np.abs(motor) > 1.
            counts[active] += 1
        observations, rewards, done, infos = pool.step(actions)
        returns += rewards
        for i in np.flatnonzero(done):
            info = infos[i]
            seed = info["seed"]
            if action_noise is not None:
                action_noise.finish(i, seed)
            if seed in cases:
                raise RuntimeError(f"duplicate evaluation seed {seed}")
            # VecEnv adds a NumPy terminal observation for auto-reset workers.
            cases[seed] = {k: v for k, v in info.items() if k != "terminal_observation"}
            cases[seed]["return"] = float(returns[i])
            if track_raw:
                count = max(1, counts[i])
                cases[seed].update(raw_motor_mean=(raw_sum[i] / count).tolist(),
                                   mean_abs_raw_motor=float(raw_abs[i].mean() / count),
                                   raw_motor_outside_fraction=float(raw_outside[i].mean() / count))
                if per_action_saturation:
                    cases[seed]["raw_motor_outside_by_action"] = (raw_outside[i] / count).tolist()
                raw_sum[i] = raw_abs[i] = raw_outside[i] = 0.
                counts[i] = 0
            returns[i] = 0.
        if track_raw:
            active[:] = [not ended and info.get("phase") in ("lift", "hold")
                         and info.get("lift_window", False) for ended, info in zip(done, infos)]
    rows = [cases[seed] for seed in seeds]
    full = sum(r["target_replanted"] for r in rows)
    result = {
        "hold_goal_s": goal,
        "replants": sum(r["replanted"] for r in rows),
        "successes": full,
        "falls": sum(r["fell"] for r in rows),
        "wilson_lcb": wilson_lcb(full, len(rows)),
        "mean_return": float(np.mean([r["return"] for r in rows])),
        "mean_pull_N": float(np.mean([r["mean_abs_pull_N"] for r in rows])),
        "mean_pull_slew_rms_N_s": float(np.mean([r["pull_slew_rms_N_s"] for r in rows])),
        "max_clear_seated_hold_s": max(r["clear_seated_hold_s"] for r in rows),
        "cases": rows,
    }
    if track_raw:
        result.update(raw_motor_mean=np.mean([row["raw_motor_mean"] for row in rows], axis=0).tolist(),
                      mean_abs_raw_motor=float(np.mean([row["mean_abs_raw_motor"] for row in rows])),
                      raw_motor_outside_fraction=float(np.mean(
                          [row["raw_motor_outside_fraction"] for row in rows])))
        if per_action_saturation:
            result["raw_motor_outside_by_action"] = np.mean(
                [row["raw_motor_outside_by_action"] for row in rows], axis=0).tolist()
    return result


def train_v7(out, workers, steps, eval_every, checkpoint, bias_profile=None, v8e=None, v8g=None,
             snapshot_pool=None, snapshot_mix=None, lcb_stop=True, *, shoe_gap_ticks=0, curriculum_falls_allowed=0,
             reference_profile=None):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    from lift_env import LiftEnvV7, LiftEvalEnvV7, LiftEnvV8, LiftEvalEnvV8
    from lift_task_v4 import GAMMA
    from smoke import save, warm_start

    stage = PPOStage()
    rules = ValidationRules(falls_allowed=curriculum_falls_allowed)
    v8 = bias_profile is not None
    fall_guard = FallGuard() if v8e else None

    class Metrics(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next_eval = eval_every
            self.approx_kl = self.clip_fraction = None
            self.stop_reason = None
            self.assist = 0. if v8 else assist_at(0)
            self.explained_variance = self.grad_norm = None
            self.anchor_loss = 0.
            self.start_counts = {}

        def capture_update(self):
            keys = ("approx_kl", "clip_fraction", "explained_variance") if v8e else ("approx_kl", "clip_fraction")
            for key in keys:
                value = self.logger.name_to_value.get(f"train/{key}")
                if value is not None:
                    setattr(self, key, float(value) if not v8e or np.isfinite(value) else None)
            if v8e and self.model.policy.update_grad_norms:
                policy = self.model.policy
                self.grad_norm = float(np.mean(policy.update_grad_norms))
                self.anchor_loss = float(np.mean(policy.update_anchor_losses)) if policy.update_anchor_losses else 0.
                policy.update_grad_norms.clear()
                policy.update_anchor_losses.clear()

        def apply_stage(self, step, falls=None):
            _, target_kl, entropy = stage.update(step, self.clip_fraction, falls)
            self.model.target_kl, self.model.ent_coef = target_kl, 0. if v8e else entropy

        def _on_rollout_start(self):
            self.capture_update()
            self.apply_stage(self.num_timesteps)
            if v8e:
                self.model.policy.set_rollout_phase(v8e.actor_frozen(self.num_timesteps),
                                                    v8e.beta_at(self.num_timesteps))
            self.assist = 0. if v8 else assist_at(self.num_timesteps)
            training.env_method("set_pull_assist", self.assist)

        def diagnostics(self):
            lr, target_kl, entropy = stage.settings
            report = {"approx_kl": self.approx_kl, "clip_fraction": self.clip_fraction,
                    "learning_rate": lr, "target_kl": target_kl, "ent_coef": entropy,
                    "ppo_switch": stage.switch, "train_assist_N": self.assist,
                    "episode_ends_by_start_type": dict(self.start_counts)}
            if v8e:
                policy = model.policy
                report.update(ent_coef=0., std_by_action=policy.log_std.detach().exp().cpu().tolist(),
                              action_names=action_names, explained_variance=self.explained_variance,
                              grad_norm=self.grad_norm, grad_norm_kind="post_clip_minibatch_mean",
                              anchor_loss=self.anchor_loss, anchor_beta=policy.anchor_beta,
                              actor_frozen=policy.actor_is_frozen, starting_validation_falls=fall_guard.baseline,
                              consecutive_excess_fall_evals=fall_guard.consecutive)
            return report

        def evaluation(self, model, step, label):
            goal = rules.goal
            validation = evaluate_parallel(model, assessment, VALIDATION_SEEDS, goal, track_raw=v8)
            reference = validation if goal == INITIAL_GOAL else evaluate_parallel(
                model, assessment, VALIDATION_SEEDS, INITIAL_GOAL, track_raw=v8)
            improved, stop = rules.record(validation, reference, step)
            stop = stop and lcb_stop  # v8h: only the fall guard may stop the run
            falls_stop = fall_guard.observe(reference["falls"], step) if v8e else False
            # Compare falls at a fixed goal so a curriculum promotion cannot skew the comparison.
            if step:
                self.apply_stage(step, reference["falls"])
            else:
                stage.update(step, falls=reference["falls"])
            report = {"steps": step, "validation": validation,
                      "validation_015": reference if goal != INITIAL_GOAL else None,
                      "next_goal_s": rules.goal, "validation_stale_evals": rules.stale_evals,
                      "best_step": rules.best_step, **self.diagnostics()}
            if v8e and step and (falls_stop or stop):
                self.stop_reason = ("validation falls exceeded twice the step-zero count at two consecutive evaluations"
                                    if falls_stop else "validation LCB did not improve for three evaluations")
                report["stop_reason"] = self.stop_reason
            if improved:
                model.save(out / "best.zip")
                (out / "best-eval.json").write_text(
                    json.dumps({"steps": step, **reference}, indent=2), encoding="utf-8")
            test = evaluate_parallel(model, assessment, TEST_SEEDS, goal, track_raw=v8)
            save(out / f"test-{label}.json", {"steps": step, **test})
            print(f"{step:,} steps | validation {validation['successes']}/{len(VALIDATION_SEEDS)} full, "
                  f"{validation['falls']} falls, LCB {validation['wilson_lcb']:.3f} | "
                  f"test {test['successes']}/{len(TEST_SEEDS)} full at {goal:.2f}s", flush=True)
            return report, falls_stop or stop

        def _on_step(self):
            for info, done in zip(self.locals["infos"], self.locals["dones"]):
                if done:
                    self.logger.record_mean("lift/target_replanted", float(info["target_replanted"]))
                    self.logger.record_mean("lift/fell", float(info["fell"]))
                    self.logger.record_mean("lift/mean_abs_pull_N", info["mean_abs_pull_N"])
                    if "start_type" in info:
                        kind = info["start_type"]
                        self.logger.record_mean(f"start/{kind}/fell", float(info["fell"]))
                        self.logger.record_mean(f"start/{kind}/success", float(info.get("is_success", False)))
                        self.logger.record_mean(f"start/{kind}/replanted", float(info["target_replanted"]))
                        self.start_counts[kind] = self.start_counts.get(kind, 0) + 1
                    for key, val in info["reward_sums"].items():
                        self.logger.record_mean(f"reward_sums/{key}", val)
            self.apply_stage(self.num_timesteps)
            if self.num_timesteps < self.next_eval:
                return True
            label = f"{self.next_eval:07d}"
            report, stop = self.evaluation(self.model, self.num_timesteps, label)
            save(out / f"eval-{label}.json", report)
            self.model.save(out / f"ppo-{label}.zip")
            for key in ("successes", "falls", "wilson_lcb", "mean_pull_N"):
                self.logger.record(f"eval/{key}", report["validation"][key])
            if v8:
                for key in ("mean_abs_raw_motor", "raw_motor_outside_fraction"):
                    self.logger.record(f"eval/{key}", report["validation"][key])
            if v8e:
                for key in ("clip_fraction", "approx_kl", "explained_variance", "grad_norm", "anchor_loss"):
                    if report[key] is not None:
                        self.logger.record(f"eval/{key}", report[key])
                for name, value in zip(report["action_names"], report["std_by_action"]):
                    self.logger.record(f"eval/std/{name}", value)
            if report["validation"]["hold_goal_s"] != rules.goal:
                training.env_method("set_hold_goal", rules.goal)
            self.next_eval += eval_every
            if stop:
                if self.stop_reason is None:
                    self.stop_reason = "validation LCB did not improve for three evaluations"
                return False
            return True

    torch.set_num_threads(1)
    task_options = {"shoe_gap_ticks": shoe_gap_ticks}
    if v8:
        task_options["bias_profile"] = bias_profile
        if reference_profile is not None:
            task_options["reference_profile"] = reference_profile
    training_factory = partial(LiftEnvV8 if v8 else LiftEnvV7, training_pool=True, **task_options)
    assessment_factory = partial(LiftEvalEnvV8 if v8 else LiftEvalEnvV7, track_residual=v8, **task_options)
    if v8g:
        from lift_v8g import oracle_env

        training_factory = partial(oracle_env, LiftEnvV8, training_pool=True, **task_options)
        if snapshot_pool:
            from lift_v8h import make_snapshot_oracle_env
            training_factory = partial(make_snapshot_oracle_env, snapshot_pool, snapshot_mix,
                                       training_pool=True, **task_options)
        assessment_factory = partial(oracle_env, LiftEvalEnvV8, track_residual=True, **task_options)
    training = VecMonitor(SubprocVecEnv([training_factory] * workers, start_method="spawn"),
                          filename=str(out / "train.monitor.csv"),
                          info_keywords=("target_replanted", "fell", "episode_seed", "pull_assist_N"))
    assessment = None
    try:
        assessment = SubprocVecEnv([assessment_factory] * workers, start_method="spawn")
        ppo_kwargs = {key: PPO_DEFAULTS[key] for key in
                      ("n_steps", "batch_size", "n_epochs", "clip_range", "max_grad_norm")}
        _, target_kl, entropy = stage.settings
        policy = "MlpPolicy"
        policy_kwargs = {"log_std_init": -.5}
        exact_init = None
        if v8g:
            from lift_v8g_policy import LiftV8GPolicy

            policy = LiftV8GPolicy
            exact_init = PPO.load(checkpoint, device="cpu")
            policy_kwargs = exact_init.policy_kwargs.copy()
        elif v8e:
            from lift_v8e_policy import LiftV8EPolicy
            policy = LiftV8EPolicy
        elif v8:
            from lift_v8_policy import LiftV8Policy
            policy = LiftV8Policy
        model = PPO(policy, training, device="cpu", seed=33, gamma=GAMMA,
                    learning_rate=stage, target_kl=target_kl, ent_coef=0. if v8e else entropy,
                    tensorboard_log=str(out / "tensorboard"), verbose=1,
                    policy_kwargs=policy_kwargs, **ppo_kwargs)
        if v8g:
            model.v8g_oracle = v8g
        if shoe_gap_ticks:
            model.shoe_gap_ticks = shoe_gap_ticks
        if v8e:
            from lift_task_v8 import LiftTaskV8
            label_task = LiftTaskV8()
            action_names = [label_task.m.actuator(i).name for i in range(label_task.m.nu)] + ["hand_pull"]
            teacher = (exact_init if exact_init is not None else PPO.load(checkpoint, device="cpu")).policy
            teacher.set_training_mode(False)
            teacher.requires_grad_(False)
            model.policy.init_bc_actor(teacher, v8e.std_vector(checkpoint, model.action_space.shape[0]))
            model.policy.set_rollout_phase(v8e.actor_frozen(0), v8e.beta_at(0))
        elif checkpoint:
            warm_start(model, checkpoint)
        training.env_method("set_pull_assist", 0. if v8 else assist_at(0))
        metrics = Metrics()
        config = {"checkpoint": str(checkpoint) if checkpoint else None,
                  "steps": steps, "workers": workers, "eval_every": eval_every,
                  "pull_tau_ms": 0, "shoe_gap_ticks": shoe_gap_ticks,
                  "curriculum_falls_allowed": curriculum_falls_allowed, "validation_seeds": VALIDATION_SEEDS,
                  "test_seeds": TEST_SEEDS, **ppo_kwargs}
        if v8:
            config.update(bias_profile=str(bias_profile), mean_bound_weight=MEAN_BOUND_WEIGHT)
            if reference_profile is not None:
                from lift_task_v8 import policy_digest

                config.update(reference_profile=str(reference_profile), reference_sha256=policy_digest(reference_profile))
        if v8e:
            config.update(v8e=asdict(v8e), action_names=action_names,
                          applied_initial_std=model.policy.log_std.detach().exp().cpu().tolist())
        if v8g:
            config["v8g_oracle"] = v8g
        if snapshot_pool:
            from lift_v8h import digest
            config.update(snapshot_pool=str(snapshot_pool), snapshot_pool_sha256=digest(snapshot_pool),
                          snapshot_mix=list(snapshot_mix), lcb_early_stop=lcb_stop)
        save(out / "config.json", config)
        before, _ = metrics.evaluation(model, 0, "before")
        save(out / "before.json", before)
        start = perf_counter()
        model.learn(total_timesteps=steps, callback=metrics, log_interval=5)
        if v8e:
            metrics.capture_update()
        model.save(out / "ppo-final.zip")
        elapsed = perf_counter() - start
        save(out / "smoke-result.json", {"steps": model.num_timesteps, "best_step": rules.best_step,
                                       "best_validation_lcb": rules.best_lcb,
                                       "stop_reason": metrics.stop_reason,
                                       "elapsed_s": elapsed, "steps_per_s": model.num_timesteps / elapsed,
                                       **metrics.diagnostics()})
    finally:
        if assessment is not None:
            assessment.close()
        training.close()
