"""Train PPO deltas over a frozen v8i actor with expanded motor authority."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from lift_reference_v9 import actuator_authority, encode_delta, read_profile, resolve_goal_dwell
from lift_task_v8 import LiftTaskV8, policy_digest
from lift_v7_rules import VALIDATION_SEEDS, ValidationRules
from lift_v8g import COORDINATES, checkpoint_metadata
from lift_v8kb import GOALS, held_out_seeds, load_manifest, make_training_env, provenance
from lift_v9_env import evaluation_env


def curriculum_goals(initial):
    return tuple(goal for goal in GOALS if goal >= initial)


class AuthorityCounts:
    def __init__(self, limits):
        self.limits = limits
        self.ticks = 0
        self.outside = np.zeros(len(limits), dtype=np.int64)
        self.saturated = np.zeros_like(self.outside)

    def add(self, u):
        magnitude = np.abs(u)
        self.ticks += len(u)
        self.outside += (magnitude > 1. / self.limits).sum(axis=0)
        self.saturated += (magnitude >= 1.).sum(axis=0)

    def report(self):
        return {"samples": self.ticks, "outside_legacy_fraction": (self.outside / max(1, self.ticks)).tolist(),
                "expanded_saturation_fraction": (self.saturated / max(1, self.ticks)).tolist()}


def delta_vec(vec, teacher, limits):
    from gymnasium.spaces import Box
    from stable_baselines3.common.vec_env import VecEnvWrapper

    class DeltaVec(VecEnvWrapper):
        def __init__(self):
            box = Box(-2., 2., shape=(len(limits),), dtype=np.float32)
            super().__init__(vec, action_space=box)
            self.counts = AuthorityCounts(limits)
            self.lift_counts = AuthorityCounts(limits)

        def reset(self):
            self.last_obs = self.venv.reset()
            self.in_lift_window = np.zeros(self.num_envs, dtype=bool)
            return self.last_obs

        def step_async(self, delta):
            base, _ = teacher.predict(self.last_obs, deterministic=True)
            u, executed = encode_delta(base, delta, limits)
            self.counts.add(u)
            self.lift_counts.add(u[self.in_lift_window])
            self.venv.step_async(executed)

        def step_wait(self):
            self.last_obs, reward, done, info = self.venv.step_wait()
            self.in_lift_window = np.array([not ended and row.get("lift_window", False)
                                            for ended, row in zip(done, info)])
            return self.last_obs, reward, done, info

    return DeltaVec()


def exact_arrays(first, second):
    if len(first) != len(second):
        raise RuntimeError("zero-delta gate returned a different number of arrays")
    for a, b in zip(first, second):
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            raise RuntimeError("zero-delta gate changed observations, reward, or termination")


def exact_gate(teacher, args, limits):
    from stable_baselines3.common.vec_env import SubprocVecEnv

    factory = partial(evaluation_env, args.bias_profile, args.reference_profile, trace_state=True)
    expanded = partial(evaluation_env, args.bias_profile, args.reference_profile, authority=True, trace_state=True)
    baseline = SubprocVecEnv([factory] * args.workers, start_method="spawn")
    candidate = None
    try:
        candidate = delta_vec(SubprocVecEnv([expanded] * args.workers, start_method="spawn"), teacher, limits)
        for i in range(args.workers):
            seeds = VALIDATION_SEEDS[i::args.workers]
            for pool in (baseline, candidate):
                pool.env_method("assign_cases", seeds, args.hold_goal, indices=i)
        obs = baseline.reset()
        exact_arrays((obs,), (candidate.reset(),))
        seen = set()
        count = ticks = 0
        zero = np.zeros((args.workers, len(limits)), dtype=np.float32)
        full = falls = 0
        while count < len(VALIDATION_SEEDS):
            actions, _ = teacher.predict(obs, deterministic=True)
            nominal = baseline.step(actions)
            adapted = candidate.step(zero)
            exact_arrays(nominal[:3], adapted[:3])
            obs, _, done, info = nominal
            for left, right in zip(info, adapted[3]):
                state = left.get("physics_sha256")
                if state is not None:
                    ticks += 1
                    if state != right.get("physics_sha256"):
                        raise RuntimeError(f"zero-delta MuJoCo state diverged after {ticks} active ticks")
            for i in np.flatnonzero(done):
                row, other = info[i], adapted[3][i]
                if row["seed"] in seen:
                    raise RuntimeError("duplicate zero-delta seed")
                seen.add(row["seed"])
                for key in ("seed", "target_replanted", "fell", "replanted", "clear_seated_hold_s"):
                    if row[key] != other[key]:
                        raise RuntimeError(f"zero-delta gate changed terminal {key}")
                exact_arrays((row["terminal_observation"],), (other["terminal_observation"],))
                count += 1
                full += row["target_replanted"]
                falls += row["fell"]
        return {"passed": seen == set(VALIDATION_SEEDS), "seeds": sorted(seen), "active_ticks": ticks,
                "successes": full, "falls": falls, "hold_goal_s": args.hold_goal}
    finally:
        if candidate is not None:
            candidate.close()
        baseline.close()


def train(teacher, args, limits, bounds, source, manifest):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    from lift_task_v4 import GAMMA
    from lift_v5_training import PPO_DEFAULTS
    from lift_v7_train import evaluate_parallel
    from smoke import save

    held = held_out_seeds()
    curriculum = ValidationRules(falls_allowed=args.curriculum_falls_allowed) if args.curriculum else None
    if curriculum is not None:
        curriculum.goal = args.hold_goal
    args.out.mkdir(parents=True, exist_ok=False)
    train_factory = partial(make_training_env, args.hard_pool, manifest, .30, args.bias_profile,
                            args.reference_profile, authority=True)
    eval_factory = partial(evaluation_env, args.bias_profile, args.reference_profile, held, authority=True)
    training = delta_vec(VecMonitor(SubprocVecEnv([train_factory] * args.workers, start_method="spawn"),
                                   filename=str(args.out / "train.monitor.csv"),
                                   info_keywords=("start_type", "episode_seed", "fell", "target_replanted")),
                         teacher, limits)
    assessment = None
    try:
        training.env_method("set_hold_goal", args.hold_goal)
        assessment = delta_vec(SubprocVecEnv([eval_factory] * args.workers, start_method="spawn"), teacher, limits)
        ppo_kwargs = {key: PPO_DEFAULTS[key] for key in ("n_steps", "batch_size", "n_epochs", "max_grad_norm")}
        model = PPO("MlpPolicy", training, device="cpu", seed=33, gamma=GAMMA, learning_rate=1e-4, target_kl=.01,
                    clip_range=.10, ent_coef=0., policy_kwargs={"log_std_init": args.init_log_std},
                    tensorboard_log=str(args.out / "tensorboard"), verbose=1, **ppo_kwargs)
        with torch.no_grad():
            model.policy.action_net.weight.zero_()
            model.policy.action_net.bias.zero_()
        model.v9_authority = {**source, "limits": limits.tolist()}
        config = {**source, "authority": bounds, "hard_pool_sha256": policy_digest(args.hard_pool),
             "hold_goal_s": args.hold_goal, "hard_mix": .30, "held_out_replicas": held, "steps": args.steps,
             "workers": args.workers, "eval_every": args.eval_every, "learning_rate": 1e-4, "target_kl": .01,
             "clip_range": .10, "init_log_std": args.init_log_std, **ppo_kwargs}
        if args.goal_dwell or args.reference_profile is not None:
            config["reference_profile"] = read_profile(args.reference_profile)
        if curriculum is not None:
            config.update(curriculum_goals_s=curriculum_goals(args.hold_goal),
                          curriculum_falls_allowed=args.curriculum_falls_allowed,
                          curriculum_min_lcb=.60, curriculum_consecutive_evals=2)
        save(args.out / "config.json", config)

        def evaluate(step, label):
            assessment.counts = AuthorityCounts(limits)
            assessment.lift_counts = AuthorityCounts(limits)
            goal = curriculum.goal if curriculum is not None else args.hold_goal
            goals = sorted(set((.15, goal, .23)))
            standard = [evaluate_parallel(model, assessment, VALIDATION_SEEDS, g) for g in goals]
            hard = evaluate_parallel(model, assessment, list(held), .15)
            report = {"steps": step, "validation": standard, "hard_015": hard,
                 "train_authority": training.counts.report(), "eval_authority": assessment.counts.report(),
                 "train_lift_authority": training.lift_counts.report(),
                 "eval_lift_authority": assessment.lift_counts.report()}
            if curriculum is not None:
                curriculum.record(standard[goals.index(goal)], standard[0], step)
                report.update(training_goal_s=goal, next_goal_s=curriculum.goal,
                              curriculum_qualifying_evals=curriculum.qualifying_evals)
                if goal != curriculum.goal:
                    training.env_method("set_hold_goal", curriculum.goal)
                    print(f"{step:,} | hold curriculum promoted from {goal:.2f}s to {curriculum.goal:.2f}s", flush=True)
            save(args.out / f"eval-{label}.json", report)
            print(f"{step:,} | validation "
                  f"{[(r['hold_goal_s'], r['successes'], r['falls']) for r in standard]} | "
                  f"hard .15 {hard['successes']}/{hard['falls']} full/falls", flush=True)

        class Progress(BaseCallback):
            next_eval = args.eval_every

            def _on_step(self):
                if self.num_timesteps >= self.next_eval:
                    label = f"{self.next_eval:07d}"
                    evaluate(self.num_timesteps, label)
                    self.model.save(args.out / f"ppo-{label}.zip")
                    self.next_eval += args.eval_every
                    usage = training.lift_counts.report()
                    for i, actuator in enumerate(bounds):
                        for key in ("outside_legacy_fraction", "expanded_saturation_fraction"):
                            self.logger.record(f"authority/{actuator['action']}/{key}", usage[key][i])
                return True

        evaluate(0, "before")
        model.learn(total_timesteps=args.steps, callback=Progress(), log_interval=5)
        evaluate(model.num_timesteps, "final")
        model.save(args.out / "ppo-final.zip")
    finally:
        if assessment is not None:
            assessment.close()
        training.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("gate", "train"))
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--bias-profile", type=Path, required=True)
    parser.add_argument("--reference-profile", type=Path)
    parser.add_argument("--goal-dwell", action="store_true", help="apply v9b dwell to this reference or the nominal one")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hard-pool", type=Path)
    parser.add_argument("--gate-report", type=Path)
    parser.add_argument("--authority", type=float, default=3.)
    # Std acts in u-space and is multiplied by the authority L in env units (2026-12-09): -2 gave ~0.4.
    parser.add_argument("--init-log-std", type=float, default=-2.)
    parser.add_argument("--hold-goal", type=float, choices=GOALS, default=.19)
    parser.add_argument("--curriculum", action="store_true", help="raise the hold goal after consecutive qualifying evals")
    parser.add_argument("--curriculum-falls-allowed", type=int, help="maximum validation falls per promotion eval (default 2)")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--eval-every", type=int, default=50_000)
    args = parser.parse_args()
    if args.curriculum_falls_allowed is not None and (
            not args.curriculum or not 0 <= args.curriculum_falls_allowed <= len(VALIDATION_SEEDS)):
        parser.error("--curriculum-falls-allowed requires --curriculum and a value from 0 to 120")
    if args.curriculum_falls_allowed is None:
        args.curriculum_falls_allowed = 2
    if (args.out.exists() or not 1 <= args.workers <= len(VALIDATION_SEEDS)
            or not np.isfinite(args.authority) or args.authority < 1.
            or min(args.steps, args.eval_every) < 1
            or (args.stage == "train" and (args.hard_pool is None or args.gate_report is None))):
        parser.error("provide unused output, valid limits and, for training, a hard pool and gate report")
    args.reference_profile = resolve_goal_dwell(args.reference_profile, args.goal_dwell)
    read_profile(args.reference_profile)
    source = {**provenance(args.policy, args.bias_profile, args.reference_profile),
              "authority_requested": args.authority}
    metadata = checkpoint_metadata(args.policy)
    if not metadata or metadata["coordinates"] != COORDINATES or metadata["bias_sha256"] != source["bias_sha256"]:
        parser.error("expected the frozen v8i oracle checkpoint and matching bias")
    task = LiftTaskV8(bias_profile=args.bias_profile, shoe_gap_ticks=1, reference_profile=args.reference_profile)
    limits, bounds = actuator_authority(task, args.authority)
    for row in bounds:
        if row["capped"]:
            print(f"{row['action']}: capped to L={row['scale']:.3g}", flush=True)
    manifest = None
    if args.stage == "train":
        gate = json.loads(args.gate_report.read_text(encoding="utf-8"))
        if (not gate["passed"] or gate["source"] != source or gate["authority"] != bounds
                or gate["hold_goal_s"] != args.hold_goal or gate["seeds"] != list(VALIDATION_SEEDS)):
            parser.error("a matching zero-delta gate must pass before training")
        manifest = load_manifest(args.hard_pool, args.policy, args.bias_profile, args.reference_profile)
        required_goals = curriculum_goals(args.hold_goal) if args.curriculum else (args.hold_goal,)
        missing = [f"{goal:.2f}" for goal in required_goals if not manifest["banks"].get(f"{goal:.2f}")]
        if missing:
            parser.error("hard pool lacks snapshots for hold goals " + ", ".join(missing))

    import torch
    from stable_baselines3 import PPO

    from smoke import save

    torch.set_num_threads(1)
    teacher = PPO.load(args.policy, device="cpu")
    teacher.policy.set_training_mode(False)
    teacher.policy.requires_grad_(False)
    if args.stage == "gate":
        report = exact_gate(teacher, args, limits)
        save(args.out, {"source": source, "authority": bounds, **report})
        print(f"Zero delta matched {len(report['seeds'])} seeds and {report['active_ticks']} integration ticks", flush=True)
        if not report["passed"]:
            raise SystemExit("zero-delta gate failed")
    else:
        train(teacher, args, limits, bounds, source, manifest)


if __name__ == "__main__":
    main()
