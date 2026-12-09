"""Run failure-focused v8k-B PPO without changing the v8k-A training path."""

import argparse
import json
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from lift_task_v4 import GAMMA
from lift_task_v8 import policy_digest
from lift_v5_training import PPO_DEFAULTS
from lift_v7_rules import INITIAL_GOAL, PPOStage, TEST_SEEDS, VALIDATION_SEEDS, ValidationRules
from lift_v8e_training import V8EOptions
from lift_v8g import require_gate
from lift_v8kb import GOALS, SHOE_GAP, held_out_seeds, load_manifest, make_training_env


def standard_ok(validation):
    return validation["successes"] >= 94 and validation["falls"] <= 3


def run_checks(step, reference, hard, baseline_falls):
    fall_rate = hard["falls"] / len(held_out_seeds())
    passed = bool(step and standard_ok(reference) and fall_rate <= .25 and hard["falls"] < baseline_falls)
    if step and not standard_ok(reference):
        return passed, "standard validation regressed below 94 full or above 3 falls"
    if step >= 200_000 and fall_rate > .40:
        return passed, "held-out replica falls exceeded 40% at or after 200k"
    return passed, None


class StartMetrics:
    def __init__(self):
        self.starts = dict(full=0, hard=0)
        self.done = {kind: dict(episodes=0, reward=0., full=0, replants=0, falls=0) for kind in self.starts}

    def add(self, info, done):
        kind = info["start_type"]
        if info["start_pending"]:
            self.starts[kind] += 1
        if done:
            row = self.done[kind]
            row["episodes"] += 1
            row["reward"] += float(info["episode"]["r"])
            row["full"] += int(info["target_replanted"])
            row["replants"] += int(info["replanted"])
            row["falls"] += int(info["fell"])

    def report(self):
        counts = sum(self.starts.values())
        result = {}
        for kind, row in self.done.items():
            completed = row["episodes"]
            result[kind] = {"starts": self.starts[kind],
                            "start_fraction": self.starts[kind] / counts if counts else None,
                            "completed": completed,
                            "mean_return": row["reward"] / completed if completed else None,
                            **{f"{k}_rate": row[k] / completed if completed else None
                               for k in ("full", "replants", "falls")}}
        return result


def train(args, manifest, oracle, options):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    from lift_v7_train import evaluate_parallel
    from lift_v8g_policy import LiftV8GPolicy
    from smoke import save
    from sweep_seat_abort import make_eval_env

    torch.set_num_threads(1)
    held_out = held_out_seeds()
    stage = PPOStage()
    rules = ValidationRules(falls_allowed=args.curriculum_falls_allowed)
    train_factory = partial(make_training_env, args.hard_pool, manifest, args.hard_mix, args.bias_profile)
    eval_factory = partial(make_eval_env, args.bias_profile, replicas=held_out)
    args.out.mkdir(parents=True, exist_ok=False)
    training = VecMonitor(SubprocVecEnv([train_factory] * args.workers, start_method="spawn"),
                          filename=str(args.out / "train.monitor.csv"),
                          info_keywords=("start_type", "episode_seed", "target_replanted", "replanted", "fell"))
    assessment = None
    try:
        assessment = SubprocVecEnv([eval_factory] * args.workers, start_method="spawn")
        init = PPO.load(args.init_from, device="cpu")
        init.policy.set_training_mode(False)
        init.policy.requires_grad_(False)
        ppo_kwargs = {key: PPO_DEFAULTS[key] for key in ("n_steps", "batch_size", "n_epochs", "clip_range",
                                                        "max_grad_norm")}
        model = PPO(LiftV8GPolicy, training, device="cpu", seed=33, gamma=GAMMA, learning_rate=stage,
                    target_kl=stage.settings[1], ent_coef=0., policy_kwargs=init.policy_kwargs.copy(),
                    tensorboard_log=str(args.out / "tensorboard"), verbose=1, **ppo_kwargs)
        model.v8g_oracle = oracle
        model.shoe_gap_ticks = SHOE_GAP
        model.policy.init_bc_actor(init.policy, options.std_vector(args.init_from, model.action_space.shape[0]))
        save(args.out / "config.json", {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
             "hard_pool_sha256": policy_digest(args.hard_pool), "snapshot_provenance": manifest["provenance"],
             "snapshot_counts": {goal: len(bank) for goal, bank in manifest["banks"].items()},
             "held_out_replicas": held_out, "validation_seeds": VALIDATION_SEEDS, "test_seeds": TEST_SEEDS,
             "v8e": asdict(options), **ppo_kwargs})

        class Metrics(BaseCallback):
            def __init__(self):
                super().__init__()
                self.next_eval = args.eval_every
                self.starts = StartMetrics()
                self.baseline_falls = None
                self.best_rank = None
                self.best_step = None
                self.passed = False
                self.reason = None
                self.last_eval = -1

            def apply_stage(self, falls=None):
                clip = self.logger.name_to_value.get("train/clip_fraction")
                _, self.model.target_kl, _ = stage.update(self.num_timesteps, clip, falls)

            def _on_rollout_start(self):
                self.apply_stage()
                self.model.policy.set_rollout_phase(options.actor_frozen(self.num_timesteps),
                                                     options.beta_at(self.num_timesteps))

            def assessment_report(self, step, label):
                goal = rules.goal
                current = evaluate_parallel(model, assessment, VALIDATION_SEEDS, goal, track_raw=True)
                reference = current if goal == INITIAL_GOAL else evaluate_parallel(
                    model, assessment, VALIDATION_SEEDS, INITIAL_GOAL)
                hard = evaluate_parallel(model, assessment, list(held_out), INITIAL_GOAL)
                test = evaluate_parallel(model, assessment, TEST_SEEDS, goal)
                if self.baseline_falls is None:
                    self.baseline_falls = hard["falls"]
                passed, self.reason = run_checks(step, reference, hard, self.baseline_falls)
                self.passed |= passed
                self.last_eval = step
                stage.update(step, falls=reference["falls"])
                if not self.reason:
                    rules.record(current, reference, step)
                rank = (-hard["falls"], reference["successes"], -reference["falls"], hard["successes"])
                if standard_ok(reference) and (self.best_rank is None or rank > self.best_rank):
                    self.best_rank, self.best_step = rank, step
                    model.save(args.out / "best.zip")
                report = {"steps": step, "validation": current, "validation_015": reference,
                          "held_out_replicas_015": hard, "held_out_baseline_falls": self.baseline_falls, "test": test,
                          "train_starts": self.starts.report(), "passed": passed,
                          "next_goal_s": rules.goal, "best_step": self.best_step, "stop_reason": self.reason,
                          "ppo_switch": stage.switch}
                save(args.out / f"eval-{label}.json", report)
                print(f"{step:,} steps | validation .15: {reference['successes']}/120 full, {reference['falls']} falls | "
                      f"held-out replicas .15: {hard['successes']}/48 full, {hard['falls']} falls | "
                      f"next goal {rules.goal:.2f}s", flush=True)
                return report

            def _on_step(self):
                for info, done in zip(self.locals["infos"], self.locals["dones"]):
                    self.starts.add(info, done)
                if self.num_timesteps < self.next_eval:
                    return True
                label = f"{self.next_eval:07d}"
                report = self.assessment_report(self.num_timesteps, label)
                model.save(args.out / f"ppo-{label}.zip")
                for split in ("validation", "held_out_replicas_015"):
                    for key in ("successes", "falls"):
                        self.logger.record(f"eval/{split}/{key}", report[split][key])
                for kind, values in report["train_starts"].items():
                    for key, value in values.items():
                        if value is not None:
                            self.logger.record(f"start/{kind}/{key}", value)
                if report["validation"]["hold_goal_s"] != rules.goal:
                    training.env_method("set_hold_goal", rules.goal)
                self.apply_stage(report["validation_015"]["falls"])
                self.next_eval += args.eval_every
                return self.reason is None

        metrics = Metrics()
        metrics.assessment_report(0, "before")
        model.learn(total_timesteps=args.steps, callback=metrics, log_interval=5)
        if not metrics.reason and model.num_timesteps != metrics.last_eval:
            metrics.assessment_report(model.num_timesteps, "final")
        model.save(args.out / "ppo-final.zip")
        save(args.out / "result.json", {"steps": model.num_timesteps, "any_pass": metrics.passed,
             "best_step": metrics.best_step, "hold_goal_s": rules.goal, "stop_reason": metrics.reason or "step budget",
             "train_starts": metrics.starts.report()})
    finally:
        if assessment is not None:
            assessment.close()
        training.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("--hard-pool", "--bias-profile", "--init-from", "--v8g-gate", "--out"):
        parser.add_argument(name, type=Path, required=True)
    parser.add_argument("--hard-mix", type=float, default=.30)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--shoe-gap-ticks", type=int, choices=(SHOE_GAP,), default=SHOE_GAP)
    parser.add_argument("--curriculum-falls-allowed", type=int, default=2)
    parser.add_argument("--init-std", type=float, default=.05)
    parser.add_argument("--critic-warmup-steps", type=int, default=24_576)
    parser.add_argument("--bc-beta", type=float, default=5.)
    parser.add_argument("--bc-beta-min", type=float, default=.5)
    parser.add_argument("--bc-decay-steps", type=int, default=300_000)
    args = parser.parse_args()
    if (args.out.exists() or not 0. <= args.hard_mix <= 1. or not 1 <= args.workers <= len(VALIDATION_SEEDS)
            or not 0 <= args.curriculum_falls_allowed <= len(VALIDATION_SEEDS)
            or min(args.steps, args.eval_every) < 1):
        parser.error("invalid output, mix, worker count, step budget, evaluation cadence or fall allowance")
    try:
        oracle = require_gate(args.v8g_gate, args.init_from, args.bias_profile, shoe_gap_ticks=SHOE_GAP)
        manifest = load_manifest(args.hard_pool, args.init_from, args.bias_profile)
        if not all(manifest["banks"].get(f"{g:.2f}") for g in GOALS):
            raise ValueError("build the snapshot pool for all reachable curriculum goals")
        options = V8EOptions(init_std=args.init_std, critic_warmup_steps=args.critic_warmup_steps,
                             bc_beta=args.bc_beta, bc_beta_min=args.bc_beta_min, bc_decay_steps=args.bc_decay_steps)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    train(args, manifest, oracle, options)


if __name__ == "__main__":
    main()
