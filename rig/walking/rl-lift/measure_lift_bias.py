"""Measure the successful v6 policy's joint residual in control radians."""

import argparse
from pathlib import Path

import numpy as np

from lift_gaussian import gaussian_mean
from lift_task_v8 import policy_digest, require_nominal_feedback, smooth_ctrl, window_ticks
from lift_v7_rules import INITIAL_GOAL, TRAIN_SEED_MAX, TRAIN_SEED_MIN
from smoke import save


def measure(model, env, seeds):
    task = env.task
    ticks = window_ticks(task)
    indices = {tick: i for i, tick in enumerate(ticks)}
    sums = np.zeros((len(ticks), task.m.nu))
    raw_sums = np.zeros_like(sums)
    phase_sums = {phase: np.zeros(task.m.nu) for phase in ("lift", "hold")}
    phase_counts = dict.fromkeys(phase_sums, 0)
    successful = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        sample = np.zeros_like(sums)
        raw_sample = np.zeros_like(sums)
        visited = set()
        phases = {phase: [] for phase in phase_sums}
        while True:
            raw = gaussian_mean(model, obs)
            if not np.isfinite(raw).all():
                raise ValueError(f"nonfinite Gaussian mean on seed {seed}")
            action = np.clip(raw, model.action_space.low, model.action_space.high)
            offset = task.k - task.peak_tick
            if offset in indices:
                i = indices[offset]
                raw_sample[i] = raw[:task.m.nu]
                sample[i] = action[:task.m.nu] * task.residual_limit
                visited.add(offset)
                if task.phase in phases:
                    phases[task.phase].append(raw_sample[i])
            obs, _, done, truncated, info = env.step(action)
            if done or truncated:
                break
        if info["is_success"]:
            if len(visited) != len(ticks) or not phases["hold"]:
                raise RuntimeError(f"successful seed {seed} has an incomplete bias trace")
            sums += sample
            raw_sums += raw_sample
            for phase, batch in phases.items():
                if batch:
                    phase_sums[phase] += np.sum(batch, axis=0)
                    phase_counts[phase] += len(batch)
            successful.append(seed)
    if not successful:
        raise RuntimeError("no target-qualified episodes in the bias measurement set")
    mean = sums / len(successful)
    raw_mean = sum(phase_sums.values()) / sum(phase_counts.values())
    return {
        "schema": 2, "hold_goal_s": INITIAL_GOAL, "period_s": task.period, "ticks": ticks,
        "actuator_names": [task.m.actuator(i).name for i in range(task.m.nu)],
        "mean_ctrl_rad": mean.tolist(), "reference_ctrl_rad": smooth_ctrl(mean).tolist(),
        "raw_mean_by_tick": (raw_sums / len(successful)).tolist(),
        "raw_mean_by_phase": {phase: (phase_sums[phase] / count).tolist()
                              for phase, count in phase_counts.items() if count},
        "raw_ticks_by_phase": phase_counts, "lift_hold_raw_mean_action": raw_mean.tolist(),
        "training_seeds": seeds, "successful_seeds": successful,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=160)
    args = parser.parse_args()
    if args.episodes <= 0 or args.out.exists():
        parser.error("use a positive episode count and an unused output path")
    require_nominal_feedback()

    import torch
    from stable_baselines3 import PPO
    from lift_env import LiftEnvV6

    torch.set_num_threads(1)
    model = PPO.load(args.policy, device="cpu")
    env = LiftEnvV6(pull_tau_ms=0)
    env.set_hold_goal(INITIAL_GOAL)
    seeds = (TRAIN_SEED_MIN + np.random.default_rng(808).choice(
        TRAIN_SEED_MAX - TRAIN_SEED_MIN, size=args.episodes, replace=False)).tolist()
    try:
        profile = measure(model, env, seeds)
    finally:
        env.close()
    profile.update(policy=str(args.policy), policy_sha256=policy_digest(args.policy))
    save(args.out, profile)
    print(f"Measured {len(profile['successful_seeds'])}/{len(seeds)} successful training seeds. Saved {args.out}")


if __name__ == "__main__":
    main()
