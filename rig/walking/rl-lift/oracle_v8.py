"""Compare legacy subtraction and bounded recentering against the v6 oracle."""

import argparse
from pathlib import Path

import numpy as np

from lift_task_v8 import encode_motor_action, verify_policy
from lift_v7_rules import INITIAL_GOAL, VALIDATION_SEEDS
from smoke import save


def rollout(teacher, env, seed, mode):
    obs, _ = env.reset(seed=seed)
    task = env.task
    width = teacher.observation_space.shape[0]
    frames = []
    active_commands = 0
    while True:
        teacher_action, _ = teacher.predict(obs[:width], deterministic=True)
        original = np.clip(teacher_action, -1., 1.).astype(np.float32)
        action = original.astype(np.float64)
        offset = task.k - task.peak_tick
        centre = task.centre_by_tick.get(offset)
        clipped = 0
        if centre is not None and mode == "literal":
            action[:-1] -= task.legacy_centre_by_tick[offset]
            active_commands += task.m.nu
            clipped = int(np.count_nonzero(np.abs(action[:-1]) > 1.))
        elif centre is not None and mode == "corrected":
            action[:-1] = encode_motor_action(action[:-1], centre)
        previous_obs = obs
        obs, _, done, truncated, info = env.step(action)
        frames.append((previous_obs, original, task.d.ctrl.copy(), task.d.qpos.copy(), task.d.qvel.copy(), clipped))
        if done or truncated:
            return {"seed": seed, "replanted": info["replanted"], "full": info["is_success"],
                    "fell": info["fell"], "ticks": len(frames),
                    "active_motor_clip_fraction": sum(row[-1] for row in frames) / max(1, active_commands)}, frames


def compare_frames(reference, candidate):
    fields = ("observation", "teacher_action", "ctrl", "qpos", "qvel")
    max_error = dict.fromkeys(fields, 0.)
    first = dict.fromkeys(fields)
    for tick, (before, after) in enumerate(zip(reference, candidate)):
        for field, lhs, rhs in zip(fields, before, after):
            err = float(np.max(np.abs(lhs - rhs)))
            max_error[field] = max(max_error[field], err)
            if err > 1e-10 and first[field] is None:
                first[field] = tick
    return {"first_difference_tick": first, "max_abs_error": max_error,
            "first_motor_clip_tick": next((i for i, row in enumerate(candidate) if row[-1]), None),
            "clipped_motor_commands": sum(row[-1] for row in candidate)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--bias-profile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=12, help="number of fixed validation seeds from the start")
    args = parser.parse_args()
    if not 1 <= args.seeds <= len(VALIDATION_SEEDS) or args.out.exists():
        parser.error("use a valid seed count and an unused output path")
    verify_policy(args.bias_profile, args.policy)

    import torch
    from stable_baselines3 import PPO
    from lift_env import LiftEnvV8

    torch.set_num_threads(1)
    teacher = PPO.load(args.policy, device="cpu")
    envs = {"reference": LiftEnvV8(), "literal": LiftEnvV8(bias_profile=args.bias_profile,
                                                          legacy_linear_oracle=True),
            "corrected": LiftEnvV8(bias_profile=args.bias_profile)}
    results = []
    try:
        for seed in VALIDATION_SEEDS[:args.seeds]:
            baseline, baseline_frames = rollout(teacher, envs["reference"], seed, "reference")
            row = {"seed": seed, "reference": baseline}
            for mode in ("literal", "corrected"):
                result, frames = rollout(teacher, envs[mode], seed, mode)
                row[mode] = {**result, **compare_frames(baseline_frames, frames)}
            results.append(row)
    finally:
        for env in envs.values():
            env.close()
    counts = {mode: {key: sum(row[mode][key] for row in results) for key in ("replanted", "full", "fell")}
              for mode in envs}
    matched = all(all(row["reference"][key] == row["corrected"][key]
                      for key in ("replanted", "full", "fell", "ticks"))
                  and max(row["corrected"]["max_abs_error"].values()) <= 1e-10 for row in results)
    save(args.out, {"counts": counts, "corrected_matches_reference": matched, "cases": results})
    print(f"{counts}; corrected control trace matches: {matched}", flush=True)
    if not matched:
        raise SystemExit("Corrected oracle diverged; inspect per-seed first differences")


if __name__ == "__main__":
    main()
