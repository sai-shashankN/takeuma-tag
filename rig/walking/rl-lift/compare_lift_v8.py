"""Paired zero-shot comparison of the v6 teacher and the recentered v8 policy."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from lift_bc_targets import read_bc_provenance
from lift_task_v8 import verify_policy
from lift_v7_rules import INITIAL_GOAL, VALIDATION_SEEDS
from lift_v7_train import evaluate_parallel
from smoke import save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--bc-policy", type=Path, required=True, help="cloned v8 checkpoint")
    parser.add_argument("--bias-profile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.out.exists() or args.workers < 1:
        parser.error("use a positive worker count and an unused output path")
    verify_policy(args.bias_profile, args.policy)
    read_bc_provenance(args.bc_policy, args.bias_profile, args.policy)

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from lift_env import LiftEvalEnvV6, LiftEvalEnvV8

    torch.set_num_threads(1)
    factory = partial(LiftEvalEnvV6, pull_tau_ms=0, track_residual=True)
    pool = SubprocVecEnv([factory] * args.workers, start_method="spawn")
    try:
        teacher = PPO.load(args.policy, device="cpu")
        v6 = evaluate_parallel(teacher, pool, VALIDATION_SEEDS, INITIAL_GOAL, track_raw=True)
    finally:
        pool.close()

    factory = partial(LiftEvalEnvV8, bias_profile=args.bias_profile, track_residual=True)
    pool = SubprocVecEnv([factory] * args.workers, start_method="spawn")
    try:
        student = PPO.load(args.bc_policy, device="cpu")
        v8 = evaluate_parallel(student, pool, VALIDATION_SEEDS, INITIAL_GOAL, track_raw=True)
    finally:
        pool.close()

    keys = ("mean_abs_residual_action", "residual_saturation_fraction", "clear_seated_hold_s")
    for result in (v6, v8):
        result.update({f"mean_{key}" if not key.startswith("mean_") else key:
                       float(np.mean([row[key] for row in result["cases"]])) for key in keys})
    paired = [{"seed": before["seed"], "hold_delta_s": after["clear_seated_hold_s"] - before["clear_seated_hold_s"],
               "v6_full": before["target_replanted"], "v8_full": after["target_replanted"]}
              for before, after in zip(v6["cases"], v8["cases"])]
    target_met = v8["successes"] >= 63 and v8["falls"] <= 3
    save(args.out, {"policy": str(args.policy), "bias_profile": str(args.bias_profile),
                    "bc_policy": str(args.bc_policy), "v6": v6, "v8": v8, "paired": paired,
                    "baseline_matches_reference": (v6["replants"], v6["successes"], v6["falls"]) == (107, 66, 2),
                    "target_met": target_met})
    for name, result in (("v6", v6), ("v8", v8)):
        print(f"{name}: {result['successes']}/120 full, {result['replants']} replants, "
              f"{result['falls']} falls, residual saturation {result['mean_residual_saturation_fraction']:.1%}, "
              f"mean |raw motor| {result['mean_abs_raw_motor']:.2f}")
    print(f"Zero-shot target {'met' if target_met else 'missed'}. See {args.out}")


if __name__ == "__main__":
    main()
