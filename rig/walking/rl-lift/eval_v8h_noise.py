"""Evaluate v8g/v8h (oracle-coordinate) checkpoints on the 120 validation seeds at sigma 0 and 0.05 (paired noise)."""
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np


def main():
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv

    from lift_env import LiftEvalEnvV8
    from lift_v7_rules import INITIAL_GOAL, VALIDATION_SEEDS
    from lift_v7_train import evaluate_parallel
    from lift_v8g import oracle_env
    from sweep_action_noise import PairedNoise

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", type=Path, nargs="+", required=True)
    p.add_argument("--bias-profile", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--shoe-gap-ticks", type=int, default=0)
    p.add_argument("--reference-profile", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.shoe_gap_ticks < 0:
        p.error("--shoe-gap-ticks must be nonnegative")
    torch.set_num_threads(1)
    pool = SubprocVecEnv([partial(oracle_env, LiftEvalEnvV8, bias_profile=a.bias_profile,
                                  shoe_gap_ticks=a.shoe_gap_ticks, reference_profile=a.reference_profile)] * a.workers,
                         start_method="spawn")
    rows = []
    try:
        for path in a.policy:
            model = PPO.load(path, device="cpu")
            model.policy.set_training_mode(False)
            for sigma in (0., .05):
                noise = PairedNoise(VALIDATION_SEEDS, a.workers, sigma) if sigma else None
                r = evaluate_parallel(model, pool, VALIDATION_SEEDS, INITIAL_GOAL, track_raw=True, action_noise=noise)
                row = {"policy": str(path), "sigma": sigma, "shoe_gap_ticks": a.shoe_gap_ticks,
                       "successes": r["successes"], "falls": r["falls"], "replants": r["replants"],
                       "raw_motor_outside_fraction": r["raw_motor_outside_fraction"]}
                if a.reference_profile:
                    row["reference_profile"] = str(a.reference_profile)
                rows.append(row)
                print(f"{path} sigma {sigma:.2f}: {r['successes']}/120 full, {r['replants']} replants, "
                      f"{r['falls']} falls, saturated {r['raw_motor_outside_fraction']:.1%}", flush=True)
    finally:
        pool.close()
    a.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
