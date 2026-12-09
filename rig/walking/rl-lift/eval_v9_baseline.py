"""Score a frozen v8i-coordinate policy on a v9 reference profile (optionally with goal dwell): validation and test
seeds, sigma 0 and 0.05 (paired noise), at the given hold goals. Shoe gap 1 is built into the v9 env."""
import argparse
import json
from functools import partial
from pathlib import Path


def main():
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv

    from lift_reference_v9 import resolve_goal_dwell
    from lift_v7_rules import TEST_SEEDS, VALIDATION_SEEDS
    from lift_v7_train import evaluate_parallel
    from lift_v9_env import evaluation_env
    from sweep_action_noise import PairedNoise

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--bias-profile", type=Path, required=True)
    p.add_argument("--reference-profile", type=Path)
    p.add_argument("--goal-dwell", action="store_true")
    p.add_argument("--goals", type=float, nargs="+", default=[.15])
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    reference = resolve_goal_dwell(a.reference_profile, a.goal_dwell)
    pool = SubprocVecEnv([partial(evaluation_env, a.bias_profile, reference)] * a.workers, start_method="spawn")
    model = PPO.load(a.policy, device="cpu")
    model.policy.set_training_mode(False)
    rows = []
    try:
        for name, seeds in (("validation", VALIDATION_SEEDS), ("test", TEST_SEEDS)):
            for goal in a.goals:
                for sigma in (0., .05):
                    noise = PairedNoise(seeds, a.workers, sigma) if sigma else None
                    r = evaluate_parallel(model, pool, seeds, goal, action_noise=noise)
                    rows.append({"set": name, "goal": goal, "sigma": sigma, "full": r["successes"],
                                 "replants": r["replants"], "falls": r["falls"], "n": len(seeds)})
                    print(f"{name} goal {goal:.2f} sigma {sigma:.2f}: {r['successes']}/{len(seeds)} full, "
                          f"{r['replants']} replants, {r['falls']} falls", flush=True)
    finally:
        pool.close()
    a.out.write_text(json.dumps({"policy": str(a.policy), "reference_profile": str(a.reference_profile),
                                 "goal_dwell": a.goal_dwell, "rows": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
