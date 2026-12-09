"""Evaluate a v12 policy on the fixed validation starts at each requested distance."""
import argparse
from functools import partial
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from train_v12 import make_env
from lift_v7_rules import VALIDATION_SEEDS
from lift_v7_train import evaluate_parallel
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy")
    parser.add_argument("distances", type=float, nargs="+")
    parser.add_argument("--strict-step", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    model = PPO.load(args.policy, device="cpu")
    factory = partial(make_env, evaluation=True, strict_step=args.strict_step)
    pool = SubprocVecEnv([factory] * args.workers, start_method="spawn")
    try:
        for distance in args.distances:
            result = evaluate_parallel(model, pool, VALIDATION_SEEDS, distance)
            print(args.policy, distance, "mm", result["successes"], "full", result["falls"], "falls", flush=True)
    finally:
        pool.close()


if __name__ == "__main__":
    main()
