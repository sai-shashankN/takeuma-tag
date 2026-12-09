"""Evaluate lift policies under paired Gaussian noise before the action clip."""

import argparse
from collections import deque
from functools import partial
from pathlib import Path

import numpy as np

from lift_v7_rules import INITIAL_GOAL, VALIDATION_SEEDS
from lift_v7_train import evaluate_parallel


SIGMAS = (0., .01, .02, .05, .10)
NOISE_SEED = 80905


def noisy_action(mean, sigma, rng):
    if sigma:
        mean = mean + sigma * rng.standard_normal(mean.shape)
    return np.clip(mean, -1., 1.).astype(np.float32, copy=False)


class PairedNoise:
    """Keep each case's noise stream independent of the worker and episode length."""

    def __init__(self, seeds, workers, sigma):
        self.sigma = sigma
        self.queues = [deque(seeds[i::workers]) for i in range(workers)]
        self.rngs = [self.stream(queue) for queue in self.queues]

    @staticmethod
    def stream(queue):
        return np.random.default_rng([NOISE_SEED, queue[0]]) if queue else None

    def apply(self, means):
        return np.stack([noisy_action(mean, self.sigma if rng is not None else 0., rng)
                         for mean, rng in zip(means, self.rngs)])

    def finish(self, worker, seed):
        queue = self.queues[worker]
        if queue.popleft() != seed:
            raise RuntimeError(f"unexpected evaluation seed {seed} on worker {worker}")
        self.rngs[worker] = self.stream(queue)


def assess(model, pool, sigma):
    noise = PairedNoise(VALIDATION_SEEDS, pool.num_envs, sigma) if sigma else None
    result = evaluate_parallel(model, pool, VALIDATION_SEEDS, INITIAL_GOAL, action_noise=noise)
    print(f"sigma {sigma:.2f}: {result['successes']}/{len(VALIDATION_SEEDS)} full, "
          f"{result['replants']} replants, {result['falls']} falls", flush=True)
    return {"sigma": sigma, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, nargs="+", required=True)
    parser.add_argument("--version", choices=("v6", "v8"), required=True)
    parser.add_argument("--bias-profile", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--shoe-gap-ticks", type=int, default=0)
    parser.add_argument("--check-v6-reference", action="store_true",
                        help="run the two archived v6 sigmas and require exact full/fall counts")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.workers <= len(VALIDATION_SEEDS) or args.out.exists():
        parser.error("use 1–120 workers and an unused output path")
    if (args.version == "v8") != (args.bias_profile is not None):
        parser.error("supply --bias-profile for v8 only")
    if args.shoe_gap_ticks < 0:
        parser.error("--shoe-gap-ticks must be nonnegative")
    expected = None
    if args.check_v6_reference:
        from lift_v8g import GATE_REFERENCES

        if args.version != "v6" or len(args.policy) != 1 or args.shoe_gap_ticks not in GATE_REFERENCES:
            parser.error("reference check requires one v6 checkpoint and a shoe gap of 0 or 1")
        expected = GATE_REFERENCES[args.shoe_gap_ticks]

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv

    from lift_env import LiftEvalEnvV6, LiftEvalEnvV8
    from lift_task_v8 import policy_digest, require_nominal_feedback
    from smoke import save

    require_nominal_feedback()
    torch.set_num_threads(1)
    task_options = {"pull_tau_ms": 0, "shoe_gap_ticks": args.shoe_gap_ticks}
    if args.version == "v8":
        task_options["bias_profile"] = args.bias_profile
    factory = partial(LiftEvalEnvV8 if args.version == "v8" else LiftEvalEnvV6, **task_options)
    report = {"version": args.version, "validation_seeds": VALIDATION_SEEDS,
              "noise_seed": NOISE_SEED, "workers": args.workers, "shoe_gap_ticks": args.shoe_gap_ticks,
              "policies": []}
    if args.bias_profile is not None:
        report["bias_sha256"] = policy_digest(args.bias_profile)
    pool = SubprocVecEnv([factory] * args.workers, start_method="spawn")
    try:
        for path in args.policy:
            print(path, flush=True)
            model = PPO.load(path, device="cpu")
            if model.observation_space != pool.observation_space or model.action_space != pool.action_space:
                raise ValueError(f"checkpoint spaces differ from the {args.version} environment: {path}")
            model.policy.set_training_mode(False)
            report["policies"].append({"path": str(path), "sha256": policy_digest(path),
                                       "evaluations": [assess(model, pool, sigma) for sigma in (expected or SIGMAS)]})
        if expected is not None:
            report["passed"] = all(
                all(row[key] == value for key, value in expected[row["sigma"]].items())
                for row in report["policies"][0]["evaluations"])
        save(args.out, report)
        if expected is not None and not report["passed"]:
            raise SystemExit("v6 did not reproduce the archived reference counts")
    finally:
        pool.close()


if __name__ == "__main__":
    main()
