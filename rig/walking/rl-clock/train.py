"""Train the clock gait with batched Warp rollouts and PPO."""

import argparse
import json
import math
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch
from rsl_rl.runners import OnPolicyRunner

from env import ClockEnv, HERE

ROLLOUT_STEPS = 24


def training_config():
    model = dict(class_name="MLPModel", hidden_dims=[256, 128, 64], activation="elu",
                 obs_normalization=True)
    return dict(
        num_steps_per_env=ROLLOUT_STEPS, save_interval=50, logger="tensorboard",
        obs_groups={"actor": ["policy"], "critic": ["policy"]},
        actor=dict(model, distribution_cfg=dict(class_name="GaussianDistribution", init_std=.3)),
        critic=model,
        algorithm=dict(class_name="PPO", num_learning_epochs=5, num_mini_batches=4,
                       learning_rate=.001, schedule="adaptive", desired_kl=.01,
                       clip_param=.2, value_loss_coef=1., entropy_coef=.01,
                       gamma=.99, lam=.95, max_grad_norm=1.),
    )


def smoke_gate(rows):
    window = max(1, len(rows) // 4)

    def episode_mean(batch):
        complete = [(r["mean_episode_length_s"], sum(r["termination_counts"].values()))
                    for r in batch if r["mean_episode_length_s"] is not None]
        count = sum(n for _, n in complete)
        return sum(length * n for length, n in complete) / count if count else None

    early, late = episode_mean(rows[:window]), episode_mean(rows[-window:])
    gates = dict(
        finite_rewards=all(r["nonfinite_rewards"] == 0 for r in rows),
        throughput_reported=all(math.isfinite(r["env_steps_per_s"]) and r["env_steps_per_s"] > 0 for r in rows),
        rising_episode_length=early is not None and late is not None and late > early,
    )
    return dict(gates, early_mean_episode_s=early, late_mean_episode_s=late,
                iterations_per_window=window, passed=all(gates.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--name", default="clock")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke-gate", action="store_true")
    parser.add_argument("--m3", action="store_true", help="20 s robustness environment")
    parser.add_argument("--resume", type=Path, help="warm-start the actor and critic from a checkpoint")
    args = parser.parse_args()
    if args.envs < 1 or args.iters < 1:
        parser.error("--envs and --iters must be positive")
    if args.smoke_gate and args.iters < 4:
        parser.error("--smoke-gate needs at least four iterations")
    if Path(args.name).name != args.name or args.name in ("", ".", ".."):
        parser.error("--name must be one directory name")
    if version("rsl-rl-lib") != "6.1.0":
        raise RuntimeError("This trainer targets rsl-rl-lib 6.1.0")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    out = HERE / "runs" / args.name
    out.mkdir(parents=True, exist_ok=False)
    env = ClockEnv(args.envs, args.device, log_iterations=True, m3=args.m3)
    cfg = training_config()
    if args.m3:
        # Keep the runner's initial and final saves plus the exact update milestones below.
        cfg["save_interval"] = args.iters
    runner = OnPolicyRunner(env, cfg, log_dir=str(out), device=str(env.device))
    # The local library lives inside this checkout. Keep the run log scoped to training.
    runner.logger.git_status_repos.clear()
    if args.resume is not None:
        runner.load(str(args.resume), load_cfg={"actor": True, "critic": True},
                    map_location=str(env.device))
        print(f"Warm-started actor and critic from {args.resume}", flush=True)
    rows = []
    started = iteration_start = perf_counter()

    def log_iteration(_runner, iteration, _losses, _stats):
        nonlocal iteration_start
        if env.device.type == "cuda":
            torch.cuda.synchronize(env.device)
        now = perf_counter()
        row = dict(iteration=iteration, **env.iteration_report(now - iteration_start))
        rows.append(row)
        line = json.dumps(row, allow_nan=False)
        with (out / "iterations.jsonl").open("a") as log:
            log.write(line + "\n")
        print(line, flush=True)
        iteration_start = perf_counter()

    runner.iteration_callbacks.append(log_iteration)
    if args.m3:
        def save_milestone(active_runner, iteration, _losses, _stats):
            completed = iteration + 1
            if completed % 500 == 0:
                active_runner.save(str(out / f"updates_{completed}.pt"),
                                   infos={"completed_updates": completed})

        runner.iteration_callbacks.append(save_milestone)
    runner.learn(args.iters)
    if env.device.type == "cuda":
        torch.cuda.synchronize(env.device)
    elapsed = perf_counter() - started
    steps = args.iters * args.envs * ROLLOUT_STEPS
    print(f"{steps} environment steps in {elapsed:.2f} s ({steps / elapsed:.1f} env-steps/s)")
    print(f"Checkpoints and TensorBoard logs: {out}")
    if args.smoke_gate:
        result = smoke_gate(rows)
        (out / "smoke-gate.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result), flush=True)
        if not result["passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
