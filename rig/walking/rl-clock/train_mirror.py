"""Warm-start mirrored PPO and checkpoint the smoke and full training stages."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from rsl_rl.runners import OnPolicyRunner

from env_mirror import ClockEnv, HERE, M4C_PLACEMENT_ACTIONS
from train import training_config

SMOKE_UPDATES = 200
FULL_UPDATES = 1500


def mirror_config(**_):
    cfg = training_config(m4c=True)
    cfg["actor"]["steering_history"] = M4C_PLACEMENT_ACTIONS
    # RSL-RL appends reflected observations/actions and repeats scalar rollout targets.
    cfg["algorithm"]["symmetry_cfg"] = dict(
        data_augmentation_func="mirror:augment", use_data_augmentation=True)
    return cfg


def load_warm_start(model, source):
    """Extend the existing M4b actor and critic with neutral new inputs and outputs."""
    target = model.state_dict()
    expanded = dict(source)
    for key in ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std",
                "mlp.0.weight", "mlp.placement.0.weight"):
        if key in source and source[key].shape != target[key].shape:
            old, new = source[key], target[key]
            extension = new[..., old.shape[-1]:]
            expanded[key] = torch.cat((old, torch.zeros_like(extension) if key.endswith("weight")
                                       else extension), dim=-1)
    for key in ("mlp.placement.2.weight", "mlp.placement.2.bias", "distribution.std_param"):
        if key in source and source[key].shape != target[key].shape:
            old, new = source[key], target[key]
            expanded[key] = torch.cat((old, new[old.shape[0]:]), dim=0)
    model.load_state_dict(expanded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke-updates", type=int, default=SMOKE_UPDATES)
    parser.add_argument("--updates", type=int, default=FULL_UPDATES, help="additional updates after smoke")
    parser.add_argument("--name", default="m4c-mirror")
    parser.add_argument("--warm-start", type=Path, default=HERE / "runs/m4b-a/updates_1500.pt")
    args = parser.parse_args()
    if args.envs < 1 or args.smoke_updates < 1 or args.updates < 0:
        parser.error("env and smoke counts must be positive and updates nonnegative")
    if Path(args.name).name != args.name or args.name in ("", ".", ".."):
        parser.error("name must be one directory name")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        # Fail before writing a run directory if the launch environment lacks CUDA.
        torch.cuda.get_device_properties(device)
    out = HERE / "runs" / args.name
    out.mkdir(parents=True, exist_ok=False)
    env = ClockEnv(args.envs, args.device, seed=args.seed, log_iterations=True, m4c=True)
    cfg = mirror_config()
    cfg["save_interval"] = args.smoke_updates + args.updates
    runner = OnPolicyRunner(env, cfg, log_dir=str(out), device=str(env.device))
    runner.logger.git_status_repos.clear()
    saved = torch.load(args.warm_start, weights_only=True, map_location=env.device)
    load_warm_start(runner.alg.actor, saved["actor_state_dict"])
    load_warm_start(runner.alg.critic, saved["critic_state_dict"])
    rows = []
    started = perf_counter()

    def record(_runner, iteration, losses, _stats):
        nonlocal started
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        now = perf_counter()
        row = dict(update=iteration + 1, **env.iteration_report(now - started), losses=losses)
        with (out / "iterations.jsonl").open("a") as log:
            log.write(json.dumps(row, allow_nan=False) + "\n")
        rows.append(row)
        started = perf_counter()

    def checkpoint(count):
        path = out / f"updates_{count}.pt"
        temporary = path.with_suffix(".tmp")
        runner.save(str(temporary), infos=dict(
            completed_updates=count, mirror_augmentation=True, seed=args.seed, yaw_curriculum_levels=[0, 0]))
        temporary.replace(path)

    runner.iteration_callbacks.append(record)
    runner.learn(args.smoke_updates)
    smoke = dict(updates=len(rows),
                 finite_rewards=all(row["nonfinite_rewards"] == 0 for row in rows),
                 positive_throughput=all(row["env_steps_per_s"] > 0 for row in rows),
                 finite_mirror_loss=all(math.isfinite(row["losses"]["symmetry"]) for row in rows))
    smoke["passed"] = len(rows) == args.smoke_updates and all(
        smoke[key] for key in ("finite_rewards", "positive_throughput", "finite_mirror_loss"))
    checkpoint(args.smoke_updates)
    (out / "smoke-gate.json").write_text(json.dumps(smoke, indent=2) + "\n")
    print(json.dumps(smoke), flush=True)
    if not smoke["passed"]:
        raise SystemExit(1)
    if args.updates:
        runner.learn(args.updates)
        checkpoint(args.smoke_updates + args.updates)


if __name__ == "__main__":
    main()
