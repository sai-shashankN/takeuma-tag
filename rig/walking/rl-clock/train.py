"""Train the clock gait with batched Warp rollouts and PPO."""

import argparse
import json
import math
import os
import signal
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch
from rsl_rl.runners import OnPolicyRunner

from env import ClockEnv, DirectionalTurnCurriculum, HERE, M4C_PLACEMENT_ACTIONS, RHYTHM
from steering import load_steering_weights

ROLLOUT_STEPS = 24


def training_config(*, hips=None, m4b=False, m4c=False):
    model = dict(class_name="MLPModel", hidden_dims=[256, 128, 64], activation="elu",
                 obs_normalization=True)
    actor = dict(model, distribution_cfg=dict(class_name="GaussianDistribution", init_std=.3))
    if m4c:
        actor.update(class_name="steering:PlacementActor", m4c=True)
        actor["distribution_cfg"]["class_name"] = "steering:PlacementGaussian"
    elif m4b:
        actor.update(class_name="steering:PlacementActor")
    elif hips is not None:
        actor.update(class_name="steering:SteeringActor", hips=hips)
    return dict(
        num_steps_per_env=ROLLOUT_STEPS, save_interval=50, logger="tensorboard",
        obs_groups={"actor": ["policy"], "critic": ["policy"]},
        actor=actor,
        critic=model,
        algorithm=dict(class_name="PPO", num_learning_epochs=5, num_mini_batches=4,
                       learning_rate=.001, schedule="adaptive", desired_kl=.01,
                       clip_param=.2, value_loss_coef=1., entropy_coef=.01,
                       gamma=.99, lam=.95, max_grad_norm=1.),
    )


class TrainingStopped(Exception):
    """Stop the runner after its current PPO update finishes."""


def save_update(runner, out, completed, curriculum=None):
    path = out / f"updates_{completed}.pt"
    temporary = out / f".{path.name}.tmp"
    try:
        info = {"completed_updates": completed}
        if isinstance(curriculum, DirectionalTurnCurriculum):
            info["yaw_curriculum_levels"] = curriculum.levels.copy()
        elif curriculum is not None:
            info["yaw_curriculum_level"] = curriculum.level
        runner.save(str(temporary), infos=info)
        with temporary.open("rb") as file:
            os.fsync(file.fileno())
        temporary.replace(path)
        directory = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)
    return path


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


def extend_for_rhythm(model, state, at):
    """Grow a saved walker by one observation (inserted at `at`, neutral) and one action (appended, starts at 0)."""
    target, state = model.state_dict(), dict(state)
    for key, new in target.items():
        old = state.get(key)
        if old is None or old.shape == new.shape:
            continue
        is_input = old.dim() >= 2 or "normalizer" in key     # 1-D tensors are per-action unless a normaliser
        if is_input and old.shape[:-1] == new.shape[:-1] and new.shape[-1] == old.shape[-1] + 1:
            # A new observation column: weights 0; normaliser centred on rate 1.
            fill = {"_mean": 1., "_var": .04, "_std": .2}.get(key.rsplit(".", 1)[-1], 0.)
            col = torch.full((*old.shape[:-1], 1), fill, dtype=old.dtype, device=old.device)
            state[key] = torch.cat((old[..., :at], col, old[..., at:]), dim=-1) if new.shape[-1] - 1 > at \
                else torch.cat((old, col), dim=-1)
        elif old.dim() and old.shape[1:] == new.shape[1:] and new.shape[0] == old.shape[0] + 1:
            fill = .25 if key.endswith("std_param") else 0.
            state[key] = torch.cat((old, torch.full((1, *old.shape[1:]), fill, dtype=old.dtype, device=old.device)))
        else:
            raise ValueError(f"cannot extend {key}: {tuple(old.shape)} -> {tuple(new.shape)}")
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--name", default="clock")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke-gate", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--m3", action="store_true", help="20 s robustness environment")
    modes.add_argument("--m4", action="store_true", help="20 s steering environment")
    modes.add_argument("--m4b", action="store_true", help="swing placement and turn-command curriculum")
    modes.add_argument("--m4c", action="store_true", help="loaded-hip turning with per-direction curriculum")
    parser.add_argument("--step-through", action="store_true",
                        help="reward each stilt for landing ahead of the other (alternate, stair-like steps)")
    checkpoints = parser.add_mutually_exclusive_group()
    checkpoints.add_argument("--resume", type=Path, help="warm-start the actor and critic from a checkpoint")
    checkpoints.add_argument("--continue-from", type=Path,
                             help="continue the same variant with optimizer state and update numbering")
    args = parser.parse_args()
    if args.envs < 1 or args.iters < 1:
        parser.error("--envs and --iters must be positive")
    if args.smoke_gate and args.iters < 4:
        parser.error("--smoke-gate needs at least four iterations")
    if Path(args.name).name != args.name or args.name in ("", ".", ".."):
        parser.error("--name must be one directory name")
    if version("rsl-rl-lib") != "6.1.0":
        raise RuntimeError("This trainer targets rsl-rl-lib 6.1.0")
    stop_signal = None

    def request_stop(signum, _frame):
        nonlocal stop_signal
        stop_signal = stop_signal or signal.Signals(signum)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    out = HERE / "runs" / args.name
    out.mkdir(parents=True, exist_ok=False)
    env = ClockEnv(args.envs, args.device, log_iterations=True, m3=args.m3, m4=args.m4, m4b=args.m4b, m4c=args.m4c,
                   step_through=args.step_through)
    cfg = training_config(hips=env.rig.hip_pitch if args.m4 else None, m4b=args.m4b, m4c=args.m4c)
    if env.m3:
        # Keep the runner's initial and final saves plus the exact update milestones below.
        cfg["save_interval"] = args.iters
    runner = OnPolicyRunner(env, cfg, log_dir=str(out), device=str(env.device))
    # The local library lives inside this checkout. Keep the run log scoped to training.
    runner.logger.git_status_repos.clear()
    if args.continue_from is not None:
        info = runner.load(str(args.continue_from), map_location=str(env.device)) or {}
        if env.m4b:
            if env.m4c:
                env.curriculum.set_levels(info.get("yaw_curriculum_levels", [0, 0]))
            else:
                env.curriculum.level = info.get("yaw_curriculum_level", 0)
            env.reset(torch.ones(env.num_envs, dtype=torch.bool, device=env.device))
        print(f"Continuing from {args.continue_from}", flush=True)
    elif args.resume is not None:
        if env.m4:
            saved = torch.load(args.resume, weights_only=True, map_location=env.device)
            if env.rhythm and saved["actor_state_dict"]["distribution.std_param"].numel() < env.num_actions:
                # The rhythm input sits right after the speed command; the rhythm action is the last output.
                at = env.get_observations()["policy"].shape[1] - 4
                for key in ("actor_state_dict", "critic_state_dict"):
                    model = runner.alg.actor if key == "actor_state_dict" else runner.alg.critic
                    saved[key] = extend_for_rhythm(model, saved[key], at)
                print(f"Added the rhythm input (obs {at}) and output to {args.resume}", flush=True)
            load_steering_weights(runner.alg.actor, saved["actor_state_dict"])
            load_steering_weights(runner.alg.critic, saved["critic_state_dict"])
            if args.m4c and not env.rhythm and saved["actor_state_dict"]["distribution.std_param"].numel() < env.num_actions:
                with torch.no_grad():
                    runner.alg.actor.distribution.std_param[-M4C_PLACEMENT_ACTIONS:] = .25
            if "mlp.0.weight" in saved["actor_state_dict"] and "mlp.yaw_gain" not in saved["actor_state_dict"]:
                # M3 hip samples have std near 5, which buries the bounded steering adjustment.
                with torch.no_grad():
                    runner.alg.actor.distribution.std_param[env.rig.hip_pitch] = .3
        else:
            runner.load(str(args.resume), load_cfg={"actor": True, "critic": True},
                        map_location=str(env.device))
        print(f"Warm-started actor and critic from {args.resume}", flush=True)
    previous_updates = 0 if runner.current_learning_iteration is None else runner.current_learning_iteration + 1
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

    def save_milestone(active_runner, iteration, _losses, _stats):
        completed = iteration + 1
        if completed % 100 == 0:
            save_update(active_runner, out, completed, env.curriculum)
        if stop_signal is not None:
            raise TrainingStopped

    runner.iteration_callbacks.extend((log_iteration, save_milestone))
    try:
        if stop_signal is None:
            runner.learn(args.iters)
    except TrainingStopped:
        pass
    if stop_signal is not None:
        completed = previous_updates + len(rows)
        path = save_update(runner, out, completed, env.curriculum)
        print(f"{stop_signal.name}: saved {path} after {completed} complete updates", flush=True)
        raise SystemExit(128 + int(stop_signal))
    if env.m4b and (previous_updates + len(rows)) % 100:
        save_update(runner, out, previous_updates + len(rows), env.curriculum)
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
