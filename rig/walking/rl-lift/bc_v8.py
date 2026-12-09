"""Clone the v6 teacher into the v8 residual coordinates."""

import argparse
import json
from pathlib import Path

import numpy as np

from lift_bc_targets import motor_targets
from lift_task_v8 import policy_digest, require_nominal_feedback, verify_policy
from lift_v7_rules import INITIAL_GOAL, TRAIN_SEED_MAX, TRAIN_SEED_MIN
from smoke import save, warm_start


def collect(teacher, env, seeds, biases, rng, noise=0., learner=None):
    columns = {key: [] for key in ("obs", "teacher_ctrl", "teacher_pull", "executed_action",
                                   "executed_ctrl", "target",
                                   "unbounded_target", "seed", "tick", "active", "source")}
    task = env.task
    width = teacher.observation_space.shape[0]
    zero = np.zeros(task.m.nu)
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        while True:
            teacher_action, _ = teacher.predict(obs[:width], deterministic=True)
            teacher_action = np.clip(teacher_action, -1., 1.)
            tick = task.k - task.peak_tick
            bias = biases.get(tick)
            active = bias is not None
            applied = teacher_action[:-1] * task.residual_limit
            target, raw = motor_targets(applied, bias if active else zero, task.residual_limit)
            if learner is not None:
                executed, _ = learner.predict(obs, deterministic=True)
            elif noise and active:
                executed = np.clip(teacher_action + rng.normal(0., noise, teacher_action.shape), -1., 1.)
            else:
                executed = teacher_action
            values = (obs.copy(), applied, teacher_action[-1], executed.copy(), executed[:-1] * task.residual_limit,
                      np.r_[target, teacher_action[-1]], np.r_[raw, teacher_action[-1]],
                      seed, tick, active, 2 if learner is not None else int(bool(noise)))
            for key, value in zip(columns, values):
                columns[key].append(value)
            obs, _, done, truncated, _ = env.step(executed)
            if done or truncated:
                break
    return {key: np.asarray(values) for key, values in columns.items()}


def fit(student, data, epochs, batch_size, rng, learning_rate=1e-3):
    import torch

    policy = student.policy
    # The current MlpPolicy uses a parameter-free FlattenExtractor.
    params = list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters())
    optimizer = torch.optim.Adam(params, lr=learning_rate)
    obs = torch.as_tensor(data["obs"], dtype=torch.float32, device=policy.device)
    labels = torch.as_tensor(data["target"], dtype=torch.float32, device=policy.device)
    weights = torch.as_tensor(np.where(data["active"], 1., .10), dtype=torch.float32, device=policy.device)
    losses = []
    policy.set_training_mode(True)
    for epoch in range(epochs):
        total = 0.
        for rows in np.array_split(rng.permutation(len(obs)), (len(obs) + batch_size - 1) // batch_size):
            means = policy.get_distribution(obs[rows]).distribution.mean
            loss_per_tick = (means - labels[rows]).square().mean(dim=1)
            loss = (loss_per_tick * weights[rows]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(rows)
        losses.append(total / len(obs))
        print(f"BC epoch {epoch + 1}/{epochs}: weighted MSE {losses[-1]:.6f}", flush=True)
    policy.set_training_mode(False)
    return losses


def main():
    import sys

    if sys.argv[1:2] == ["robust-dagger"]:
        from dagger_v8f import main as robust_dagger

        return robust_dagger(sys.argv[2:], fit)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--bias-profile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new BC checkpoint zip")
    parser.add_argument("--deterministic-episodes", type=int, default=96)
    parser.add_argument("--noisy-episodes", type=int, default=48)
    parser.add_argument("--noise-std", type=float, default=.10)
    parser.add_argument("--dagger-rounds", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--dagger-episodes", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    report_path = args.out.with_suffix(".json")
    dataset_path = args.out.with_suffix(".npz")
    if args.out.suffix != ".zip" or any(path.exists() for path in (args.out, report_path, dataset_path)):
        parser.error("provide an unused .zip output path")
    if (min(args.deterministic_episodes, args.epochs, args.batch_size, args.dagger_episodes) < 1
            or args.noisy_episodes < 0 or not np.isfinite(args.noise_std) or args.noise_std < 0.):
        parser.error("invalid episode counts, training sizes or noise")
    require_nominal_feedback()
    verify_policy(args.bias_profile, args.policy)
    profile = json.loads(args.bias_profile.read_text(encoding="utf-8"))
    biases = dict(zip(profile["ticks"], np.asarray(profile["reference_ctrl_rad"])))

    import torch
    from stable_baselines3 import PPO
    from lift_env import LiftEnvV7, LiftEnvV8

    torch.set_num_threads(1)
    teacher = PPO.load(args.policy, device="cpu")
    demo = LiftEnvV7(pull_tau_ms=0)
    student_env = LiftEnvV8(pull_tau_ms=0, bias_profile=args.bias_profile)
    demo.set_hold_goal(INITIAL_GOAL)
    student_env.set_hold_goal(INITIAL_GOAL)
    rng = np.random.default_rng(809)
    n = args.deterministic_episodes + args.noisy_episodes + args.dagger_rounds * args.dagger_episodes
    seeds = TRAIN_SEED_MIN + rng.choice(TRAIN_SEED_MAX - TRAIN_SEED_MIN, size=n, replace=False)
    split = args.deterministic_episodes
    demo_end = split + args.noisy_episodes
    try:
        student = PPO("MlpPolicy", student_env, device="cpu", seed=33, n_steps=2, batch_size=2)
        warm_start(student, args.policy)
        data = collect(teacher, demo, seeds[:split].tolist(), biases, rng)
        if args.noisy_episodes:
            noisy = collect(teacher, demo, seeds[split:demo_end].tolist(), biases, rng, noise=args.noise_std)
            data = {k: np.concatenate((v, noisy[k])) for k, v in data.items()}
        losses = [fit(student, data, args.epochs, args.batch_size, rng)]
        for i in range(args.dagger_rounds):
            start = demo_end + i * args.dagger_episodes
            extra = collect(teacher, student_env, seeds[start:start + args.dagger_episodes].tolist(),
                            biases, rng, learner=student)
            data = {k: np.concatenate((v, extra[k])) for k, v in data.items()}
            losses.append(fit(student, data, max(1, args.epochs // 2), args.batch_size, rng))
        student.v8_bc_provenance = {"schema": 2, "teacher_sha256": policy_digest(args.policy),
                                    "bias_sha256": policy_digest(args.bias_profile)}
        student.save(args.out)
    finally:
        demo.close()
        student_env.close()
    np.savez_compressed(dataset_path, **data)
    active = data["unbounded_target"][data["active"], :-1]
    over = np.maximum(0., np.abs(active) - 1.)
    save(report_path, {"policy": str(args.policy), "bias_profile": str(args.bias_profile),
                       "episodes": n, "ticks": len(data["obs"]), "weighted_mse": losses,
                       "legacy_linear_clip_fraction": float(np.mean(over > 1e-9)) if over.size else 0.,
                       "legacy_linear_max_excess": float(over.max(initial=0.)),
                       "dagger_rounds": args.dagger_rounds, "dataset": str(dataset_path)})
    print(f"Saved {args.out}. Old linear labels outside bounds: "
          f"{(np.mean(over > 1e-9) if over.size else 0.):.2%}", flush=True)


if __name__ == "__main__":
    main()
