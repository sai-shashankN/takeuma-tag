"""Opt-in noise-injected DAgger for the unchanged v8 lift task."""

import argparse
from functools import partial
from pathlib import Path
from shutil import copyfile

import numpy as np

from lift_bc_targets import motor_targets, read_bc_provenance
from lift_gaussian import gaussian_mean
from lift_task_v8 import policy_digest, require_nominal_feedback, verify_policy
from lift_v7_rules import INITIAL_GOAL, TRAIN_SEED_MAX, TRAIN_SEED_MIN, VALIDATION_SEEDS
from sweep_action_noise import NOISE_SEED, assess, noisy_action


ACTION_SIGMA = .05
POSITION_JITTER = .00015
VELOCITY_JITTER = .001
TRAIN_RNG_SEED = 80906
TARGET_FULL = 60


def beta_schedule(rounds):
    return np.linspace(.8, .1, rounds)


def jitter_reset(task, rng):
    """Add training-only qpos tangent and qvel noise and refresh reset caches."""
    import mujoco

    from contact_geometry import cap_floor_clearance

    m, d = task.m, task.d
    mujoco.mj_integratePos(m, d.qpos, rng.normal(0., POSITION_JITTER, m.nv), 1.)
    d.qvel[:] += rng.normal(0., VELOCITY_JITTER, m.nv)
    mujoco.mj_forward(m, d)
    task.caps, task.shoes, task.cop, task.shoe_xy = task.contacts()
    task.force_history[:] = np.r_[task.caps, task.shoes]
    task.previous_shoe = task.shoes[1]
    task.previous_clearance = cap_floor_clearance(m, d, task.rig.tips[1], task.rig.floor)
    return task.observation()


def collect_round(teacher, student, env, seeds, beta):
    obs_rows, labels, active_rows = [], [], []
    teacher_ticks = 0
    task = env.task
    width = teacher.observation_space.shape[0]
    limits = task.residual_limit
    zero = np.zeros_like(limits)
    for index, seed in enumerate(seeds, 1):
        if not TRAIN_SEED_MIN <= seed < TRAIN_SEED_MAX:
            raise ValueError(f"collection seed {seed} is outside the training pool")
        rng = np.random.default_rng([TRAIN_RNG_SEED, seed])
        env.reset(seed=int(seed))
        obs = jitter_reset(task, rng)
        while True:
            old_action, _ = teacher.predict(obs[:width], deterministic=True)
            old_action = np.clip(old_action, -1., 1.)
            bias = task.centre_by_tick.get(task.k - task.peak_tick)
            active = bias is not None
            target, _ = motor_targets(old_action[:-1] * limits, bias * limits if active else zero, limits)
            label = np.r_[target, old_action[-1]].astype(np.float32)
            obs_rows.append(obs.copy())
            labels.append(label)
            active_rows.append(active)
            if rng.random() < beta:
                action = label
                teacher_ticks += 1
            else:
                action = noisy_action(gaussian_mean(student, obs), ACTION_SIGMA, rng)
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
        if index % 50 == 0:
            print(f"collected {index}/{len(seeds)} episodes", flush=True)
    return {"obs": np.asarray(obs_rows, dtype=np.float32), "target": np.asarray(labels, dtype=np.float32),
            "active": np.asarray(active_rows)}, teacher_ticks


def score(clean, noisy):
    return clean["successes"], noisy["successes"], -clean["falls"], -noisy["falls"]


def stop_reason(clean, rounds_completed, stale_rounds):
    if clean["successes"] >= TARGET_FULL:
        return "reached 60 deterministic full successes on validation"
    if rounds_completed >= 4 and stale_rounds >= 2:
        return "validation full-success counts did not improve for two rounds"
    return None


def main(argv, fit):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True, help="v6 teacher checkpoint")
    parser.add_argument("--init-from", type=Path, required=True, help="v8 BC student checkpoint")
    parser.add_argument("--bias-profile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--rounds", type=int, choices=(4, 5), default=5)
    parser.add_argument("--episodes-per-round", type=int, default=250)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=12, help="parallel validation workers")
    args = parser.parse_args(argv)
    if min(args.episodes_per_round, args.epochs, args.batch_size) < 1 or not 1 <= args.workers <= len(VALIDATION_SEEDS):
        parser.error("episode, epoch and batch counts must be positive and workers must be in 1–120")
    if args.out.exists():
        parser.error("provide an unused output directory")
    require_nominal_feedback()
    verify_policy(args.bias_profile, args.policy)
    provenance = read_bc_provenance(args.init_from, args.bias_profile, args.policy)

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv

    from lift_env import LiftEnvV8, LiftEvalEnvV8
    from smoke import save

    torch.set_num_threads(1)
    teacher = PPO.load(args.policy, device="cpu")
    student = PPO.load(args.init_from, device="cpu")
    teacher.policy.set_training_mode(False)
    student.policy.set_training_mode(False)
    student.v8_bc_provenance = provenance
    rng = np.random.default_rng(TRAIN_RNG_SEED)
    seeds = TRAIN_SEED_MIN + rng.choice(TRAIN_SEED_MAX - TRAIN_SEED_MIN,
                                      size=(args.rounds, args.episodes_per_round), replace=False)
    betas = beta_schedule(args.rounds)
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "config.json", {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                                   "student_sha256": policy_digest(args.init_from), "bc_provenance": provenance,
                                   "betas": betas.tolist(), "train_seeds_by_round": seeds.tolist(),
                                   "train_rng_seed": TRAIN_RNG_SEED, "validation_noise_seed": NOISE_SEED,
                                   "validation_seeds": VALIDATION_SEEDS, "hold_goal_s": INITIAL_GOAL,
                                   "action_sigma": ACTION_SIGMA, "position_jitter": POSITION_JITTER,
                                   "velocity_jitter": VELOCITY_JITTER, "bc_learning_rate": .0003})
    env = LiftEnvV8(pull_tau_ms=0, bias_profile=args.bias_profile)
    pool = None
    best = data = None
    best_successes = (-1, -1)
    stale = 0
    try:
        if student.observation_space != env.observation_space or student.action_space != env.action_space:
            raise ValueError("student checkpoint spaces differ from the v8 environment")
        if teacher.action_space != env.action_space or teacher.observation_space.shape[0] + 4 != env.observation_space.shape[0]:
            raise ValueError("teacher must use the v6 observation prefix and the same action box")
        env.set_hold_goal(INITIAL_GOAL)
        factory = partial(LiftEvalEnvV8, pull_tau_ms=0, bias_profile=args.bias_profile)
        pool = SubprocVecEnv([factory] * args.workers, start_method="spawn")
        for number, (beta, round_seeds) in enumerate(zip(betas, seeds.tolist()), 1):
            print(f"round {number}/{args.rounds}, teacher-execution probability {beta:.3f}", flush=True)
            extra, teacher_ticks = collect_round(teacher, student, env, round_seeds, float(beta))
            data = extra if data is None else {k: np.concatenate((v, extra[k])) for k, v in data.items()}
            losses = fit(student, data, args.epochs, args.batch_size, rng, learning_rate=.0003)
            checkpoint = args.out / f"round-{number:02d}.zip"
            student.save(checkpoint)
            clean = assess(student, pool, 0.)
            noisy = assess(student, pool, ACTION_SIGMA)
            ranking = score(clean, noisy)
            if best is None or ranking > best:
                best, best_round = ranking, number
                copyfile(checkpoint, args.out / "best.zip")
            if ranking[:2] > best_successes:
                best_successes, stale = ranking[:2], 0
            else:
                stale += 1
            reason = stop_reason(clean, number, stale)
            if reason is None and number == args.rounds:
                reason = "completed the round budget"
            save(checkpoint.with_suffix(".json"), {"round": number, "beta": float(beta),
                 "teacher_ticks": teacher_ticks, "student_ticks": len(extra["obs"]) - teacher_ticks,
                 "aggregate_ticks": len(data["obs"]), "weighted_mse": losses,
                 "deterministic": clean, "noisy": noisy, "best_round": best_round,
                 "stale_rounds": stale, "stop_reason": reason})
            if reason is not None:
                print(f"{reason}. Best round {best_round:02d} saved to {args.out / 'best.zip'}", flush=True)
                break
    finally:
        if pool is not None:
            pool.close()
        env.close()
