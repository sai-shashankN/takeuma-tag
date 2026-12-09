"""Train a clipped-PPO residual policy and export NumPy-only inference."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np

from balance_lab import (ACTION_SIZE, END_SECONDS, FEATURES, FORMAT, HOLDOUT_SEED,
                         SAGITTAL, Episode, compare, play, read_linear, starts)
from landing_search import NAMES, LandingEpisode, get_profile
from recovery import write_checkpoint


ACTOR_WIDTH = 48
LOG_2PI = float(np.log(2.0 * np.pi))
WORKER_ENV = None


def network(bundle, observations):
    activations = observations
    for weight, bias in bundle[:-1]:
        activations = np.tanh(activations @ weight.T + bias)
    weight, bias = bundle[-1]
    return activations @ weight.T + bias


def mean_action(actor, teacher, observations):
    return network(actor, observations) + observations @ teacher.T


def read_policy(path):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if record.get("format") != FORMAT or record.get("method") != "PPO":
        raise ValueError("Incorrect PPO checkpoint format")
    actor = [(np.asarray(layer["weight"], np.float32), np.asarray(layer["bias"], np.float32))
             for layer in record["actor"]]
    teacher = np.asarray(record["teacher"], np.float32)
    if not np.isfinite(teacher).all() or any(
        not np.isfinite(w).all() or not np.isfinite(b).all() for w, b in actor
    ):
        raise ValueError("Non-finite PPO checkpoint")
    return record, actor, teacher


def make_episode(baseline, seconds, drift_cost, base_gain, profile):
    if profile is None:
        return Episode(baseline, seconds, drift_cost, base_gain)
    env = LandingEpisode(baseline, seconds, drift_cost, base_gain)
    env.configure(profile)
    return env


def init_worker(baseline, seconds, drift_cost, base_gain, profile):
    global WORKER_ENV
    WORKER_ENV = make_episode(baseline, seconds, drift_cost, base_gain, profile)


def collect(job):
    trial, actor, teacher, log_std, seed, horizon = job
    env = WORKER_ENV
    env.seconds = horizon
    rng = np.random.default_rng(seed)
    sigma = np.exp(log_std)
    observations, actions, log_probs, rewards = [], [], [], []
    observation = env.reset(trial)
    while True:
        mean = mean_action(actor, teacher, observation)
        noise = rng.standard_normal(ACTION_SIZE, dtype=np.float32)
        raw = mean + sigma * noise
        following, reward, terminated, truncated = env.step(np.tanh(raw))
        observations.append(observation)
        actions.append(raw)
        log_probs.append(np.sum(-.5 * (noise ** 2 + LOG_2PI) - log_std))
        rewards.append(reward)
        observation = following
        if terminated or truncated:
            return (
                np.array(observations), np.array(actions), np.array(log_probs, dtype=np.float32),
                np.array(rewards, dtype=np.float32), observation, terminated, env.metrics(),
            )


def actor_layers(actor):
    return [(layer.weight.detach().numpy().copy(), layer.bias.detach().numpy().copy())
            for layer in actor if hasattr(layer, "weight")]


def make_teacher(path, observations, profile_teacher=None):
    matrix = np.zeros((ACTION_SIZE, observations), dtype=np.float32)
    weights = read_linear(path) if path else profile_teacher
    if weights is not None:
        weights = weights.reshape(ACTION_SIZE, FEATURES)
        matrix[:SAGITTAL, :FEATURES] = weights[:SAGITTAL]
        matrix[SAGITTAL:, FEATURES:2 * FEATURES] = weights[SAGITTAL:]
    return matrix


def gae(episodes, critic, torch, gamma=.99, decay=.95):
    observations = np.concatenate([r[0] for r in episodes])
    endings = np.stack([r[4] for r in episodes])
    with torch.no_grad():
        values = critic(torch.from_numpy(observations)).squeeze(1).numpy()
        bootstraps = critic(torch.from_numpy(endings)).squeeze(1).numpy()
    full_advantage = np.empty_like(values)
    at = 0
    for episode, bootstrap in zip(episodes, bootstraps):
        rewards, terminal = episode[3], episode[5]
        cutoff = at + len(rewards)
        next_value = 0.0 if terminal else float(bootstrap)
        advantage = 0.0
        for offset in range(len(rewards) - 1, -1, -1):
            i = at + offset
            delta = rewards[offset] + gamma * next_value - values[i]
            advantage = delta + gamma * decay * advantage
            full_advantage[i] = advantage
            next_value = values[i]
        at = cutoff
    returns = full_advantage + values
    normalized = (full_advantage - full_advantage.mean()) / (full_advantage.std() + 1e-8)
    return tuple(torch.from_numpy(a) for a in (
        observations, np.concatenate([r[1] for r in episodes]),
        np.concatenate([r[2] for r in episodes]), normalized, returns,
    ))


def optimize(batch, actor, critic, log_std, teacher, optimizer, torch):
    obs, action, old_log_prob, advantage, returns = batch
    parameters = list(actor.parameters()) + list(critic.parameters()) + [log_std]
    for _ in range(4):
        for index in torch.randperm(len(obs)).split(256):
            features = obs[index]
            mu = actor(features) + features @ teacher.T
            value = critic(features).squeeze(1)
            normal = (action[index] - mu) / log_std.exp()
            log_prob = (-.5 * (normal.square() + LOG_2PI) - log_std).sum(dim=1)
            log_ratio = log_prob - old_log_prob[index]
            ratio = log_ratio.exp()
            if torch.mean(ratio - 1 - log_ratio).detach().item() > .025:
                return
            objective = torch.minimum(
                ratio * advantage[index], ratio.clamp(.8, 1.2) * advantage[index],
            ).mean()
            entropy = (log_std + .5 * (1.0 + LOG_2PI)).sum()
            loss = -objective + .50 * (returns[index] - value).square().mean() - .0005 * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, .60)
            optimizer.step()
            with torch.no_grad():
                log_std.clamp_(-4, -0.7)


def simultaneous_trials(seed, update, count, strength, friction, shove):
    nearby = tuple(starts(seed + 13_489 * update, count - 1, strength, friction, shove))
    nominal = nearby[0]
    return [nominal if i % 6 == 0 else trial for i, trial in enumerate(nearby)]


def validation(env, actor, teacher, trials):
    rows = [play(env, lambda obs: np.tanh(mean_action(actor, teacher, obs)), trial)
            for trial in trials]
    scores = [row["score"] for row in rows]
    score = .70 * float(np.mean(scores)) + .30 * min(scores)
    return (sum(row["passed_strict"] for row in rows), sum(row["passed_relaxed"] for row in rows), score)


def pack(actor):
    return [{"weight": weight.tolist(), "bias": bias.tolist()} for weight, bias in actor]


def train(args):
    import torch
    from torch import nn

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    profile, profile_teacher = None, None
    if args.prefix:
        profile, profile_teacher, gain = get_profile(args.prefix)
        if args.base_gain is None:
            args.base_gain = gain
    if args.base_gain is None:
        args.base_gain = 1.0
    profile_values = profile.tolist() if profile is not None else None
    env = make_episode(args.baseline, args.seconds, args.drift_cost, args.base_gain, profile)
    obs_size = len(env.reset(next(starts(args.seed, 0, 0))))
    actor = nn.Sequential(nn.Linear(obs_size, ACTOR_WIDTH), nn.Tanh(),
                          nn.Linear(ACTOR_WIDTH, ACTOR_WIDTH), nn.Tanh(),
                          nn.Linear(ACTOR_WIDTH, ACTION_SIZE))
    critic = nn.Sequential(nn.Linear(obs_size, ACTOR_WIDTH), nn.Tanh(),
                           nn.Linear(ACTOR_WIDTH, ACTOR_WIDTH), nn.Tanh(), nn.Linear(ACTOR_WIDTH, 1))
    with torch.no_grad():
        actor[-1].weight.zero_()
        actor[-1].bias.zero_()
    log_std = nn.Parameter(torch.full((ACTION_SIZE,), np.log(args.noise), dtype=torch.float32))
    optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()) + [log_std], lr=args.lr)
    teacher = make_teacher(args.teacher, obs_size, profile_teacher)
    begin = 1
    best = (-1, -1, -np.inf)
    sample_count = 0
    latest = args.output.with_suffix(".latest.pt")
    if args.resume:
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if (
            saved["seed"] != args.seed or saved["seconds"] != args.seconds
            or saved.get("base_gain", 1.0) != args.base_gain
            or saved.get("profile") != profile_values
        ):
            raise ValueError("Resume expects the same seed, episode length, prefix, and controller gain")
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
        with torch.no_grad():
            log_std.copy_(saved["log_std"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.random.set_rng_state(saved["rng"])
        teacher = saved["teacher"].numpy()
        begin = saved["update"] + 1
        best = tuple(saved["best"])
        sample_count = saved["samples"]
    teacher_tensor = torch.from_numpy(teacher)
    heldout = tuple(starts(args.seed + 773_627, 9, args.strength, args.friction, args.shove))
    timer = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(args.baseline, args.seconds, args.drift_cost,
                                       args.base_gain, profile)) as workers:
        for update in range(begin, args.updates + 1):
            snapshot = actor_layers(actor)
            spread = log_std.detach().numpy().copy()
            progress = min(1.0, update / max(1, args.ramp_updates))
            horizon = args.initial_seconds + (args.seconds - args.initial_seconds) * progress
            trials = simultaneous_trials(args.seed, update, args.episodes,
                                         args.strength * (.45 + .55 * progress),
                                         args.friction * progress, args.shove * progress)
            jobs = ((trial, snapshot, teacher, spread, args.seed + 19_999 * update + i, horizon)
                    for i, trial in enumerate(trials))
            episodes = list(workers.map(collect, jobs))
            batch = gae(episodes, critic, torch)
            sample_count += len(batch[0])
            optimize(batch, actor, critic, log_std, teacher_tensor, optimizer, torch)
            if update in (begin, args.updates) or update % 10 == 0:
                snapshot = actor_layers(actor)
                metrics = validation(env, snapshot, teacher, heldout)
                if metrics > best:
                    best = metrics
                    write_checkpoint(args.output, {
                        "format": FORMAT, "method": "PPO", "baseline": args.baseline.name, "seed": args.seed,
                        "update": update, "samples": sample_count, "seconds": args.seconds,
                        "base_gain": args.base_gain,
                        "shove_limit_n": args.shove,
                        "profile": dict(zip(NAMES, profile_values)) if profile_values else None,
                        "selection": list(best), "selection_trials": len(heldout),
                        "actor": pack(snapshot), "teacher": teacher.tolist(),
                    })
                print(f"PPO {update}/{args.updates} | {sample_count:,} decisions | "
                      f"strict {metrics[0]}/{len(heldout)} | relaxed {metrics[1]}/{len(heldout)} | "
                      f"score {metrics[2]:.3f} | {time.perf_counter() - timer:.1f} s", flush=True)
            if update % 20 == 0 or update == args.updates:
                temp = latest.with_suffix(".tmp")
                torch.save({
                    "actor": actor.state_dict(), "critic": critic.state_dict(), "log_std": log_std.detach(),
                    "optimizer": optimizer.state_dict(), "rng": torch.random.get_rng_state(),
                    "teacher": teacher_tensor, "best": best, "update": update, "samples": sample_count,
                    "seed": args.seed, "seconds": args.seconds, "base_gain": args.base_gain,
                    "profile": profile_values,
                }, temp)
                temp.replace(latest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--baseline", type=Path, default=Path(__file__).with_name("step-policy.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("balance-ppo.json"))
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--prefix", type=Path, help="initialize from a tuned landing profile and its teacher")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--updates", type=int, default=180)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--ramp-updates", type=int, default=100)
    parser.add_argument("--seconds", type=float, default=END_SECONDS)
    parser.add_argument("--initial-seconds", type=float, help="begin training with a shorter episode cutoff")
    parser.add_argument("--drift-cost", type=float, default=1.3)
    parser.add_argument("--base-gain", type=float, help="scale of the inherited motor corrections")
    parser.add_argument("--strength", type=float, default=.06)
    parser.add_argument("--friction", type=float, default=.10)
    parser.add_argument("--shove", type=float, default=0.0, help="maximum random 0.10 s force in newtons")
    parser.add_argument("--noise", type=float, default=.11)
    parser.add_argument("--lr", type=float, default=.00025)
    parser.add_argument("--seed", type=int, default=184_437)
    parser.add_argument("--test-seed", type=int, default=HOLDOUT_SEED)
    args = parser.parse_args()
    if args.initial_seconds is None:
        args.initial_seconds = args.seconds
    if not all(np.isfinite(v) for v in (args.seconds, args.drift_cost, args.strength, args.friction,
                                       args.noise, args.lr, args.initial_seconds, args.shove)) or (
        args.base_gain is not None and not np.isfinite(args.base_gain)
    ):
        parser.error("settings must be finite")
    if (not 2 <= args.initial_seconds <= args.seconds or min(args.drift_cost, args.strength, args.shove) < 0
            or not 0 <= args.friction < 1 or (args.base_gain is not None and args.base_gain < 0)
            or not .02 <= args.noise <= .49 or args.lr <= 0
            or min(args.workers, args.updates, args.ramp_updates) < 1 or args.episodes < 2):
        parser.error("invalid horizon, scale, or sample count")
    if args.mode == "train":
        train(args)
    else:
        record, actor, teacher = read_policy(args.output)
        if record.get("profile"):
            parser.error("use benchmark_balance.py to compare a PPO checkpoint with a custom prefix")
        env = Episode(args.baseline, args.seconds, args.drift_cost, record.get("base_gain", 1.0))
        report = compare(env, lambda obs: np.tanh(mean_action(actor, teacher, obs)),
                         args.test_seed, args.episodes - 1, args.strength, args.friction)
        report["policy_update"] = record["update"]
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
