"""Imitate the chaser guide, warm up against stage 1, then train by self-play."""
import argparse
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brake_nav import advantages, run_path
from maze_chase import (CAUGHT, CHASER, CHASER_FELL, COMPLETED, RUNNER, RUNNER_FELL, SIDES,
                        TIMEOUT, GameStats, MazeChase, add_game_args, load_policy, make_net, newest_stage1, save_policy,
                        widen_runner)
from maze_dodge import DuoRunner, with_mode
from maze_nav import BC_CAPACITY, GAMMA, TEACHER_SETTINGS, keep_dagger_labels, load_nav
from tools.maze_teacher import teacher_raw
from walker_bank import set_game_pushes

BETAS = (1., .7, .4, .2, 0., 0.)
SNAPSHOT_INTERVAL = 25
# The runner's critic keeps its stage-1 scale. The chaser's starts from zero and stalls on raw returns of
# about +/-30, so it learns a tenth of them. Actor advantages are normalised, so the policy sees no change.
REWARD_SCALE = (1., .1)
POOL_CAPACITY = 32
DAGGER_LOOKAHEAD = 5


def terminal_advantages(rewards, values, next_values, done):
    return advantages(rewards, values, next_values.masked_fill(done, 0.), done, GAMMA, lam=.95)


def pfsp_weights(win_rates):
    return (1. - np.asarray(win_rates)) ** 2 + .05


@dataclass(eq=False)
class Opponent:
    policy: object
    results: deque = field(default_factory=lambda: deque(maxlen=200))
    version: int = 0

    @property
    def win_rate(self):
        return sum(self.results) / len(self.results) if self.results else .5


class Pool:
    def __init__(self, net, permanent, *, newest_share=.35, permanent_share=.15, capacity=POOL_CAPACITY):
        self.current = Opponent(freeze(net))
        self.permanent = [Opponent(policy) for policy in permanent]
        self.snapshots = deque(maxlen=capacity)
        self.newest_share, self.permanent_start = newest_share, 1. - permanent_share

    def refresh(self, net):
        self.current.policy.load_state_dict(net.state_dict())
        self.current.version += 1
        self.current.results.clear()

    def add(self, net):
        self.snapshots.append(Opponent(freeze(net)))

    def sample(self, rng, size):
        groups = rng.random(size)
        picks = [self.current] * size
        fixed = np.flatnonzero(groups >= self.permanent_start)
        for i, idx in zip(fixed, rng.integers(len(self.permanent), size=len(fixed))):
            picks[i] = self.permanent[idx]
        if self.snapshots:
            historical = np.flatnonzero((groups >= self.newest_share) & (groups < self.permanent_start))
            weights = pfsp_weights([opponent.win_rate for opponent in self.snapshots])
            for i, idx in zip(historical, rng.choice(len(weights), size=len(historical), p=weights / weights.sum())):
                picks[i] = self.snapshots[idx]
        return picks

    def metrics(self):
        rates = [p.win_rate for p in (self.current, *self.snapshots, *self.permanent)]
        return dict(size=len(rates), snapshots=len(self.snapshots), permanent=len(self.permanent),
                    min_win_rate=min(rates), mean_win_rate=float(np.mean(rates)),
                    current_version=self.current.version, current_games=len(self.current.results),
                    current_win_rate=self.current.win_rate)


def freeze(net):
    if isinstance(net, DuoRunner):
        return DuoRunner(freeze(net.collector), freeze(net.dodger), net.on, net.off)
    return deepcopy(net).eval().requires_grad_(False)


class Matchups:
    """Keep the opponent, its side (seat) and its action mode fixed for each game."""
    def __init__(self, game, pools, rng, *, seat=None, sampled_share=.3):
        self.game, self.pools, self.rng = game, pools, rng
        self.seat = (np.where(np.arange(game.n) < game.n // 2, RUNNER, CHASER) if seat is None
                     else np.full(game.n, seat))
        self.sampled_share = sampled_share
        self.pick = [None] * game.n
        self.versions = np.zeros(game.n, dtype=int)
        self.sampled = np.zeros(game.n, dtype=bool)

    def reset(self, indices):
        self.sampled[indices] = self.rng.random(len(indices)) < self.sampled_share
        for side, pool in enumerate(self.pools):
            if pool is None:
                continue
            games = indices[self.seat[indices] == side]
            for i, opponent in zip(games, pool.sample(self.rng, len(games))):
                self.pick[i] = opponent
                self.versions[i] = opponent.version

    def actions(self, side, obs, raw, *, runner_mode=None):
        learner = self.seat != side
        by_policy = {}
        for i in np.flatnonzero(~learner):
            by_policy.setdefault(self.pick[i], []).append(i)
        for opponent, indices in by_policy.items():
            ids = torch.as_tensor(indices, device=obs.device)
            policy = opponent.policy
            if isinstance(policy, str):
                actions = (teacher_raw(self.game.runner, **TEACHER_SETTINGS) if policy == "scripted"
                           else self.game.guide(pursuit=True) if policy == "pursuit" else self.game.guide())
                raw[ids] = actions[ids]
            elif isinstance(policy, DuoRunner):
                mode = runner_mode[ids]
                runner_obs = obs[ids]
                actions = policy(runner_obs, mode)
                noisy = torch.as_tensor(self.sampled[indices], device=obs.device) & mode
                actions[noisy] = policy.dodger.dist(with_mode(runner_obs[noisy], mode[noisy])).sample()
                raw[ids] = actions
            else:
                dist = policy.dist(obs[ids, :policy.actor[0].in_features])
                noisy = torch.as_tensor(self.sampled[indices], device=obs.device)
                raw[ids] = torch.where(noisy[:, None], dist.sample(), dist.mean)
        return torch.as_tensor(learner, device=obs.device)

    def finish(self, indices, outcomes):
        runner_wins = (COMPLETED, CHASER_FELL)
        chaser_wins = (CAUGHT, RUNNER_FELL, TIMEOUT)
        for i, outcome in zip(indices, outcomes):
            opponent = self.pick[i]
            if self.versions[i] == opponent.version:
                wins = chaser_wins if self.seat[i] == RUNNER else runner_wins
                opponent.results.append(int(outcome in wins))
        self.reset(indices)


def self_play_snapshots(out):
    """Self-play rounds saved for both sides, oldest first."""
    rounds = [{int(path.stem.split("-")[1]) for path in out.glob(f"{side}-*.pt") if path.stem.split("-")[1].isdigit()}
              for side in SIDES]
    return sorted(set.intersection(*rounds))


def keep_log_until(out, last, *, phase="C"):
    """Drop rows in the resumed phase after the snapshot and keep a backup."""
    path = out / "log.jsonl"
    lines = path.read_text().splitlines()
    path.with_name(f"log-before-resume-{last}.jsonl").write_text("\n".join(lines) + "\n")
    kept = []
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:  # A crash can cut the last line short.
            continue
        if row["phase"] != phase or row["phase_round"] <= last:
            kept.append(line)
    path.write_text("".join(line + "\n" for line in kept))
    return len(kept)


def optimizer(net):
    return torch.optim.Adam([dict(params=[*net.actor.parameters(), net.log_std], lr=1e-4),
                             dict(params=net.critic.parameters(), lr=1e-3)])


def update(net, opt, transitions, *, train_actor, beta=0., reward_scale=1., log_std_floor=-2.):
    obs, raw, logp, values, next_values, done, rewards, eligible, labels = map(torch.stack, zip(*transitions))
    rewards = rewards * reward_scale
    advantage = terminal_advantages(rewards, values, next_values, done)
    returns = (advantage + values).flatten()
    advantage = advantage.flatten()
    obs, raw, logp, labels = (item.flatten(0, 1) for item in (obs, raw, logp, labels))
    actor_mask = eligible.flatten() & train_actor
    train_actor = bool(actor_mask.any())
    if train_actor:
        actor_adv = advantage[actor_mask]
        advantage = (advantage - actor_adv.mean()) / (actor_adv.std(unbiased=False) + 1e-8)

    def policy_metrics():
        if not train_actor:
            return dict(kl=None, clip_fraction=None, entropy=None)
        dist = net.dist(obs[actor_mask])
        ratio = dist.log_prob(raw[actor_mask]).sum(-1) - logp[actor_mask]
        return dict(kl=(ratio.expm1() - ratio).mean().item(),
                    clip_fraction=(ratio.expm1().abs() > .2).float().mean().item(),
                    entropy=dist.entropy().sum(-1).mean().item())

    for epoch in range(1, 6):
        for ids in torch.randperm(len(obs), device=obs.device).chunk(4):
            loss = .5 * (net.critic(obs[ids]).squeeze(-1) - returns[ids]).square().mean()
            if train_actor:
                dist = net.dist(obs[ids])
                mask = actor_mask[ids]
                ratio = (dist.log_prob(raw[ids]).sum(-1) - logp[ids]).masked_fill(~mask, 0.).exp()
                surrogate = torch.minimum(ratio * advantage[ids], ratio.clamp(.8, 1.2) * advantage[ids])
                per_action = -surrogate - .002 * dist.entropy().sum(-1)
                if beta:
                    per_action += beta * (dist.mean.tanh() - labels[ids].tanh()).square().mean(-1)
                loss = loss + (per_action * mask).sum() / mask.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), .5, error_if_nonfinite=True)
            opt.step()
            if train_actor:
                with torch.no_grad():
                    net.log_std.clamp_(log_std_floor, -.5)
        with torch.no_grad():
            metrics = policy_metrics()
        if metrics["kl"] is not None and metrics["kl"] > .03:
            break
    with torch.no_grad():
        residual = returns - net.critic(obs).squeeze(-1)
        variance = returns.var(unbiased=False).item()
    return dict(actor_updated=train_actor, critic_updated=True, actor_samples=int(actor_mask.sum()),
                explained_variance=1 - residual.var(unbiased=False).item() / variance if variance else None,
                epochs=epoch, beta_bc=beta, **metrics)


class DaggerLabels:
    """Hold each decision until its five-decision fall window is known."""
    def __init__(self):
        self.pending = None

    @property
    def pending_rows(self):
        return 0 if self.pending is None else self.pending[1].numel()

    def add(self, rows, scrapes, falls, steps, *, final_steps=None):
        batch = (rows, scrapes, falls, steps)
        if self.pending is not None:
            batch = tuple(torch.cat((previous, new)) for previous, new in zip(self.pending, batch))
        rows, scrapes, falls, steps = batch
        keep = keep_dagger_labels(scrapes, falls, steps)
        if final_steps is None:
            stop = max(0, len(rows) - DAGGER_LOOKAHEAD)
            self.pending = tuple(values[stop:].clone() for values in batch)
            rows, keep = rows[:stop], keep[:stop]
        else:
            # An ended game's tail can be resolved. Discard the unresolved tail of games still in play.
            age = torch.arange(len(rows) - 1, -1, -1, device=steps.device)[:, None]
            keep &= (age >= DAGGER_LOOKAHEAD) | (age >= final_steps)
            self.pending = None
        return rows[keep], int((~keep).sum())


def fit_dagger(actor, opt, dataset, rows):
    dataset = torch.cat((dataset[max(0, len(dataset) + len(rows) - BC_CAPACITY):], rows[-BC_CAPACITY:]))
    if not len(dataset):
        return dataset, None
    for _ in range(4):
        total = 0.
        for idx in torch.randperm(len(dataset), device=dataset.device).split(4096):
            batch = dataset[idx]
            loss = F.mse_loss(actor(batch[:, :-2]).tanh(), batch[:, -2:].tanh())
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
    return dataset, total.item() / len(dataset)


@torch.no_grad()
def dagger(game, stage1, chaser, stats, cycles, beta, buffer, *, final=False):
    dataset, scrapes, falls, episode_steps = [], [], [], []
    for _ in range(cycles):
        runner_obs, chaser_obs = game.obs()
        labels = game.guide()
        use_guide = torch.rand(game.n, device=game.device) < beta
        actions = torch.where(use_guide[:, None], labels, chaser.actor(chaser_obs))
        episode_steps.append(game.t.clone())
        _, done, info = game.step((stage1.actor(runner_obs[:, :stage1.actor[0].in_features].contiguous()), actions))
        dataset.append(torch.cat((chaser_obs, labels.clamp(-2.5, 2.5)), -1))
        scrapes.append(info["scrape"][CHASER])
        falls.append(info["causes"][CHASER] != 0)
        stats.add(info, done)
        stats.finish(done)
        if done.any():
            game.reset(done)
    return buffer.add(*map(torch.stack, (dataset, scrapes, falls, episode_steps)),
                      final_steps=game.t if final else None)


@torch.no_grad()
def rollout(game, nets, stats, cycles, matchups=None, *, labels=False):
    trajectories = ([], [])
    obs = game.obs()
    for _ in range(cycles):
        distributions = [net.dist(x) for net, x in zip(nets, obs)]
        actions = [dist.sample() for dist in distributions]
        eligibility = [torch.ones_like(game.t, dtype=torch.bool) for _ in nets]
        if matchups is None:
            actions[RUNNER] = distributions[RUNNER].mean
        else:
            for side in (RUNNER, CHASER):
                eligibility[side] = matchups.actions(side, obs[side], actions[side])
        targets = [torch.zeros_like(actions[RUNNER]), game.guide().clamp(-2.5, 2.5) if labels
                   else torch.zeros_like(actions[CHASER])]
        rewards, done, info = game.step(actions)
        stats.add(info, done)
        stats.finish(done)
        if done.any():
            if matchups is not None:
                ids = done.nonzero(as_tuple=True)[0]
                matchups.finish(ids.cpu().numpy(), info["outcome"][ids].tolist())
            game.reset(done)
        successor = game.obs()
        for i, net in enumerate(nets):
            logp = distributions[i].log_prob(actions[i]).sum(-1)
            value = net.critic(obs[i]).squeeze(-1)
            next_value = net.critic(successor[i]).squeeze(-1)
            trajectories[i].append((obs[i], actions[i], logp, value, next_value, done, rewards[i],
                                    eligibility[i], targets[i]))
        obs = successor
    return trajectories


def train(args):
    out = run_path(args.name)
    saved = self_play_snapshots(out) if args.resume else []
    if args.resume and not saved:
        raise SystemExit(f"{out} has no self-play snapshots to resume")
    last = saved[-1] if saved else 0
    seed = args.seed + last
    torch.manual_seed(seed)
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(1)
    runner_init = args.runner_init or newest_stage1()
    stage1 = load_nav(runner_init, args.device).eval().requires_grad_(False)
    if last:
        nets = tuple(load_policy(out / f"{name}-{last:06d}.pt", side, args.device) for side, name in enumerate(SIDES))
    else:
        nets = (widen_runner(stage1), make_net(CHASER).to(args.device))
    opts = tuple(optimizer(net) for net in nets)
    game = MazeChase(args.envs, args.device, args.checkpoint, seed, args.points)
    set_game_pushes(game, args.pushes == "on")
    stats = GameStats(game)
    out.mkdir(parents=True, exist_ok=True)
    iteration = keep_log_until(out, last) if last else 0
    phase_a_rounds, phase_b_rounds = (0, 0) if last else (args.phase_a_rounds, args.phase_b_rounds)

    def reset_all():
        game.reset(torch.ones_like(game.t, dtype=torch.bool))
        stats.clear_games()

    def save_both(suffix, completed):
        for side, net in enumerate(nets):
            save_policy(net, side, out / f"{SIDES[side]}-{suffix}.pt", args.points, completed)

    with (out / "log.jsonl").open("a" if last else "w") as log:
        def write(phase, phase_round, block_side, began, updates, pools=None, **extra):
            nonlocal iteration
            iteration += 1
            row = dict(phase=phase, round=iteration, phase_round=phase_round, block_side=block_side, pushes=args.pushes,
                       K=game.k, max_episode_cycles=int(game.t.max()),
                       seconds=time.perf_counter() - began, runner_init=str(runner_init),
                       **stats.row(), updates=dict(zip(SIDES, updates)), **extra,
                       pfsp={side: pool.metrics() if pool else dict(size=0, snapshots=0, permanent=0,
                                                                     min_win_rate=None, mean_win_rate=None)
                             for side, pool in zip(SIDES, pools or (None, None))})
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            print(f"{phase} {phase_round:4d} {block_side:6s} games={row['games_ended']} "
                  f"seconds={row['seconds']:.3f}", flush=True)

        bc_opt = torch.optim.Adam(nets[CHASER].actor.parameters(), lr=1e-3)
        dataset = game.runner.history.new_empty((0, nets[CHASER].actor[0].in_features + 2))
        label_buffer = DaggerLabels()
        for i in range(phase_a_rounds):
            begin = time.perf_counter()
            stats.clear_round()
            beta = BETAS[min(i, len(BETAS) - 1)]
            rows, dropped = dagger(game, stage1, nets[CHASER], stats, args.dagger_cycles, beta, label_buffer,
                                   final=i + 1 == phase_a_rounds)
            dataset, loss = fit_dagger(nets[CHASER].actor, bc_opt, dataset, rows)
            write("A", i + 1, "chaser", begin, (None, dict(bc_mse=loss)), beta=beta,
                  rows_kept=len(rows), rows_dropped=dropped, rows_pending=label_buffer.pending_rows,
                  dataset_rows=len(dataset))

        for i in range(1, phase_b_rounds + 1):
            begin = time.perf_counter()
            stats.clear_round()
            warm = i <= args.critic_warmup
            beta = float(np.interp(i - args.critic_warmup, (1, 15, 40, 60), (1., .7, .2, 0.)))
            trajectories = rollout(game, nets, stats, args.cycles, labels=bool(beta))
            updates = [update(net, opt, transitions, train_actor=side == CHASER and not warm,
                              beta=beta if side == CHASER else 0., reward_scale=REWARD_SCALE[side])
                       for side, (net, opt, transitions) in enumerate(zip(nets, opts, trajectories))]
            if i % SNAPSHOT_INTERVAL == 0:
                save_both(f"B-{i:06d}", i)
            write("B", i, "chaser", begin, updates)
        if not last and (phase_b_rounds or args.iters):
            save_both("phase-b", phase_b_rounds)

        if args.iters:
            reset_all()
            pools = (Pool(nets[RUNNER], (stage1, "scripted")),
                     Pool(nets[CHASER], ("guide", freeze(load_policy(out / "chaser-phase-b.pt", CHASER,
                                                                     args.device)))))
            for number in saved[-POOL_CAPACITY:]:
                for side, pool in enumerate(pools):
                    pool.add(load_policy(out / f"{SIDES[side]}-{number:06d}.pt", side, args.device))
            matchups = Matchups(game, pools, np.random.default_rng(seed + 200))
            matchups.reset(np.arange(game.n))
        for i in range(last + 1, args.iters + 1):
            begin = time.perf_counter()
            stats.clear_round()
            if i > last + 1 and (i - 1) % args.refresh == 0:
                for pool, net in zip(pools, nets):
                    pool.refresh(net)
            trajectories = rollout(game, nets, stats, args.cycles, matchups)
            updates = [update(net, opt, transitions, train_actor=True, reward_scale=REWARD_SCALE[side])
                       for side, (net, opt, transitions) in enumerate(zip(nets, opts, trajectories))]
            if i % SNAPSHOT_INTERVAL == 0:
                for pool, net in zip(pools, nets):
                    pool.add(net)
                save_both(f"{i:06d}", i)
            write("C", i, "both", begin, updates, pools)
    save_both("final", args.iters)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_game_args(parser)
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--cycles", type=int, default=16)
    parser.add_argument("--dagger-cycles", type=int, default=128)
    parser.add_argument("--phase-a-rounds", type=int, default=len(BETAS))
    parser.add_argument("--phase-b-rounds", type=int, default=115)
    parser.add_argument("--critic-warmup", type=int, default=15,
                        help="first phase B rounds that train only the critics")
    parser.add_argument("--iters", type=int, default=150, help="self-play rounds")
    parser.add_argument("--refresh", type=int, default=10, help="self-play rounds per current-opponent refresh")
    parser.add_argument("--name", default="maze-chase")
    parser.add_argument("--pushes", choices=("on", "off"), default="off", help="random shoves on both riders")
    parser.add_argument("--resume", action="store_true", help="continue self-play from this run's newest snapshot pair")
    args = parser.parse_args()
    if min(args.envs, args.cycles, args.dagger_cycles, args.refresh) < 1:
        parser.error("envs, cycles, dagger-cycles and refresh must be positive")
    if min(args.phase_a_rounds, args.phase_b_rounds, args.critic_warmup, args.iters) < 0:
        parser.error("round counts must be nonnegative")
    if args.iters and args.envs < 2:
        parser.error("simultaneous training requires at least two games")
    train(args)


if __name__ == "__main__":
    main()
