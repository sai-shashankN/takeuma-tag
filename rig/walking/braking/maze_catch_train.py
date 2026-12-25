"""Train the maze chaser with PPO against a frozen runner pool."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from brake_nav import DEFAULT_CHECKPOINT, RUNS, run_path
from maze_chase import CHASER, OUTCOMES, RUNNER, GameStats, MazeChase, load_policy, newest_stage1, save_policy
from maze_chase_train import SNAPSHOT_INTERVAL, Matchups, Pool, keep_log_until, optimizer, update
from maze_dodge import DodgeBand, DuoRunner, load_runner
from maze_dodge_train import snapshots
from maze_nav import load_nav
from walker_bank import set_game_pushes


def runner_pool(args):
    newest = args.runner.resolve()
    history = [path.resolve() for number, path in snapshots(args.runners, "runner")
               if number % args.history_interval == 0]
    extra = [path.resolve() for path in args.extra_runners]
    paths = dict.fromkeys([*history, *extra])
    paths.pop(newest, None)
    stage1 = newest_stage1()
    pool = Pool(load_runner(newest, args.device),
                ("scripted", load_nav(stage1, args.device).eval().requires_grad_(False)),
                newest_share=args.newest_share, permanent_share=args.permanent_share, capacity=len(paths))
    for path in paths:
        pool.add(load_runner(path, args.device))

    def name(path):
        path = path.resolve()
        root = RUNS.resolve()
        return str(path.relative_to(root) if path.is_relative_to(root) else path)

    names = dict(zip((pool.current, *pool.snapshots, *pool.permanent),
                     (name(newest), *(name(path) for path in paths), "scripted", f"stage1:{name(stage1)}")))
    return pool, names


class ChaserTraining:
    def __init__(self, game, net, matchups):
        self.game, self.net, self.matchups = game, net, matchups
        pool = matchups.pools[RUNNER]
        distances = {(p.policy.on, p.policy.off) for p in (pool.current, *pool.snapshots, *pool.permanent)
                     if isinstance(p.policy, DuoRunner)}
        if len(distances) > 1:
            raise SystemExit(f"Two-part runners must share on/off distances. Found {sorted(distances)}")
        self.band = DodgeBand(*distances.pop()) if distances else None
        self.restarted = None
        self.stats = GameStats(game)
        self.start_outcomes = torch.zeros((2, len(OUTCOMES)), dtype=torch.long, device=game.device)

    @torch.no_grad()
    def collect(self, cycles):
        game, net = self.game, self.net
        self.stats.clear_round()
        self.start_outcomes.zero_()
        trajectories = []
        runner_obs, obs = game.obs()
        eligible = torch.ones_like(game.t, dtype=torch.bool)
        for _ in range(cycles):
            dist = net.dist(obs)
            raw = dist.sample()
            runner_raw = torch.full_like(raw, torch.nan)
            mode = self.band.advance(game, reset=self.restarted) if self.band else None
            self.matchups.actions(RUNNER, runner_obs, runner_raw, runner_mode=mode)
            if not runner_raw.isfinite().all():
                raise RuntimeError("a runner got no finite command")
            rewards, done, info = game.step((runner_raw, raw))
            self.restarted = done
            self.stats.add(info, done)
            self.stats.finish(done)
            outcome = info["outcome"]
            slots = game.started_close.long() * len(OUTCOMES) + outcome
            self.start_outcomes.view(-1).scatter_add_(0, slots, done.long())
            if done.any():
                ids = done.nonzero(as_tuple=True)[0]
                self.matchups.finish(ids.cpu().numpy(), outcome[ids].tolist())
                game.reset(done)
            runner_obs, successor = game.obs()
            trajectories.append((obs, raw, dist.log_prob(raw).sum(-1), net.critic(obs).squeeze(-1),
                                 net.critic(successor).squeeze(-1), done, rewards[CHASER],
                                 eligible, torch.zeros_like(raw)))
            obs = successor
        return trajectories

    def start_stats(self):
        result = {}
        for start, counts in zip(("normal", "close"), self.start_outcomes[:, 1:].tolist()):
            ended = sum(counts)
            result[f"{start}_start_games_ended"] = ended
            result[f"{start}_start_outcome_shares"] = {
                key: count / ended if ended else None for key, count in zip(OUTCOMES[1:], counts)
            }
        return result


def train(args):
    out = run_path(args.name)
    start = out / "chaser-start.pt"
    saved = snapshots(out, "chaser") if args.resume else []
    last, source = saved[-1] if saved else (0, start if args.resume else args.init)
    if args.resume and not source.is_file():
        raise SystemExit(f"{out} has no chaser snapshots or chaser-start.pt to resume")
    if not args.resume and out.exists():
        raise SystemExit(f"{out} already exists. Use --resume or a new --name")

    seed = args.seed + last
    torch.manual_seed(seed)
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(1)
    net = load_policy(source, CHASER, args.device)
    if not args.resume:
        with torch.no_grad():
            net.log_std.fill_(math.log(args.initial_std))
    opt = optimizer(net)
    pool, names = runner_pool(args)
    game = MazeChase(args.envs, args.device, args.checkpoint, seed, args.points, close_starts=args.close_starts,
                     runner_time_cost=args.runner_time_cost, chaser_time_cost=args.chaser_time_cost,
                     chaser_timeout=args.chaser_timeout)
    set_game_pushes(game, args.pushes == "on")
    matchups = Matchups(game, (pool, None), np.random.default_rng(seed + 200), seat=RUNNER,
                        sampled_share=args.sampled_share)
    chaser = ChaserTraining(game, net, matchups)
    matchups.reset(np.arange(game.n))

    def save(path, iteration):
        temp = path.with_suffix(".tmp")
        save_policy(net, CHASER, temp, game.k, iteration)
        temp.replace(path)

    out.mkdir(parents=True, exist_ok=args.resume)
    log_path = out / "log.jsonl"
    if args.resume and log_path.is_file():
        keep_log_until(out, last, phase="B")
    with log_path.open("a" if args.resume else "w") as log:
        if not args.resume:
            save(start, 0)

        for i in range(last + 1, args.iters + 1):
            began = time.perf_counter()
            floor = float(np.interp(i, (args.floor_until, args.floor_end),
                                    (math.log(args.floor_std), args.final_floor)))
            trajectories = chaser.collect(args.cycles)
            updates = update(net, opt, trajectories, train_actor=i > args.critic_warmup,
                             reward_scale=args.reward_scale, log_std_floor=floor)
            row = dict(phase="B", round=i, phase_round=i, block_side="chaser", K=game.k,
                       init=str(args.init), runner=str(args.runner), pushes=args.pushes, walker=str(args.checkpoint),
                       runner_time_cost=args.runner_time_cost, chaser_time_cost=args.chaser_time_cost,
                       chaser_timeout=args.chaser_timeout,
                       max_episode_cycles=int(game.t.max()), seconds=time.perf_counter() - began,
                       log_std=net.log_std.tolist(), log_std_floor=floor, pfsp={"runner": pool.metrics()},
                       pool_win_rates={name: [p.win_rate, len(p.results)] for p, name in names.items()},
                       updates={"runner": None, "chaser": updates}, **chaser.stats.row(), **chaser.start_stats())
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            print(f"B {i:4d} chaser games={row['games_ended']} seconds={row['seconds']:.3f}", flush=True)
            if i % args.snapshot_interval == 0:
                save(out / f"chaser-{i:06d}.pt", i)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, default=RUNS / "maze-chase1" / "chaser-001025.pt")
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--runners", type=Path, default=RUNS / "maze-chase1")
    parser.add_argument("--extra-runners", type=Path, nargs="*", default=())
    parser.add_argument("--history-interval", type=int, default=100)
    parser.add_argument("--newest-share", type=float, default=.5)
    parser.add_argument("--permanent-share", type=float, default=.1)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--name", default="maze-catch")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--cycles", type=int, default=16)
    parser.add_argument("--points", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iters", type=int, default=400, help="target number of PPO rounds")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pushes", choices=("on", "off"), default="off", help="random shoves on both riders")
    parser.add_argument("--close-starts", type=float, default=.5)
    parser.add_argument("--sampled-share", type=float, default=.3)
    parser.add_argument("--initial-std", type=float, default=.2)
    parser.add_argument("--critic-warmup", type=int, default=15)
    parser.add_argument("--floor-std", type=float, default=.15)
    parser.add_argument("--floor-until", type=int, default=100)
    parser.add_argument("--floor-end", type=int, default=200)
    parser.add_argument("--final-floor", type=float, default=-2.)
    parser.add_argument("--reward-scale", type=float, default=1.)
    parser.add_argument("--runner-time-cost", type=float, default=.03)
    parser.add_argument("--chaser-time-cost", type=float, default=0.)
    parser.add_argument("--chaser-timeout", type=float, default=.5, help="chaser timeout payoff as a fraction of the loss")
    parser.add_argument("--snapshot-interval", type=int, default=SNAPSHOT_INTERVAL)
    args = parser.parse_args()
    if min(args.envs, args.cycles, args.history_interval, args.snapshot_interval) < 1:
        parser.error("envs, cycles and sampling intervals must be positive")
    if min(args.iters, args.critic_warmup) < 0:
        parser.error("round counts must be nonnegative")
    shares = (args.close_starts, args.newest_share, args.permanent_share, args.sampled_share)
    if not all(0. <= p <= 1. for p in shares) or args.newest_share + args.permanent_share > 1.:
        parser.error("shares must be in [0, 1] and newest and permanent shares must sum to at most 1")
    if args.floor_until >= args.floor_end or not (
        0. < args.initial_std <= math.exp(-.5) and 0. < args.floor_std <= math.exp(-.5)
        and math.isfinite(args.final_floor) and args.final_floor <= -.5
    ):
        parser.error("invalid log_std settings")
    if not math.isfinite(args.reward_scale):
        parser.error("--reward-scale must be finite")
    for option, cost in (("--runner-time-cost", args.runner_time_cost), ("--chaser-time-cost", args.chaser_time_cost)):
        if not math.isfinite(cost) or cost < 0.:
            parser.error(f"{option} must be finite and nonnegative")
    if not math.isfinite(args.chaser_timeout):
        parser.error("--chaser-timeout must be finite")
    train(args)


if __name__ == "__main__":
    main()
