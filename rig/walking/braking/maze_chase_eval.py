"""Evaluate maze pursuit policies and record paired physics-step replays."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from brake_nav import run_path
from maze_chase import (CHASER, CHASER_FELL, CHASER_MODEL, COMPLETED, MODEL, OUTCOMES, RUNNER,
                        RUNNER_FELL, TIMEOUT, GameStats, MazeChase, add_game_args, load_policy, newest_stage1)
from maze_dodge import DodgeBand, DuoRunner, ModeStats, dodge_metrics, load_runner
from maze_eval import speed_stats, summarize
from maze_nav import TEACHER_SETTINGS, load_nav
from tools.maze_teacher import teacher_raw
from walker_bank import set_game_pushes


class Recorder:
    def __init__(self, game, count, out):
        self.game, self.count, self.out = game, count, out
        self.initial = game.live[:count].cpu().numpy().copy()
        self.hits = np.full(self.initial.shape, np.inf)
        self.poses = [[] for _ in range(count)]

    def add(self, cycle, info, active):
        game = self.game
        samples = info["qpos"].cpu().numpy()
        ticks = info["end_tick"][:self.count].tolist()
        hits = info["collected_at"][:self.count].cpu().numpy()
        outcomes = info["outcome"][:self.count].tolist()
        for i in np.flatnonzero(active[:self.count]):
            tick, outcome = ticks[i], outcomes[i]
            self.poses[i].append(samples[:, :tick + bool(outcome), i].copy())
            collected = hits[i] <= tick
            self.hits[i, collected] = ((cycle - 1) * game.steps + hits[i, collected]) * game.dt
            if outcome:
                runner, chaser = np.concatenate(self.poses[i], axis=1)
                live = self.initial[i]
                np.savez_compressed(self.out / f"episode-{i:04d}.npz",
                                    runner_qpos=runner, chaser_qpos=chaser, t=np.arange(len(runner)) * game.dt,
                                    point_xy=game.grid.point_xy[live], collected_at=self.hits[i, live],
                                    runner_model=str(MODEL), chaser_model=str(CHASER_MODEL),
                                    outcome=OUTCOMES[outcome], solo=game.solo)
                self.poses[i].clear()


def runner_policy(args):
    if args.runner == "scripted":
        return None
    if args.runner == "stage1":
        return load_nav(args.runner_init or newest_stage1(), args.device).eval()
    runner = load_runner(args.runner, args.device)
    return runner if isinstance(runner, DuoRunner) else runner.eval()


@torch.no_grad()
def evaluate(args):
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    runner = runner_policy(args)
    chaser = None if args.solo or args.chaser in ("guide", "pursuit") else load_policy(
        args.chaser, CHASER, args.device).eval()
    walker = getattr(args, "walker", None) or args.checkpoint
    game = MazeChase(args.episodes, args.device, walker, args.seed, args.points,
                     record=args.record, solo=args.solo)
    pushes = getattr(args, "pushes", "on")
    set_game_pushes(game, pushes == "on")
    out = run_path(args.name)
    out.mkdir(parents=True, exist_ok=True)
    recorder = Recorder(game, args.record, out) if args.record else None
    stats = GameStats(game)
    band = DodgeBand(runner.on, runner.off) if isinstance(runner, DuoRunner) else None
    modes = ModeStats(game) if band else None
    runner_returns = None if args.solo else torch.zeros(game.n, dtype=torch.float64, device=game.device)
    active = torch.ones_like(game.t, dtype=torch.bool)
    episodes = [[] for _ in range(game.n)]
    causes = [r.world.fall_causes for r in game.riders]
    pose, measured, commanded, active_log = [], [], [], []
    cycle = 0
    while active.any():
        cycle += 1
        if runner is None:
            runner_raw = teacher_raw(game.runner, **TEACHER_SETTINGS)
            obs = game.obs() if chaser is not None else None
        else:
            obs = game.obs(runner_only=chaser is None)
            runner_obs = obs if chaser is None else obs[RUNNER]
            if band:
                runner_raw = runner(runner_obs, band.advance(game))
            else:
                runner_raw = runner.actor(runner_obs[:, :runner.actor[0].in_features].contiguous())
        if chaser is not None:
            chaser_raw = chaser.actor(obs[CHASER])
        elif args.solo:
            chaser_raw = torch.zeros_like(runner_raw)
        else:
            chaser_raw = game.guide(pursuit=args.chaser == "pursuit")
        if not args.solo:
            pose.append(torch.stack([r.world.pose() for r in game.riders]).cpu().numpy())
            active_log.append(active.cpu().numpy().copy())
        rewards, done, info = game.step((runner_raw, chaser_raw), recording=bool(recorder and active[:args.record].any()))
        if modes:
            modes.add(band, info, active)
        if not args.solo:
            runner_returns += rewards[RUNNER].masked_fill(~active, 0.)
            measured.append(info["measured"].cpu().numpy())
            commanded.append(torch.stack([r.history[:, 0] for r in game.riders]).cpu().numpy())
        if "qpos" in info:
            recorder.add(cycle, info, active.cpu().numpy())
        stats.add(info, done, active)
        stats.finish(done & active)
        runner_motion, chaser_motion = info["measured"]
        values = torch.column_stack((info["outcome"], info["duration"], info["collected"], game.live.sum(-1),
                                     runner_motion, chaser_motion, info["scrape"].T, info["causes"].T))
        for i in active.nonzero(as_tuple=True)[0].tolist():
            outcome, seconds, points, left, v, w, cv, _, scrape, chaser_scrape, r_cause, c_cause = values[i].tolist()
            episodes[i].append(dict(episode=i, outcome=OUTCOMES[int(outcome)], duration_s=seconds,
                                    collected=int(points), complete=outcome == COMPLETED, truncated=outcome == TIMEOUT,
                                    fall_cause=causes[RUNNER][int(r_cause)] if outcome == RUNNER_FELL else None,
                                    chaser_fall_cause=causes[CHASER][int(c_cause)] if outcome == CHASER_FELL else None,
                                    v_meas=v, w_meas=w, heading_change_rad=w * seconds, chaser_speed=cv,
                                    scrape=bool(scrape), chaser_scrape=bool(chaser_scrape),
                                    stuck=abs(v) < .1 and left > 0))
        active &= ~done
        if active.any():
            game.reset(~active)
    result = stats.row()
    counts = result["outcome_counts"]
    result.update(K=game.k, seed=args.seed, episodes=game.n, cycles=sum(map(len, episodes)), solo=args.solo,
                  walker=str(walker), pushes=pushes, runner=args.runner, chaser="parked" if args.solo else args.chaser, limit_speed=.6,
                  points_per_minute=60 * result["points_collected"] / result["time_s"] if result["time_s"] else 0.,
                  falls_by_side=dict(runner=counts["runner_fell"], chaser=counts["chaser_fell"]))
    games = [dict(summarize(rows, game.k), outcome=rows[-1]["outcome"],
                  chaser_fall_cause=rows[-1]["chaser_fall_cause"],
                  mean_chaser_speed=float(np.mean([row["chaser_speed"] for row in rows]))) for rows in episodes]
    if args.solo:
        falls = Counter(row["fall_cause"] for row in games if row["fall_cause"])
        result.update(chase_mean_speed=result["mean_speed"], chase_scrape_share=result["scrape_share"],
                      completion_rate=counts["completed"] / game.n, truncation_rate=counts["timeout"] / game.n,
                      falls=sum(falls.values()), fall_rate=sum(falls.values()) / game.n, fall_causes=dict(falls),
                      scrape_share=sum(row["scrape"] for rows in episodes for row in rows) / result["cycles"],
                      stuck_share=sum(row["stuck"] for rows in episodes for row in rows) / result["cycles"],
                      **speed_stats(episodes))
    else:
        returns = np.asarray(runner_returns.tolist())
        result["runner_return_se"] = float(returns.std(ddof=1) / np.sqrt(game.n)) if game.n > 1 else None
        for summary, total in zip(games, returns.tolist()):
            summary["runner_return"] = total
        grid = game.chaser_grid
        result["dodge"] = dodge_metrics(np.asarray(pose), np.asarray(measured), np.asarray(commanded),
                                        np.asarray(active_log), centres=grid.centres, distance=grid.distance,
                                        edges=grid.edges)
    if modes:
        result["modes"] = modes.row()
    (out / "eval.json").write_text(json.dumps(dict(result, games=games), indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_game_args(parser)
    parser.add_argument("--pushes", choices=("on", "off"), default="off", help="random shoves on both riders")
    parser.add_argument("--walker", type=Path, help="walker checkpoint for both riders (defaults to --checkpoint)")
    parser.add_argument("--runner", default="stage1", help="stage1, scripted, or a policy checkpoint")
    parser.add_argument("--chaser", default="guide", help="guide, pursuit, or a policy checkpoint")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--record", type=int, default=0)
    parser.add_argument("--name", default="maze-chase-eval")
    parser.add_argument("--solo", action="store_true", help="park the chaser and play stage-1 maze rules")
    args = parser.parse_args()
    if args.episodes < 1 or not 0 <= args.record <= args.episodes:
        parser.error("episodes must be positive and record must be between zero and episodes")
    evaluate(args)
