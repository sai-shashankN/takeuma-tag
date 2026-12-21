"""Evaluate a maze navigator and optionally record full physics-step replays."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from brake_nav import run_path
from maze_grid import MODEL
from maze_nav import CURRICULUM, MazeGame, REWARD_PARTS, add_world_args, load_nav, nonnegative_float
from tools.maze_teacher import teacher_raw


class Recorder:
    def __init__(self, game, count, directory):
        self.count, self.directory, self.dt = count, directory, game.dt
        self.steps = game.steps
        self.point_xy = game.grid.point_xy
        self.initial = game.live[:count].cpu().numpy().copy()
        self.collections = np.full(self.initial.shape, np.inf)
        self.qpos = [[] for _ in range(count)]
        self.motion = [[] for _ in range(count)]

    def append(self, cycle, info, done, active, causes):
        qpos, motion = (info[key].cpu().numpy() for key in ("qpos", "motion"))
        hits = info["collected_at"][:self.count].cpu().numpy()
        end = info["end_tick"][:self.count].cpu().numpy()
        for i in range(self.count):
            if not active[i]:
                continue
            stop = end[i] + int(done[i])
            self.qpos[i].append(qpos[:stop, i].copy())
            self.motion[i].append(motion[:stop, i].copy())
            collected = hits[i] <= end[i]
            self.collections[i, collected] = ((cycle - 1) * self.steps + hits[i, collected]) * self.dt
            if done[i]:
                poses, moves = np.concatenate(self.qpos[i]), np.concatenate(self.motion[i])
                moves = np.nan_to_num(moves, nan=0., posinf=0., neginf=0.)
                outcome = ("complete" if info["complete"][i] else
                           causes[int(info["cause"][i])] if info["cause"][i] else "truncated")
                np.savez_compressed(self.directory / f"episode-{i:04d}.npz",
                                    qpos=poses, motion=moves, t=np.arange(len(poses)) * self.dt,
                                    point_xy=self.point_xy[self.initial[i]],
                                    collected_at=self.collections[i, self.initial[i]],
                                    model=str(MODEL), outcome=outcome)
                self.qpos[i].clear()
                self.motion[i].clear()


def turn_masks(rows):
    """Identify the two cycles leading into a sustained same-direction turn over 60 degrees."""
    angles = np.array([row["heading_change_rad"] for row in rows])
    turning = np.array([abs(row["w_meas"]) >= .1 for row in rows])
    signs = np.where(turning, np.sign(angles), 0.)
    before = np.zeros(len(rows), dtype=bool)
    start = 0
    while start < len(rows):
        end = start + 1
        while end < len(rows) and signs[end] == signs[start]:
            end += 1
        if signs[start] and abs(angles[start:end].sum()) > np.pi / 3:
            before[max(0, start - 2):start] = True
        start = end
    return before, ~turning & ~before


def speed_stats(episodes):
    before, straight, all_speeds = [], [], []
    for rows in episodes:
        speed = np.array([row["v_meas"] for row in rows])
        pre_mask, straight_mask = turn_masks(rows)
        before.extend(speed[pre_mask])
        straight.extend(speed[straight_mask])
        all_speeds.extend(speed)

    def mean(values):
        return float(np.mean(values)) if values else None

    return dict(mean_speed=mean(all_speeds), mean_speed_before_turn=mean(before),
                mean_speed_straight=mean(straight), pre_turn_cycles=len(before), straight_cycles=len(straight))


def summarize(rows, k):
    points = sum(row["collected"] for row in rows)
    seconds = sum(row["duration_s"] for row in rows)
    last = rows[-1]
    return dict(episode=last["episode"], cycles=len(rows), time_s=seconds,
                complete=last["complete"], truncated=last["truncated"], fall_cause=last["fall_cause"],
                points_collected=points, K=k, points_per_minute=60 * points / seconds if seconds else 0.,
                scrape_share=sum(row["scrape"] for row in rows) / len(rows),
                stuck_share=sum(row["stuck"] for row in rows) / len(rows), **speed_stats([rows]))


@torch.no_grad()
def evaluate(args):
    k = args.points
    if k == "auto":
        k = (CURRICULUM[0] if args.teacher is not None
             else int(torch.load(args.nav, weights_only=True, map_location="cpu")["points"]))
    out = run_path(args.name)
    out.mkdir(parents=True, exist_ok=True)
    if args.teacher is not None:
        v_fast, gain = args.teacher
    else:
        net = load_nav(args.nav, args.device).eval()
    game = MazeGame(args.episodes, args.device, args.checkpoint, args.seed, k, record=args.record,
                    limit_speed=args.limit_speed)
    active = np.ones(args.episodes, dtype=bool)
    episodes = [[] for _ in range(args.episodes)]
    recorder = Recorder(game, args.record, out) if args.record else None
    causes = game.world.fall_causes
    with (out / "cycles.jsonl").open("w") as log:
        cycle = 0
        while active.any():
            cycle += 1
            raw = (teacher_raw(game, v_fast=v_fast, gain=gain) if args.teacher is not None
                   else net.actor(game.obs()))
            reward, done, info = game.step(raw, recording=bool(recorder and active[:args.record].any()))
            if "qpos" in info:
                recorder.append(cycle, info, done.cpu().numpy(), active, causes)
            remaining = game.live.sum(-1)
            matrix = torch.column_stack((info["cmd"], info["measured"], info["end_xy"], info["duration"],
                                         info["complete"], info["cause"], info["truncated"], info["scrape"],
                                         info["teleported"], remaining, reward, info["parts"]))
            for i in np.flatnonzero(active):
                (v_cmd, w_cmd, v, w, x, y, duration, complete, cause, trunc, scrape, teleport, left, total,
                 *parts) = matrix[i].tolist()
                row = dict(episode=int(i), cycle=cycle, duration_s=duration, x=x, y=y, v_cmd=v_cmd, w_cmd=w_cmd,
                           v_meas=v, w_meas=w, heading_change_rad=w * duration, left=int(left),
                           complete=bool(complete), fall_cause=causes[int(cause)] or None, truncated=bool(trunc),
                           stuck=abs(v) < .1 and left > 0, scrape=bool(scrape), teleported=bool(teleport),
                           collected=int(parts[0]), reward=total, reward_parts=dict(zip(REWARD_PARTS, parts)))
                episodes[i].append(row)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                if complete or cause or trunc:
                    active[i] = False
            if active.any():
                game.reset(done)
    games = [summarize(rows, k) for rows in episodes]
    falls = Counter(game["fall_cause"] for game in games if game["fall_cause"])
    time_s = sum(game["time_s"] for game in games)
    points = sum(game["points_collected"] for game in games)
    cycles = sum(map(len, episodes))
    result = dict(K=k, seed=args.seed, limit_speed=args.limit_speed, episodes=len(games), cycles=cycles, time_s=time_s,
                  completion_rate=sum(game["complete"] for game in games) / len(games),
                  truncation_rate=sum(game["truncated"] for game in games) / len(games),
                  points_collected=points, points_per_game=points / len(games),
                  points_per_minute=60 * points / time_s if time_s else 0., falls=sum(falls.values()),
                  fall_rate=sum(falls.values()) / len(games), fall_causes=dict(falls),
                  scrape_share=sum(row["scrape"] for rows in episodes for row in rows) / cycles,
                  stuck_share=sum(row["stuck"] for rows in episodes for row in rows) / cycles,
                  **speed_stats(episodes), games=games)
    if args.teacher is not None:
        result["teacher"] = dict(v_fast=v_fast, gain=gain)
    (out / "eval.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: val for key, val in result.items() if key != "games"}, indent=2))


def teacher_arg(value):
    try:
        speed, gain = value.split(",")
        return nonnegative_float(speed), nonnegative_float(gain)
    except (ValueError, argparse.ArgumentTypeError) as exc:
        raise argparse.ArgumentTypeError("expected finite, nonnegative v_fast,gain") from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_world_args(parser)
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--nav", type=Path)
    policy.add_argument("--teacher", type=teacher_arg, metavar="V_FAST,GAIN")
    parser.add_argument("--name", default="maze-eval")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--record", type=int, default=0, help="record this many of the first episodes")
    args = parser.parse_args()
    if args.episodes < 1 or not 0 <= args.record <= args.episodes:
        parser.error("episodes must be positive and record must be between zero and episodes")
    evaluate(args)
