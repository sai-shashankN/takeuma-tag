"""Evaluate a braking runner against frozen chasers or pure pursuit."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from brake_eval import TURN_BINS, average
from runner_nav import (
    DECIMATION, DT, EPISODE_CYCLES, FINAL_CHASER, HELDOUT_CHASER, OUTCOMES,
    REWARD_PARTS, TURN_LIMIT, FrozenChasers, RunnerGame, add_args, load_runner, run_path,
)
from env import MODEL

OPPONENTS = {"final": FINAL_CHASER, "heldout": HELDOUT_CHASER, "pure-pursuit": None}
START_BINS = (2., 4., 6., 8., 10.)


class Recorder:
    """Save the chaser pose and a runner marker in render_chase.py's NPZ format."""
    def __init__(self, game, count, directory):
        self.directory = directory
        self.count = min(count, game.n)
        self.poses = wp.to_torch(game.chaser.env.data.qpos)[:self.count]
        self.runner = game.runner
        self.model = str(MODEL.resolve())
        self.pending = set(range(self.count))
        self.frames = [[] for _ in range(self.count)]
        self.stride = max(1, round(0.04 / (DT * DECIMATION))) * DECIMATION

    def begin(self, cycle):
        self.samples = []
        if cycle == 0:
            self.capture(0)

    def capture(self, step):
        if step % self.stride == 0:
            self.samples.append((step, self.poses.clone(), self.runner.pose()[:self.count, :2]))

    def finish(self, cycle, rows):
        if not self.pending:
            return
        qpos = torch.stack([sample[1] for sample in self.samples]).cpu().numpy()
        runner = torch.stack([sample[2] for sample in self.samples]).cpu().numpy()
        for i in sorted(self.pending):
            row = rows[i]
            for j, (step, _, _) in enumerate(self.samples):
                if step > row["end_step"]:
                    break
                if np.isfinite(qpos[j, i]).all() and np.isfinite(runner[j, i]).all():
                    t = (cycle * self.runner.cycle_steps * DECIMATION + step) * DT
                    self.frames[i].append((t, qpos[j, i], runner[j, i],
                                           (row["chaser_v_cmd"], row["chaser_w_cmd"])))
            if row["outcome"] != "ongoing":
                t, qpos_i, runner_i, cmd = zip(*self.frames[i])
                path = self.directory / f"episode-{i}.npz"
                pending = path.with_suffix(".tmp.npz")
                np.savez_compressed(pending, t=t, qpos=qpos_i, runner_xy=runner_i, cmd=cmd,
                                    outcome=row["outcome"], model=self.model)
                pending.replace(path)
                self.pending.remove(i)


def metrics(episodes, starts):
    games, turns = [], []
    time_total = near_wall = corner = circling = 0.
    reversals = 0
    for i, rows in enumerate(episodes):
        end = rows[-1]
        distance = min(row["min_distance_m"] for row in rows)
        path = sum(row["path_m"] for row in rows)
        turns.extend((row["v_cmd"], row["w_cmd"], row["v_meas"], row["outcome"] == "runner_fell")
                     for row in rows)
        commands = [np.sign(row["w_cmd"]) for row in rows if row["w_cmd"] != 0.]
        reversals += sum(old != new for old, new in zip(commands, commands[1:]))
        time_total += end["time_s"]
        near_wall += sum(row["near_wall_s"] for row in rows)
        corner += sum(row["corner_s"] for row in rows)
        circling += sum(row["circling_s"] for row in rows)
        games.append(dict(episode=i, outcome=end["outcome"], time_s=end["time_s"],
                          min_distance_m=distance, start_separation_m=starts[i],
                          path_length_m=path, near_miss=end["outcome"] == "escaped" and distance < 0.8))
    counts = {outcome: sum(game["outcome"] == outcome for game in games) for outcome in OUTCOMES[1:]}
    rates = {f"{outcome}_rate": count / len(games) for outcome, count in counts.items()}
    catch_times = [game["time_s"] for game in games if game["outcome"] == "caught"]
    escaped = [game for game in games if game["outcome"] == "escaped"]
    separation_bins = []
    for lo, hi in zip(START_BINS, START_BINS[1:]):
        members = [g for g in games if lo <= g["start_separation_m"] < hi
                   or g["start_separation_m"] == hi == START_BINS[-1]]
        separation_bins.append(dict(lo=lo, hi=hi, episodes=len(members), escape_rate=(
            sum(g["outcome"] == "escaped" for g in members) / len(members) if members else None)))
    turns = np.asarray(turns)
    abs_w = np.minimum(np.abs(turns[:, 1]), TURN_LIMIT)
    turn_bins = []
    for lo, hi in zip(TURN_BINS, TURN_BINS[1:]):
        upper = abs_w <= hi if hi == TURN_BINS[-1] else abs_w < hi
        selected = turns[(abs_w >= lo) & upper]
        turn_bins.append(dict(lo=lo, hi=hi, cycles=len(selected), mean_v_cmd=average(selected[:, 0]),
                              mean_v_meas=average(selected[:, 2]), fall_rate=average(selected[:, 3])))
    return dict(episodes=len(games), cycles=len(turns), **counts, **rates,
                mean_time_to_catch_s=average(catch_times),
                median_time_to_catch_s=float(np.median(catch_times)) if catch_times else None,
                mean_time_survived_s=time_total / len(games),
                near_misses=sum(game["near_miss"] for game in games),
                near_wall_time_share=near_wall / time_total if time_total else None,
                corner_time_share=corner / time_total if time_total else None,
                circling_time_share=circling / time_total if time_total else None,
                w_sign_reversals_per_10_s=10. * reversals / time_total if time_total else None,
                mean_escaped_path_length_m=average([game["path_length_m"] for game in escaped]),
                escape_rate_by_start_separation=separation_bins, turn_bins=turn_bins, games=games)


@torch.no_grad()
def evaluate(a):
    torch.manual_seed(a.seed)
    runner = load_runner(a.runner, a.device).eval()
    opponent = OPPONENTS[a.chaser]
    chasers = FrozenChasers([opponent], a.device, float(a.chaser_noise == "sample")) if opponent else None
    game = RunnerGame(a.episodes, a.device, a.checkpoint, a.seed, chasers)
    out = run_path(a.name)
    out.mkdir(parents=True, exist_ok=True)
    recorder = Recorder(game, a.record, out) if a.record else None
    episodes = [[] for _ in range(a.episodes)]
    position = game.start.cpu().tolist()
    starts = game.separation.cpu().tolist()
    active = torch.ones(a.episodes, dtype=torch.bool, device=a.device)
    with (out / "cycles.jsonl").open("w") as log:
        for cycle in range(EPISODE_CYCLES):
            capture = None
            if recorder and recorder.pending:
                recorder.begin(cycle)
                capture = recorder.capture
            raw = runner.actor(game.obs())
            reward, done, info = game.step(raw, capture=capture, diagnostics=True)
            values = {key: value.cpu().tolist() for key, value in info.items()}
            rewards = reward.cpu().tolist()
            rows = {}
            for i in active.nonzero(as_tuple=True)[0].tolist():
                row = {key: column[i] for key, column in values.items() if key not in ("outcome", "parts")}
                row.update(episode=i, cycle=cycle + 1, outcome=OUTCOMES[values["outcome"][i]], reward=rewards[i],
                           reward_parts=dict(zip(REWARD_PARTS, values["parts"][i])))
                episodes[i].append(row)
                rows[i] = row
                log.write(json.dumps(row, allow_nan=False) + "\n")
            if capture is not None:
                recorder.finish(cycle, rows)
            active &= ~done
            if not active.any():
                break
            game.reset(done)
    result = metrics(episodes, starts)
    for g, (chaser, runner_start) in zip(result["games"], position):
        g.update(chaser_start=chaser, runner_start=runner_start)
    result.update(seed=a.seed, chaser=a.chaser, chaser_noise=a.chaser_noise,
                  circling_basis="runner commands", w_sign_reversal_basis="nonzero runner turn commands")
    pending = out / "eval.json.tmp"
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    pending.replace(out / "eval.json")
    print(json.dumps({key: value for key, value in result.items() if key != "games"}, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_args(parser, "runner-eval")
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=1024)
    parser.add_argument("--chaser", choices=OPPONENTS, default="final")
    parser.add_argument("--chaser-noise", choices=("mean", "sample"), default="mean")
    parser.add_argument("--record", type=int, default=0, metavar="K", help="record the first K episodes")
    args = parser.parse_args()
    if args.episodes < 1 or args.record < 0:
        parser.error("episodes must be positive and record must be nonnegative")
    evaluate(args)
