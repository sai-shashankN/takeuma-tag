"""Evaluate fixed-seed chases with configurable catch timing and saved runner inputs."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import warp as wp

from brake_nav import (CYCLE_S, DEFAULT_INIT, EPISODE_CYCLES, GOAL_RADIUS, SPEED_RANGE, STRAIGHT_BEARING,
                       STRAIGHT_TURN, TURN_LIMIT, RealNav, add_world_args, load_nav, run_path)

SHARP_TURN = 0.4
TURN_BINS = (0., 0.1, 0.2, 0.3, 0.4, 0.5, TURN_LIMIT)
TRACE = ("v_cmd", "w_cmd", "v_meas", "w_meas", "distance", "bearing", "bearing_before",
         "reached", "fell", "timeout", "clearance_start", "clearance_end",
         "fall_cause", "v_at_end", "w_at_end")


def average(values):
    return float(np.mean(values)) if len(values) else None


def correlation(x, y):
    if len(x) < 2 or np.ptp(x) == 0. or np.ptp(y) == 0.:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def braking_metrics(episodes):
    cycles = np.concatenate(episodes)
    v_cmd = cycles[:, 0]
    abs_w = np.minimum(np.abs(cycles[:, 1]), TURN_LIMIT)
    straight = v_cmd[(abs_w < STRAIGHT_TURN) & (np.abs(cycles[:, 6]) < STRAIGHT_BEARING)]
    straight_speed = average(straight)
    ended = np.stack([episode[-1] for episode in episodes])
    caught = ended[:, 7].astype(bool)
    catch_time = average([len(episode) * CYCLE_S for episode, is_caught in zip(episodes, caught)
                          if is_caught])
    by_lag = {}
    for lag in range(-2, 4):
        v_pairs, w_pairs = [], []
        for episode in episodes:
            if len(episode) <= abs(lag):
                continue
            v = episode[:, 0]
            w = np.abs(episode[:, 1])
            if lag > 0:
                v, w = v[:-lag], w[lag:]
            elif lag < 0:
                v, w = v[-lag:], w[:lag]
            v_pairs.extend(v)
            w_pairs.extend(w)
        by_lag[lag] = dict(correlation=correlation(v_pairs, w_pairs), pairs=len(v_pairs))
    defined = [lag for lag, metric in by_lag.items() if metric["correlation"] is not None]
    peak = min(defined, key=lambda lag: (by_lag[lag]["correlation"], abs(lag), lag)) if defined else None

    entries = anticipated = exits = 0
    recovery = []
    for episode in episodes:
        v = episode[:, 0]
        sharp = np.abs(episode[:, 1]) > SHARP_TURN
        entry_idx = np.flatnonzero(sharp[1:] & ~sharp[:-1]) + 1
        for t in entry_idx[entry_idx >= 2]:
            entries += 1
            anticipated += int(v[t - 1] < v[t - 2])
        for t in np.flatnonzero(~sharp[1:] & sharp[:-1]) + 1:
            exits += 1
            if straight_speed is None or straight_speed <= 0.:
                continue
            for i in range(t, len(episode)):
                if sharp[i]:
                    break
                if v[i] >= 0.9 * straight_speed:
                    recovery.append((i - t) * CYCLE_S)
                    break
    bins = []
    for i, (lo, hi) in enumerate(zip(TURN_BINS, TURN_BINS[1:])):
        upper = abs_w <= hi if i == len(TURN_BINS) - 2 else abs_w < hi
        x = cycles[(abs_w >= lo) & upper]
        bins.append(dict(lo=lo, hi=hi, cycles=len(x), mean_v_cmd=average(x[:, 0]),
                         mean_v_meas=average(x[:, 2]), fall_rate=average(x[:, 8])))
    return dict(episodes=len(episodes), cycles=len(cycles), catches=int(caught.sum()),
                catch_rate=float(caught.mean()), mean_time_to_catch_s=catch_time,
                falls=int(ended[:, 8].sum()), fall_rate=float(ended[:, 8].mean()),
                timeouts=int(ended[:, 9].sum()), straight_cycles=len(straight),
                mean_straight_speed_cmd=straight_speed, lead_lag=by_lag, peak_lag=peak,
                peak_lag_definition="minimum correlation for speed versus absolute turn",
                anticipation_fraction=anticipated / entries if entries else None,
                anticipated_entries=anticipated, eligible_sharp_turn_entries=entries,
                turn_bins=bins, sharp_turn_exits=exits, recovered_exits=len(recovery),
                censored_exits=exits - len(recovery),
                mean_exit_time_to_90pct_straight_s=average(recovery))


def fall_metrics(episodes, cause_names):
    ends = np.stack([episode[-1] for episode in episodes])
    codes = ends[:, TRACE.index("fall_cause")].astype(int)
    clearance = ends[:, TRACE.index("clearance_end")]
    falls = codes != 0
    near = int((falls & (clearance < 1.)).sum())
    per_code = np.bincount(codes, minlength=len(cause_names))
    all_clearance = np.concatenate(episodes)[:, TRACE.index("clearance_start")]
    edges = (0., 1., 2., 4., 8., np.inf)
    counts, _ = np.histogram(all_clearance, bins=edges)
    return dict(near_wall_falls=near, open_falls=int(falls.sum()) - near,
                fall_causes={name: int(per_code[i]) for i, name in enumerate(cause_names) if i},
                wall_clearance_m=dict(
                    timing="cycle start", mean=float(all_clearance.mean()),
                    quantiles=dict(zip(("p05", "p25", "p50", "p75", "p95"),
                                       np.quantile(all_clearance, (.05, .25, .5, .75, .95)).tolist())),
                    bins=[dict(lo=lo, hi=hi if np.isfinite(hi) else None, cycles=int(count),
                               fraction=float(count / len(all_clearance)))
                          for lo, hi, count in zip(edges, edges[1:], counts)]))


def speed_plot(path, bins):
    image = Image.new("RGB", (690, 420), "white")
    draw = ImageDraw.Draw(image)
    left, right, top, bottom = 71, 654, 66, 350
    values = [row[key] for row in bins for key in ("mean_v_cmd", "mean_v_meas") if row[key] is not None]
    lo = min([SPEED_RANGE[0], *values])
    hi = max([SPEED_RANGE[1], *values])

    def point(turn, speed):
        return left + turn / TURN_LIMIT * (right - left), bottom - (speed - lo) / (hi - lo) * (bottom - top)

    draw.text((left, 16), "Mean speed by absolute turn command", fill="#16243b")
    draw.text((8, 44), "m/s", fill="black")
    for value in np.linspace(lo, hi, 6):
        _, y = point(0., value)
        draw.line((left, y, right, y), fill="#d9e0ea")
        draw.text((left - 8, y), f"{value:.2f}", fill="black", anchor="rm")
    for value in TURN_BINS:
        x, _ = point(value, lo)
        draw.text((x, bottom + 10), f"{value:.1f}", fill="black", anchor="mt")
    draw.text(((left + right) // 2, 394), "Absolute turn command (rad/s)", fill="black", anchor="mt")
    draw.line((left, top, left, bottom, right, bottom), fill="#16243b")
    for index, (key, label, color) in enumerate(
        (("mean_v_cmd", "Commanded", "#1769a6"), ("mean_v_meas", "Measured", "#bf5718"))
    ):
        last = None
        for row in bins:
            if row[key] is None:
                last = None
                continue
            x, y = point((row["lo"] + row["hi"]) / 2, row[key])
            if last is not None:
                draw.line((last, (x, y)), fill=color, width=3)
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
            last = x, y
        draw.text((410 + 112 * index, 20), label, fill=color)
    image.save(path)


class ChaseRecorder:
    """Capture the first episodes at 25 fps using the evaluator's existing physics steps."""

    def __init__(self, world, count, directory):
        self.count = min(count, world.n)
        self.directory = directory
        self.qpos = wp.to_torch(world.env.data.qpos)[:self.count]
        self.model = Path(os.environ["TAKEUMA_MODEL"]).resolve()
        self.step_dt = CYCLE_S / world.cycle_steps
        self.frames = [[] for _ in range(self.count)]
        self.pending = set(range(self.count))
        self.env_step = world.env.step
        world.env.step = self.capture_step

    def capture_step(self, *args, **kwargs):
        result = self.env_step(*args, **kwargs)
        if self.pending:
            self.poses.append(self.qpos.clone())
            self.causes.append(result[3]["fall_cause"][:self.count])
        return result

    def start_cycle(self, world):
        self.poses = [self.qpos.clone()]
        self.causes = []
        self.runner_start = world.goal[:self.count].cpu().numpy().copy()

    def finish_cycle(self, world, cycle, matrix):
        poses = torch.stack(self.poses).cpu().numpy()
        fell = torch.stack(self.causes).cpu().numpy() != 0
        runner_end = world.goal[:self.count].cpu().numpy()
        last_step = len(poses) - 1
        stride = max(1, round(0.04 / self.step_dt))
        for i in sorted(self.pending):
            fall_steps = np.flatnonzero(fell[:, i])
            fell_in_cycle = fall_steps.size > 0
            end = int(fall_steps[0]) + 1 if fell_in_cycle else last_step
            steps = list(range(0 if cycle == 0 else stride, end, stride)) + [end]
            for step in steps:
                if not np.isfinite(poses[step, i]).all():
                    continue
                runner = runner_end if step == last_step and not fell_in_cycle else self.runner_start
                self.frames[i].append((cycle * CYCLE_S + step * self.step_dt,
                                       poses[step, i].copy(), runner[i].copy(), matrix[i, :2].copy()))
            reached, fell_here, timeout = matrix[i, 7:10]
            if reached or fell_here or timeout:
                outcome = "caught" if reached else "fell" if fell_here else "timeout"
                self.save_episode(i, outcome)
                self.pending.remove(i)
        if not self.pending:
            world.env.step = self.env_step

    def save_episode(self, i, outcome):
        t, qpos, runner_xy, cmd = zip(*self.frames[i])
        self.directory.mkdir(parents=True, exist_ok=True)
        pending = self.directory / f"episode-{i}.tmp.npz"
        np.savez_compressed(pending, t=t, qpos=qpos, runner_xy=runner_xy, cmd=cmd,
                            outcome=outcome, model=str(self.model))
        pending.replace(self.directory / f"episode-{i}.npz")


@torch.no_grad()
def evaluate(a):
    torch.manual_seed(a.seed)
    net = load_nav(a.navigator, a.device, runner_obs=a.runner_obs).eval()
    if a.limits == "auto":
        saved = torch.load(a.navigator, weights_only=True, map_location="cpu")
        scale = saved.get("limit_scale", 1.)
    else:
        scale = float(a.limits == "old")
    if a.limit_scale is not None:
        scale = a.limit_scale
    world = RealNav(a.episodes, a.device, a.checkpoint, a.seed, a.runner_speed, tilt_obs=net.tilt_obs,
                    catch_radius=a.catch_radius, catch_check=a.catch_check, runner_obs=net.runner_obs)
    out = a.output_dir if a.output_dir is not None else run_path(a.name)
    out.mkdir(parents=True, exist_ok=True)
    recorder = ChaseRecorder(world, a.record, a.record_dir or out) if a.record else None
    active = torch.ones(a.episodes, dtype=torch.bool, device=a.device)
    episodes = [[] for _ in range(a.episodes)]
    catch_then_fall = 0  # caught within the cycle, but the walker also fell later in that cycle
    with (out / "cycles.jsonl").open("w") as log:
        for cycle in range(EPISODE_CYCLES):
            raw = net.actor(world.obs()[:, :net.actor_dim])
            if recorder and recorder.pending:
                recorder.start_cycle(world)
            _, done, info = world.step(raw, scale)
            matrix = torch.cat([info["cmd"], info["meas"], *[info[key][:, None] for key in TRACE[4:-2]],
                                info["motion"][:, :2]], dim=-1).cpu().numpy()
            if recorder and recorder.pending:
                recorder.finish_cycle(world, cycle, matrix)
            physics_fell = info["physics_fell"].cpu().numpy()
            catch_then_fall += int((active & info["reached"] & info["physics_fell"]).sum().item())
            for i in active.nonzero(as_tuple=True)[0].tolist():
                row = matrix[i]
                episodes[i].append(row)
                values = {key: (bool(val) if 7 <= j <= 9 else float(val))
                          for j, (key, val) in enumerate(zip(TRACE, row))}
                code = values["fall_cause"] = int(values["fall_cause"])
                values["physics_fell"] = bool(physics_fell[i])
                if code:
                    values.update(fall_cause_name=world.fall_causes[code], fall_clearance_m=values["clearance_end"],
                                  v_at_fall=values["v_at_end"], w_at_fall=values["w_at_end"])
                log.write(json.dumps(dict(episode=i, cycle=len(episodes[i]), **values), allow_nan=False) + "\n")
            active &= ~done
            if not active.any():
                break
            # Use the legacy physics reset timing in completed worlds. Resets draw from the
            # shared push RNG, so resetting at earlier catches changes the other chases.
            reset = info["physics_fell"] | (~active & (info["distance"] < GOAL_RADIUS))
            if reset.any():
                world.env.reset(reset)
    episodes = [np.asarray(rows, dtype=np.float64) for rows in episodes]
    result = braking_metrics(episodes)
    result.update(fall_metrics(episodes, world.fall_causes))
    result.update(catch_then_fall=catch_then_fall)
    result.update(seed=a.seed, limit_scale=scale, runner_speed=a.runner_speed, tilt_obs=net.tilt_obs,
                  catch_radius=a.catch_radius, catch_check=a.catch_check, runner_obs=net.runner_obs,
                  straight_abs_turn_lt=STRAIGHT_TURN,
                  straight_abs_bearing_lt=STRAIGHT_BEARING, sharp_abs_turn_gt=SHARP_TURN,
                  anticipation_definition="commanded speed decreased one cycle before sharp turn entry")
    speed_plot(out / "speed_vs_turn.png", result["turn_bins"])
    pending = out / "eval.json.tmp"
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    pending.replace(out / "eval.json")
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_world_args(parser, runner_obs=None)
    parser.add_argument("--navigator", type=Path, default=DEFAULT_INIT)
    parser.add_argument("--name", default="brake-eval")
    parser.add_argument("--output-dir", type=Path, help="override the directory selected by --name")
    parser.add_argument("--episodes", type=int, default=1024)
    parser.add_argument("--record", type=int, default=0, metavar="K", help="record the first K episodes")
    parser.add_argument("--record-dir", type=Path, help="recording directory, defaults to the eval directory")
    parser.add_argument("--limits", choices=("auto", "old", "free"), default="auto")
    parser.add_argument("--limit-scale", type=float)
    args = parser.parse_args()
    if args.record < 0:
        parser.error("record must be nonnegative")
    if args.episodes < 1 or (args.limit_scale is not None and not 0. <= args.limit_scale <= 1.):
        parser.error("episodes must be positive and limit-scale must be in [0, 1]")
    evaluate(args)
