"""Search for a scripted handoff pose that the balance policy can catch."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time

import mujoco
import numpy as np

from balance_lab import FORMAT, Episode, TimedResidual, linear_action, play, read_linear, starts
from probe import SIDES, smoothstep
from recovery import write_checkpoint


NAMES = (
    "shift_size", "shift_begin", "shift_rise", "shift_release", "shift_return",
    "lift_begin", "lift_length", "lower_begin", "lower_length",
    "right_hip_advance", "right_arm_advance", "right_knee_lift", "right_elbow_lift",
    "support_hip_pitch",
)
DEFAULT = np.array([.16, .45, .55, .94, .38, 1.0, .22, 1.23, .28, .28, .16, .75, .81, 0])
RANGE = np.array([.09, .14, .13, .16, .15, .105, .07, .10, .11, .11, .16, .21, .18, .12])
ENGINE = None
SEARCH = None


def prefix_command(probe, profile, indices, limits):
    (
        shift_size, shift_begin, shift_rise, shift_release, shift_return,
        lift_begin, lift_length, lower_begin, lower_length,
        hip_advance, arm_advance, knee_lift, elbow_lift, hip_support,
    ) = profile
    data = probe.data
    t = data.time
    frame = data.xmat[probe.rider]
    pitch = np.arctan2(frame[2], frame[8])
    roll = np.arctan2(-frame[5], frame[8])
    shift = smoothstep((t - shift_begin) / shift_rise) * (1 - smoothstep((t - shift_release) / shift_return))
    lift = smoothstep((t - lift_begin) / lift_length) * (1 - smoothstep((t - lower_begin) / lower_length))
    forward = smoothstep((t - 1.04) / .40)
    lean = -shift_size * shift - .55 * roll
    support_pitch = hip_support * smoothstep((t - .55) / .55)
    elbow = elbow_lift * lift
    shoulder = -.40 * lift + arm_advance * forward
    ctrl = data.ctrl
    ctrl[indices["hip_roll"]] = lean
    ctrl[indices["ankle_roll"]] = -lean - roll
    ctrl[indices["shoulder_roll"]] = lean
    ctrl[indices["wrist_roll"]] = -lean - roll
    ctrl[indices["hip_pitch"]] = [support_pitch, .36 * lift + hip_advance * forward]
    ctrl[indices["knee"][1]] = -knee_lift * lift
    ctrl[indices["ankle_pitch"]] = [
        -support_pitch, pitch + (knee_lift - .36) * lift - hip_advance * forward,
    ]
    ctrl[indices["shoulder_pitch"][1]] = shoulder
    ctrl[indices["elbow"][1]] = elbow
    ctrl[indices["wrist_pitch"][1]] = pitch - shoulder - elbow
    np.clip(ctrl, *limits, out=ctrl)


class LandingEpisode(Episode):
    def __init__(self, baseline, seconds, drift_cost, base_gain=1.0):
        super().__init__(baseline, seconds, drift_cost, base_gain)
        probe = self.robot.probe
        self.right_start_height = float(self.robot.data.geom_xpos[self.tip_ids[1], 2])
        self.raw_step = probe.step
        self.indices = self.robot.ids
        self.limits = (self.robot.low, self.robot.high)
        self.profile = None
        self.prefix_cache = {}

    def configure(self, values):
        profile = np.asarray(values, dtype=float)
        if profile.shape != DEFAULT.shape or not np.isfinite(profile).all():
            raise ValueError("Invalid landing profile")
        if self.profile is not None and np.array_equal(profile, self.profile):
            return
        self.profile = profile.copy()
        self.robot.initial.clear()
        self.prefix_cache.clear()
        probe = self.robot.probe
        probe.command = lambda: prefix_command(probe, self.profile, self.indices, self.limits)
        probe.step = self.track_prefix

    def track_prefix(self):
        self.raw_step()
        data = self.robot.data
        self.prefix_lift = max(self.prefix_lift, float(data.geom_xpos[self.tip_ids[1], 2]) - self.right_start_height)
        drift = np.linalg.norm(data.geom_xpos[self.tip_ids[0], :2] - self.robot.origin[0])
        self.prefix_drift = max(self.prefix_drift, float(drift))
        physics_step = self.robot.model.opt.timestep
        tick = round(data.time / physics_step)
        stride = round(.01 / physics_step)
        if tick % stride:
            return
        tips, pegs, grounded = self.robot.probe.contacts()
        self.prefix_fell |= grounded or data.xpos[self.rider, 2] < .50 or data.xmat[self.rider, 8] < .65
        if tips["left"] > 30 and pegs["left"] > 10 and tips["right"] < 1:
            self.prefix_single += stride * physics_step
        else:
            self.prefix_single = 0.0
        self.prefix_longest = max(self.prefix_longest, self.prefix_single)

    def reset(self, trial):
        if self.profile is None:
            self.configure(DEFAULT)
        time = self.robot.takeover_seconds + trial.case.timing_offset
        step = round(time / self.robot.model.opt.timestep)
        if step not in self.prefix_cache:
            self.prefix_lift = self.prefix_single = self.prefix_longest = 0.0
            self.prefix_drift = 0.0
            self.prefix_fell = False
            observation = super().reset(trial)
            self.prefix_cache[step] = (self.prefix_lift, self.prefix_longest, self.prefix_fell, self.prefix_drift)
        else:
            observation = super().reset(trial)
        self.prefix_lift, self.prefix_longest, self.prefix_fell, self.prefix_drift = self.prefix_cache[step]
        self.support_drift = max(self.support_drift, self.prefix_drift)
        data = self.robot.data
        mujoco.mj_subtreeVel(self.robot.model, data)
        com = data.subtree_com[self.rider]
        capture = com[:2] + data.subtree_linvel[self.rider, :2] * np.sqrt(com[2] / 9.81)
        line = self.tip_xy[1] - self.tip_xy[0]
        fraction = np.clip((capture - self.tip_xy[0]) @ line / max(line @ line, 1e-6), 0, 1)
        self.capture_error = float(np.linalg.norm(capture - (self.tip_xy[0] + fraction * line)))
        return observation

    def metrics(self):
        row = super().metrics()
        valid_prefix = self.prefix_lift >= .015 and self.prefix_longest >= .10 and not self.prefix_fell
        row.update({
            "prefix_tip_lift_m": round(self.prefix_lift, 4),
            "prefix_left_only_s": round(self.prefix_longest, 3),
            "prefix_left_tip_drift_m": round(self.prefix_drift, 4),
            "capture_distance_m": round(self.capture_error, 4),
            "valid_prefix": bool(valid_prefix),
        })
        row["passed_strict"] &= bool(valid_prefix)
        row["passed_relaxed"] &= bool(valid_prefix)
        return row


def get_profile(path):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if record.get("format") != FORMAT or record.get("method") not in ("CEM-profile", "CEM-tail"):
        raise ValueError("Incorrect landing profile checkpoint format")
    return (np.array([record["profile"][name] for name in NAMES]), np.array(record["teacher"]),
            record.get("base_gain", 1.0))


@dataclass(frozen=True)
class Search:
    fit: str
    profile: np.ndarray
    residual: np.ndarray
    tail_after: float
    initial_tail: np.ndarray | None = None

    def center(self):
        if self.fit == "profile":
            return np.arctanh(np.clip((self.profile - DEFAULT) / RANGE, -.999, .999))
        if self.fit == "tail":
            return self.initial_tail.copy() if self.initial_tail is not None else np.zeros_like(self.residual)
        return self.residual.copy()

    def decode(self, parameters):
        if self.fit == "profile":
            return DEFAULT + RANGE * np.tanh(parameters), self.residual
        if self.fit == "tail":
            return self.profile, self.residual
        return self.profile, parameters


def rate(env, search, parameter, trial_set):
    profile, residual = search.decode(parameter)
    env.configure(profile)
    if search.fit == "tail":
        policy = TimedResidual(residual, parameter, search.tail_after)
    else:
        policy = lambda obs: linear_action(residual, obs)
    rows = [play(env, policy, case) for case in trial_set]
    scores = np.array([
        row["score"] - min(1.4, 7.0 * row["capture_distance_m"])
        - 2.0 * (not row["valid_prefix"]) + .7 * row["passed_strict"]
        - min(2.0, 20.0 * max(0.0, row["prefix_left_tip_drift_m"] - .015))
        for row in rows
    ])
    return float(.7 * scores.mean() + .3 * scores.min())


def init_worker(baseline, search, seconds, drift, gain):
    global ENGINE, SEARCH
    ENGINE = LandingEpisode(baseline, seconds, drift, gain)
    SEARCH = search


def worker(job):
    return rate(ENGINE, SEARCH, *job)


def train(args):
    profile, residual, gain = DEFAULT, None, 1.0
    initial_tail = None
    if args.initial:
        profile, residual, gain = get_profile(args.initial)
        if args.fit == "tail":
            checkpoint = json.loads(args.initial.read_text(encoding="utf-8"))
            if checkpoint.get("tail_weights"):
                initial_tail = np.array(checkpoint["tail_weights"])
    if args.teacher:
        residual = read_linear(args.teacher)
    if args.base_gain is None:
        args.base_gain = gain
    env = LandingEpisode(args.baseline, args.seconds, args.drift_cost, args.base_gain)
    rng = np.random.default_rng(args.seed)
    search = Search(args.fit, profile, residual, args.tail_after, initial_tail)
    center = search.center()
    best = center.copy()
    spread = np.full_like(center, args.spread)
    selected = tuple(starts(args.seed + 77_306, 6, args.strength, args.friction, args.shove))
    best_score = rate(env, search, best, selected)
    print(f"Initial landing score {best_score:.3f}", flush=True)
    now = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(args.baseline, search, args.seconds,
                                       args.drift_cost, args.base_gain)) as workers:
        for iteration in range(1, args.generations + 1):
            trials = tuple(starts(args.seed + 383 * iteration, args.variations,
                                  args.strength, args.friction, args.shove))
            pool = np.vstack([best, center, np.clip(
                rng.normal(center, spread, (args.population - 2, len(center))), -3, 3,
            )])
            scores = np.array(list(workers.map(worker, ((candidate, trials) for candidate in pool))))
            ranks = np.argsort(scores)[::-1]
            elite = pool[ranks[:max(4, args.population // 6)]]
            center = .20 * center + .80 * elite.mean(axis=0)
            spread = np.maximum(.045, .70 * spread + .30 * elite.std(axis=0))
            for candidate in (pool[ranks[0]], center):
                score = rate(env, search, candidate, selected)
                if score <= best_score:
                    continue
                best = candidate.copy()
                best_score = score
                values, learned_residual = search.decode(best)
                tail = {
                    "tail_weights": best.tolist(), "tail_after_s": args.tail_after,
                } if args.fit == "tail" else {}
                write_checkpoint(args.output, {
                    "format": FORMAT, "method": "CEM-tail" if tail else "CEM-profile",
                    "baseline": args.baseline.name,
                    "generation": iteration, "seed": args.seed, "base_gain": args.base_gain,
                    "seconds": args.seconds, "strength": args.strength, "drift_cost": args.drift_cost,
                    "friction": args.friction, "shove_limit_n": args.shove, "fit": args.fit,
                    "profile": dict(zip(NAMES, values.tolist())), "teacher": learned_residual.tolist(),
                    "validation_score": round(best_score, 6),
                    **tail,
                })
            if iteration == 1 or iteration % 5 == 0 or iteration == args.generations:
                print(f"Landing {args.fit} {iteration}/{args.generations} | validation {best_score:.3f} | "
                      f"{time.perf_counter() - now:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path(__file__).with_name("step-policy.json"))
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--fit", choices=("profile", "residual", "tail"), default="profile")
    parser.add_argument("--tail-after", type=float, default=3.50,
                        help="time when the learned holding correction takes over")
    parser.add_argument("--seed", type=int, default=804_107)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--generations", type=int, default=80)
    parser.add_argument("--variations", type=int, default=3)
    parser.add_argument("--population", type=int, default=30)
    parser.add_argument("--strength", type=float, default=.035)
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--spread", type=float, default=.30)
    parser.add_argument("--drift-cost", type=float, default=1.35)
    parser.add_argument("--friction", type=float, default=0.0)
    parser.add_argument("--shove", type=float, default=0.0, help="maximum random 0.10 s force in newtons")
    parser.add_argument("--base-gain", type=float)
    args = parser.parse_args()
    if not args.initial and not args.teacher:
        parser.error("provide --initial or --teacher")
    if args.fit == "tail" and (
        not args.initial or not np.isfinite(args.tail_after) or not 2 <= args.tail_after < args.seconds - .25
    ):
        parser.error("a holding controller needs a landing profile and time to learn after touchdown")
    if not all(np.isfinite(x) for x in (args.seconds, args.spread, args.strength, args.drift_cost,
                                       args.friction, args.shove)) or (
        args.base_gain is not None and not np.isfinite(args.base_gain)
    ):
        parser.error("settings must be finite")
    if (min(args.workers, args.generations) < 1 or args.seconds < 2 or args.population < 6
            or min(args.variations, args.strength, args.drift_cost, args.shove) < 0 or args.spread <= 0
            or not 0 <= args.friction < 1 or (args.base_gain is not None and args.base_gain < 0)):
        parser.error("invalid horizon, scale, or sample count")
    train(args)


if __name__ == "__main__":
    main()
