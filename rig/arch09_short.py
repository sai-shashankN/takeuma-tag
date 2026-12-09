"""Replay only the lift and landing, then return using the shifted standing schedule."""

import argparse
import json
import math
from pathlib import Path
import pickle
from time import perf_counter

import mujoco
import numpy as np

from continuous_train import read
from ilqr_lift import Player
from pole_lift import FOLDER
from standing_lqr import HOLD
from weight_transfer import ScheduledShift, smooth


CONTROLLER = FOLDER.parent / "standing-lqr-grip3" / "lqr-controller.json"
SCHEDULE = FOLDER.parent / "weight-transfer" / "schedule-left-grip3-fine.json"


class ShortTape(Player):
    def __init__(self, design, knots, plan, handoff_delay, blend):
        super().__init__(design, knots, plan)
        self.handoff_delay = handoff_delay
        self.blend = blend
        self.period = HOLD * self.model.opt.timestep
        self.shares = [k.get("left_tip_share", .5) for k in knots]
        self.touchdown = None
        self.air_ticks = 0
        self.has_flown = False
        self.switch = None
        self.shift_start = None
        self.switch_share = None
        self.takeover_offset = None
        self.return_start = None
        self.recent_shares = []

    def theta(self, time):
        if self.switch is None:
            return super().theta(time)
        return self.shift_start * (1. - smooth((time - self.return_start) / self.ramp_s))

    def phase(self):
        time = self.data.time
        if time < self.plan_start:
            return "shift approach"
        if self.switch is None:
            return "tape recovery" if self.touchdown is not None else "lift tape"
        if time < self.return_start:
            return "handoff"
        if time < self.return_start + self.ramp_s:
            return "scheduled return"
        return "centered hold"

    def targets(self, policy=None):
        d = self.data
        if d.time < self.plan_start - .5 * self.period:
            return super().targets(policy)
        if self.switch is not None:
            ScheduledShift.targets(self, policy)
            elapsed = d.time - self.switch
            if elapsed < self.blend:
                self.data.ctrl[:] = np.clip(
                    d.ctrl + (1. - smooth(elapsed / self.blend)) * self.takeover_offset,
                    *self.model.actuator_ctrlrange.T)
            return

        _, loads, _ = self.loads()
        total = sum(loads)
        self.air_ticks = self.air_ticks + 1 if loads[1] < 1. else 0
        self.has_flown |= self.air_ticks >= 2
        if self.has_flown and loads[1] >= 1. and self.touchdown is None:
            self.touchdown = float(d.time)
        if self.touchdown is not None and total > 1.:
            self.recent_shares.append(loads[0] / total)
            self.recent_shares = self.recent_shares[-5:]
        if self.touchdown is not None and d.time + 1e-8 >= self.touchdown + self.handoff_delay:
            self.switch = float(d.time)
            self.switch_share = float(np.median(self.recent_shares))
            self.shift_start = -float(np.interp(self.switch_share, self.shares, self.thetas))
            self.return_start = self.switch + self.blend
            previous = d.ctrl.copy()
            ScheduledShift.targets(self, policy)
            self.takeover_offset = previous - d.ctrl
            if self.blend:
                d.ctrl[:] = previous
            return
        if self.touchdown is None and d.time + 1e-8 >= self.end:
            raise RuntimeError("The lift tape ended without confirmed touchdown")

        super().targets(policy)
        if self.plan_start - .5 * self.period <= d.time < self.end:
            # Track the actual filtered velocity and the tape's roll and pitch errors during the lift.
            # The standing schedule inherits this state rather than restarting it at takeover.
            alpha = self.period / (self.period + self.velocity_filter)
            self.filtered += alpha * (d.qvel - self.filtered)
            self.integral += self.period * self.dq[3:5]


def longest_true(values):
    best = run = 0
    for value in values:
        run = run + 1 if value else 0
        best = max(best, run)
    return best


def replay(args):
    began = perf_counter()
    with args.plan.open("rb") as handle:
        plan = pickle.load(handle)
    plan = dict(plan, start=plan["start"] + args.shift * HOLD * .002)
    rig = ShortTape(read(args.controller), read(args.schedule)["knots"], plan, args.handoff_delay, args.blend)
    model, data = rig.model, rig.data
    mujoco.mj_resetData(model, data)
    data.qpos[:] = rig.initial
    mujoco.mj_forward(model, data)
    records, shots = [], []
    floor_z = left_xy = None
    fell = False
    renderer = None
    if args.gif:
        from PIL import Image
        renderer = mujoco.Renderer(model, height=480, width=720)
        next_frame = 6.5
    try:
        for tick in range(round((rig.end + 2.5) / model.opt.timestep)):
            if tick % HOLD == 0:
                if abs(data.time - rig.plan_start) < 1e-9:
                    data.qvel[:2] += (args.kick_x, args.kick)
                rig.targets()
            mujoco.mj_step(model, data)
            if tick % HOLD:
                continue
            if data.time >= rig.plan_start and floor_z is None:
                floor_z = float(data.geom_xpos[rig.tips[1], 2])
                left_xy = data.geom_xpos[rig.tips[0], :2].copy()
            feet, tips, grounded = rig.loads()
            rotation = data.xmat[rig.body].reshape((3, 3))
            lean = math.degrees(math.acos(np.clip(rotation[2, 2], -1., 1.)))
            if floor_z is not None:
                records.append({
                    "time_s": round(float(data.time), 6), "phase": rig.phase(),
                    "shoes_n": feet, "tips_n": tips, "lean_deg": lean,
                    "pitch_deg": math.degrees(math.atan2(rotation[0, 2], rotation[2, 2])),
                    "pitch_rate_rad_s": float(data.qvel[4]),
                    "clearance_m": float(data.geom_xpos[rig.tips[1], 2]) - floor_z,
                    "drift_m": float(np.linalg.norm(data.geom_xpos[rig.tips[0], :2] - left_xy)),
                    "targets_rad": data.ctrl.tolist(),
                })
            if renderer is not None and data.time >= next_frame:
                next_frame = data.time + 1. / 24.
                renderer.update_scene(data, camera="profile")
                shots.append(Image.fromarray(renderer.render()))
            if grounded or lean > 38. or not np.isfinite(data.qpos).all():
                fell = True
                break
        if shots:
            shots[0].save(args.gif, save_all=True, append_images=shots[1:], duration=42, loop=0)
    finally:
        if renderer is not None:
            renderer.close()
    return summarize(rig, args, records, fell, perf_counter() - began)


def summarize(rig, args, records, fell, runtime):
    times = np.asarray([row["time_s"] for row in records])
    shoes = np.asarray([row["shoes_n"] for row in records])
    tips = np.asarray([row["tips_n"] for row in records])
    clearance = np.asarray([row["clearance_m"] for row in records])
    window = times < round(rig.end, 6)
    air = window & (tips[:, 1] < 1.)
    starts = np.flatnonzero(air & ~np.r_[False, air[:-1]])
    first_lift = times[starts[0]] if len(starts) else math.inf
    landed = np.flatnonzero((times > first_lift) & (tips[:, 1] >= 1.))
    touch = times[landed[0]] if len(landed) else math.inf
    clear_time = longest_true(air & (clearance >= .003)) * rig.period
    bad_shoes = window & (shoes.min(axis=1) < 1.)
    longest_dropout = longest_true(bad_shoes)
    critical_dropout = bool((bad_shoes & (times >= first_lift) & (times < touch + .15)).any())
    shares = tips[:, 0] / np.maximum(1., tips.sum(axis=1))
    share_smooth = np.convolve(shares, np.ones(8) / 8, mode="same")
    final = share_smooth[times >= times[-1] - 2.][4:-4]
    share_range = [round(float(final.min()), 3), round(float(final.max()), 3)] if len(final) and not fell else None
    drift = 1000. * max(row["drift_m"] for row in records if row["time_s"] < round(rig.end, 6))
    passed = bool(not fell and rig.switch is not None and clear_time >= .05 and len(starts) == 1
                  and not critical_dropout and longest_dropout < 2 and drift <= 10.
                  and share_range and .45 <= share_range[0] <= share_range[1] <= .55)
    return {
        "pass": passed, "fell": fell, "seconds": float(times[-1]), "wall_seconds": round(runtime, 3),
        "touchdown_s": float(touch) if np.isfinite(touch) else None,
        "handoff_s": round(rig.switch, 6) if rig.switch is not None else None,
        "handoff_left_share": rig.switch_share, "handoff_theta_rad": rig.shift_start,
        "clear_3mm_longest_s": round(clear_time, 3), "airborne_stretches": len(starts),
        "left_tip_drift_mm": round(drift, 3), "shoe_dropout_longest_ticks": longest_dropout,
        "shoe_dropout_critical": critical_dropout, "share_end_range": share_range,
        "lean_peak_deg": round(max(row["lean_deg"] for row in records), 3),
        "kick_x_m_s": args.kick_x, "kick_m_s": args.kick, "shift_ticks": args.shift,
    }, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=FOLDER / "ilqr-lift-replant-01.pkl")
    parser.add_argument("--controller", type=Path, default=CONTROLLER)
    parser.add_argument("--schedule", type=Path, default=SCHEDULE)
    parser.add_argument("--kick-x", type=float, default=0.)
    parser.add_argument("--kick", type=float, default=0.)
    parser.add_argument("--shift", type=int, default=0)
    parser.add_argument("--handoff-delay", type=float, required=True)
    parser.add_argument("--blend", type=float, default=.12)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--gif", type=Path)
    args = parser.parse_args()
    if any(path and path.exists() for path in (args.report, args.trace, args.gif)):
        parser.error("Use fresh output paths")
    if any(not np.isfinite(v) or v < 0 for v in (args.handoff_delay, args.blend)):
        parser.error("Use finite, nonnegative timing")
    summary, records = replay(args)
    with args.report.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    if args.trace:
        with args.trace.open("x", encoding="utf-8") as handle:
            json.dump(records, handle, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
