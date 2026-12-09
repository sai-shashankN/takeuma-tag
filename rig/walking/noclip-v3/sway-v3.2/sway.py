"""Generate a dynamic sway cycle, then test periodic LQR around its recorded orbit."""

import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np


HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent / "weight-transfer-v3.2")]

from arch09_mpc import tick_jacobian
from contact_geometry import cap_floor_point
from continuous_train import read
from run_transfer import reflection
from standing_lqr import HOLD, LqrStanding, gain_from_design
from standing_reset import HELD_OUT
from tvlqr_lift import cost as standing_cost


def com_y(rig):
    points = [cap_floor_point(rig.model, rig.data, tip, rig.floor) for tip in rig.tips]
    return float(rig.data.subtree_com[0, 1] - np.mean(points, axis=0)[1])


def footprint(rig):
    d = rig.data
    caps = d.geom_xpos[rig.tips, :2].copy()
    shoes = np.array([(d.geom_xmat[pad].reshape(3, 3).T @
                       (d.geom_xpos[shoe] - d.geom_xpos[pad]))[:2]
                      for shoe, pad in zip(rig.shoes, rig.pads)])
    return caps, shoes


class SeedSway(LqrStanding):
    def __init__(self, design, knots, frequency, drive, mode):
        super().__init__(design)
        self.start = 5.004
        self.period = HOLD * self.model.opt.timestep
        self.cycle = round(1. / (frequency * self.period))
        self.omega = 2. * np.pi / (self.cycle * self.period)
        self.q_cmd, self.u_cmd = self.q0.copy(), self.u0.copy()
        self.v_cmd = np.zeros(self.model.nv)
        self.support_cmd = self.support0.copy()
        self.drive, self.mode = drive, mode
        self.base_gain = self.gain.copy()
        reflection_q, reflection_u, _ = reflection(self)
        last = knots[-1]
        q_end, u_end = (np.asarray(last[k]) for k in ("qpos", "ctrl"))
        dq_left, dq_right = np.zeros(self.model.nv), np.zeros(self.model.nv)
        mujoco.mj_differentiatePos(self.model, dq_left, 1., self.q0, q_end)
        mujoco.mj_differentiatePos(self.model, dq_right, 1., self.q0, reflection_q @ q_end)
        self.dq = (dq_left - dq_right) / 2.
        self.du = (u_end - reflection_u @ u_end) / 2.
        self.u_offset = np.zeros(self.model.nu)
        self.started = False
        self.filtered_goal = np.zeros(self.model.nv)
        self.scratch = mujoco.MjData(self.model)
        self.sway_gain = gain_from_design(self, self.q0, self.u0, design, lateral=2e4, com_sway=2e5)
        if self.mode != "knot":
            self.dq[:] = 0.
            # Close the chain through hip/ankle roll, then use inverse-map pose tracking to bring the arms along.
            self.dq[1] = .016
            self.dq[[6, 14]] = -.020
            self.dq[[10, 18]] = .020
            self.du = self.dq[6:22].copy()

    def setpoint(self, time):
        if time < self.start - 1e-8:
            return super().setpoint(time)
        return self.q_cmd, self.u_cmd, self.support_cmd

    def targets(self, policy=None):
        d, m = self.data, self.model
        if d.time < self.start - 1e-8:
            return super().targets(policy)
        elapsed = max(0., d.time - self.start)
        w = min(1., elapsed / 2.)
        smooth = w * w * (3. - 2. * w)
        phase = self.omega * elapsed
        pos = self.drive * smooth * np.sin(phase)
        vel = self.drive * (smooth * self.omega * np.cos(phase) + 3. * w * (1. - w) * np.sin(phase))
        self.q_cmd[:] = self.q0
        mujoco.mj_integratePos(m, self.q_cmd, self.dq, pos)
        self.v_cmd[:] = vel * self.dq
        self.u_cmd = self.u0 + pos * self.du + (1. - smooth) * self.u_offset
        self.scratch.qpos[:] = self.q_cmd
        mujoco.mj_kinematics(m, self.scratch)
        self.support_cmd = self.scratch.geom_xpos[self.tips, :2].mean(axis=0)
        self.gain = (1. - smooth) * self.base_gain + smooth * self.sway_gain
        alpha = self.period / (self.period + self.velocity_filter)
        self.filtered_goal += alpha * (self.v_cmd - self.filtered_goal)
        # Let the standing law act on velocity relative to the moving reference.
        self.filtered -= self.filtered_goal / (1. - alpha)
        previous = d.ctrl.copy()
        super().targets(policy)
        self.filtered += self.filtered_goal
        if not self.started:
            self.u_offset = previous - d.ctrl
            d.ctrl[:] = previous
            self.started = True


def fall(rig):
    d = rig.data
    lean = float(np.degrees(np.arccos(np.clip(d.xmat[rig.body, 8], -1., 1.))))
    return rig.loads()[2] or lean > 38. or d.qpos[2] < rig.initial[2] - .26 or not np.isfinite(d.qpos).all()


def bootstrap(design, knots, args):
    rig = SeedSway(design, knots, args.frequency, args.drive, args.seed)
    m, d = rig.model, rig.data
    mujoco.mj_resetData(m, d)
    d.qpos[:] = rig.initial
    mujoco.mj_forward(m, d)
    start = round(rig.start / rig.period)
    count = start + 5 * rig.cycle
    records = []
    prep = []
    frames = []
    renderer = None
    if args.seed_gif:
        from PIL import Image
        renderer = mujoco.Renderer(m, width=640, height=450)
        sample_frame = rig.start - 1.
    for k in range(count + 1):
        rig.targets()
        if k >= count - rig.cycle:
            feet, caps, _ = rig.loads()
            records.append((d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.qacc_warmstart.copy(),
                            float(d.time), com_y(rig), feet, caps))
        if k == count:
            break
        for _ in range(HOLD):
            mujoco.mj_step(m, d)
        if k >= start:
            feet, caps, _ = rig.loads()
            prep.append([float(d.time), com_y(rig), *caps, *feet,
                         float(np.degrees(np.arctan2(d.xmat[rig.body, 2], d.xmat[rig.body, 8])))])
        if renderer and d.time >= sample_frame:
            sample_frame += .05
            renderer.update_scene(d, camera="profile")
            frames.append(Image.fromarray(renderer.render()))
        if fall(rig):
            break
    if renderer:
        renderer.close()
        if frames:
            frames[0].save(args.seed_gif, save_all=True, append_images=frames[1:], duration=50, loop=0)
    if args.seed_trace:
        with args.seed_trace.open("x", encoding="utf-8") as stream:
            json.dump({"columns": ["seconds", "com_y_m", "left_cap_N", "right_cap_N", "left_shoe_N",
                                   "right_shoe_N", "pitch_deg"], "samples": prep}, stream)
    if len(records) != rig.cycle + 1:
        data = np.asarray(prep)
        return rig, None, {"seed_fell_s": float(d.time), "seed_peak_to_peak_mm": float(np.ptp(data[:, 1]) * 1000.),
                           "seed_cap_min_N": float(data[:, 2:4].min())}
    data = np.array([r[5] for r in records[:-1]])
    return rig, records, {"seed_peak_to_peak_mm": float(np.ptp(data) * 1000.),
                          "seed_cap_min_N": float(np.min([r[7] for r in records]))}


def periodic_gains(rig, design, records):
    m = rig.model
    n = 2 * m.nv
    scratch = mujoco.MjData(m)
    dynamics = []
    for q, v, u, warm, t, *_ in records[:-1]:
        a, b = tick_jacobian(m, scratch, q, v, u, warm, t)
        Q = standing_cost(rig, q, design, 1e4, 1e5)
        jac = np.zeros((3, m.nv))
        mujoco.mj_kinematics(m, scratch)
        mujoco.mj_comPos(m, scratch)
        for tip in rig.tips:
            mujoco.mj_jacGeom(m, scratch, jac, None, tip)
            Q[:m.nv, :m.nv] += 3e4 * (jac[:2].T @ jac[:2])
        dynamics.append((a, b, Q))
    effort = np.eye(m.nu) * design["effort_weight"]
    gains = [None] * len(dynamics)
    P = np.eye(n)
    for _ in range(12):
        for k in range(len(dynamics) - 1, -1, -1):
            a, b, Q = dynamics[k]
            gain = np.linalg.solve(effort + b.T @ P @ b, b.T @ P @ a)
            P = Q + a.T @ P @ (a - b @ gain)
            P = .5 * (P + P.T)
            gains[k] = gain
    return np.asarray(gains)


def replay(rig, records, gains, kick, seconds, gif=None):
    m, d = rig.model, rig.data
    period, length = rig.period, len(gains)
    q, v, _, warm, *_ = records[0]
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:], d.qacc_warmstart[:] = q, v, warm
    d.ctrl[:] = records[0][2]
    mujoco.mj_forward(m, d)
    caps0, shoes0 = footprint(rig)
    error = np.zeros(m.nv)
    trace, frames = [], []
    renderer = None
    if gif:
        from PIL import Image, ImageDraw, ImageFont
        renderer = mujoco.Renderer(m, width=640, height=450)
        font = ImageFont.load_default(size=15)
        next_frame = 0.
    did_fall = False
    try:
        for k in range(round(seconds / period)):
            index = k % length
            if k == 4 * length + length // 8:
                d.qvel[:2] += kick
            q_ref, v_ref, u_ref, *_ = records[index]
            mujoco.mj_differentiatePos(m, error, 1., q_ref, d.qpos)
            correction = -gains[index] @ np.r_[error, d.qvel - v_ref]
            raw = u_ref + np.clip(correction, -.3, .3)
            d.ctrl[:] = np.clip(raw, *m.actuator_ctrlrange.T)
            for _ in range(HOLD):
                mujoco.mj_step(m, d)
            feet, caps, _ = rig.loads()
            cap_xy, shoe_xy = footprint(rig)
            trace.append((d.time, com_y(rig), *caps, *feet,
                          np.linalg.norm(cap_xy - caps0, axis=1).max(),
                          np.linalg.norm(shoe_xy - shoes0, axis=1).max(),
                          np.max(np.abs(raw - d.ctrl))))
            if renderer and d.time >= next_frame:
                next_frame += .05
                renderer.update_scene(d, camera="profile")
                frame = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 0, frame.width, 28), fill="#18252b")
                draw.text((10, 6), f"L/R cap {caps[0]:.0f}/{caps[1]:.0f} N   L/R shoe {feet[0]:.0f}/{feet[1]:.0f} N",
                          font=font, fill="white")
                frames.append(frame)
            if fall(rig):
                did_fall = True
                break
    finally:
        if renderer:
            renderer.close()
    if frames:
        frames[0].save(gif, save_all=True, append_images=frames[1:], duration=50, loop=0)
    array = np.asarray(trace)
    t, y, left, right, fl, fr, cap_slip, shoe_slip, clip = array.T
    window = (t > max(0., t[-1] - 2. * length * period))
    fit_t, fit_y = t[window], y[window]
    matrix = np.column_stack((np.sin(rig.omega * fit_t), np.cos(rig.omega * fit_t), np.ones(len(fit_t))))
    phase = np.linalg.lstsq(matrix, (left - right)[window], rcond=None)[0]
    lag = float(-np.degrees(np.arctan2(phase[1], phase[0])))
    amplitude = float(np.ptp(fit_y) / 2.)
    minimum = float(np.minimum(left, right).min())
    slip = (float(cap_slip.max()) * 1000., float(shoe_slip.max()) * 1000.)
    passed = (not did_fall and t[-1] >= seconds - .005 and minimum > 50. and max(slip) <= 5.
              and abs(lag) < 20. and .060 <= amplitude <= .100 and clip.max() < 1e-9
              and min(fl.min(), fr.min()) > 1.)
    return {"pass": bool(passed), "fell": bool(did_fall), "end_s": float(t[-1]), "kick_m_s": kick,
            "amplitude_mm": amplitude * 1000., "cap_min_N": minimum, "peak_share": float(
                (np.maximum(left, right) / np.maximum(left + right, 1.)).max()),
            "feet_min_N": [float(fl.min()), float(fr.min())], "phase_lag_deg": lag,
            "cap_drift_mm": slip[0], "shoe_local_drift_mm": slip[1], "max_actuator_clip_rad": float(clip.max())}, array


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--knots", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frequency", type=float, default=.5)
    parser.add_argument("--drive", type=float, required=True)
    parser.add_argument("--seed", choices=("knot", "roll"), default="knot")
    parser.add_argument("--gif", type=Path)
    parser.add_argument("--orbit", type=Path)
    parser.add_argument("--seed-gif", type=Path)
    parser.add_argument("--seed-trace", type=Path)
    args = parser.parse_args()
    if any(path and path.exists() for path in (args.out, args.gif, args.orbit, args.seed_gif, args.seed_trace)):
        parser.error("Use fresh output paths")
    design, knots = read(args.controller), read(args.knots)["knots"]
    rig, records, info = bootstrap(design, knots, args)
    result = {"frequency_hz": rig.omega / (2. * np.pi), "seed": args.seed, "drive": args.drive, **info}
    print(result, flush=True)
    if records is not None:
        gains = periodic_gains(rig, design, records)
        report, trace = replay(rig, records, gains, (0., 0.), 60.)
        result["nominal"] = report
        print(report, flush=True)
        if report["pass"]:
            result["held_out"] = [replay(rig, records, gains, kick, 24.)[0] for kick in HELD_OUT[1:]]
        if args.orbit:
            with args.orbit.open("xb") as stream:
                np.savez_compressed(stream, qpos=np.asarray([r[0] for r in records]),
                                    qvel=np.asarray([r[1] for r in records]), ctrl=np.asarray([r[2] for r in records]),
                                    warm=np.asarray([r[3] for r in records]), gain=gains, trace=trace)
        if args.gif:
            replay(rig, records, gains, (0., 0.), 10., args.gif)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)


if __name__ == "__main__":
    main()
