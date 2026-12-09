"""Gain-scheduled out-and-back transfer on true static knots."""

import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from continuous_train import read
from standing_lqr import HOLD, LqrStanding, gain_from_design
from standing_reset import HELD_OUT, MIRROR
from weight_transfer import smooth


SETTLE, HOLD_S, TAIL = 5., 2., 2.5


def reflection(rig):
    m = rig.model
    q = np.eye(m.nq)
    v = np.eye(m.nv)
    actuator = np.eye(m.nu)
    qsign = [1., -1., 1., 1., -1., 1., -1.]
    vsign = [1., -1., 1., -1., 1., -1.]
    q[:7] = np.diag(qsign) @ q[:7]
    v[:6] = np.diag(vsign) @ v[:6]
    for left, right, sign in zip(rig.joints[:8], rig.joints[8:], MIRROR):
        q[[left, right]] = sign * q[[right, left]]
    ids = m.jnt_dofadr[m.actuator_trnid[:, 0]]
    for left, right, sign in zip(ids[:8], ids[8:], MIRROR):
        v[[left, right]] = sign * v[[right, left]]
    actuator[:] = np.r_[MIRROR[:, None] * actuator[8:], MIRROR[:, None] * actuator[:8]]
    lq, rq = rig.poles
    lv, rv = (m.joint(f"{side}_pole_base").dofadr[0] for side in ("left", "right"))
    for matrix, left, right, signs in ((q, lq, rq, qsign), (v, lv, rv, vsign)):
        n = len(signs)
        a, b = matrix[left:left+n].copy(), matrix[right:right+n].copy()
        matrix[left:left+n], matrix[right:right+n] = np.asarray(signs)[:, None] * b, np.asarray(signs)[:, None] * a
    n = rig.gain.shape[1]
    state = np.eye(n)
    state[:m.nv, :m.nv] = v
    state[m.nv:2*m.nv, m.nv:2*m.nv] = v
    if n > 2*m.nv:
        state[-2, -2] = -1.
    return q, actuator, state


class Transfer(LqrStanding):
    def __init__(self, design, knots, side, target, ramp):
        super().__init__(design)
        self.shares = np.asarray([row["share"] for row in knots])
        self.target, self.ramp, self.side = target, ramp, side
        self.hold_start = SETTLE + ramp
        self.return_start = self.hold_start + HOLD_S
        self.return_end = self.return_start + ramp
        self.qs, self.us, self.gains = [np.asarray([row[key] for row in knots])
                                      for key in ("qpos", "ctrl", "gain")]
        if side == "right":
            q, u, state = reflection(self)
            self.qs = self.qs @ q.T
            self.us = self.us @ u.T
            self.gains = u @ self.gains @ state
        scratch = mujoco.MjData(self.model)
        self.centres = []
        for qpos in self.qs:
            scratch.qpos[:] = qpos
            mujoco.mj_kinematics(self.model, scratch)
            self.centres.append(scratch.geom_xpos[self.tips, :2].mean(axis=0))
        self.centres = np.asarray(self.centres)
        self.base_gain = self.gain.copy()
        self.blend_error = np.zeros(self.model.nv)
        self.step_error = np.zeros(self.model.nv)
        self.blend_ctrl = np.zeros(self.model.nu)
        self.started = False

    def fraction(self, time):
        return smooth((time - SETTLE) / self.ramp) - smooth((time - self.return_start) / self.ramp)

    def blend(self, time):
        share = .5 + (self.target - .5) * self.fraction(time)
        hi = min(len(self.shares) - 1, int(np.searchsorted(self.shares, share, side="right")))
        lo = max(0, hi - 1)
        amount = (share - self.shares[lo]) / max(self.shares[hi] - self.shares[lo], 1e-9)
        return lo, hi, float(np.clip(amount, 0., 1.))

    def setpoint(self, time):
        if time < SETTLE:
            return super().setpoint(time)
        a, b, w = self.blend(time)
        m = self.model
        mujoco.mj_differentiatePos(m, self.step_error, 1., self.qs[a], self.qs[b])
        q = self.qs[a].copy()
        mujoco.mj_integratePos(m, q, self.step_error, w)
        fade = 1. - smooth((time - SETTLE) / min(self.ramp, 1.))
        mujoco.mj_integratePos(m, q, self.blend_error, fade)
        return q, self.us[a] + w * (self.us[b] - self.us[a]) + fade * self.blend_ctrl, (
            self.centres[a] + w * (self.centres[b] - self.centres[a]))

    def targets(self, policy=None):
        d = self.data
        if d.time < SETTLE:
            self.gain = self.base_gain
            return super().targets(policy)
        if not self.started:
            self.started = True
            centre = d.geom_xpos[self.tips, :2].mean(axis=0)
            actual = d.qpos.copy()
            for address in self.free:
                actual[address:address+2] -= centre - self.centres[0]
            mujoco.mj_differentiatePos(self.model, self.blend_error, 1., self.qs[0], actual)
            previous = d.ctrl.copy()
            super().targets(policy)
            self.blend_ctrl[:] = previous - d.ctrl
            d.ctrl[:] = previous
            return
        a, b, w = self.blend(d.time)
        self.gain = self.gains[a] + w * (self.gains[b] - self.gains[a])
        super().targets(policy)


def build(design, rows):
    rig = LqrStanding(design)
    out = []
    for i, row in enumerate(rows):
        gain = rig.gain if i == 0 else gain_from_design(rig, np.asarray(row["qpos"]), np.asarray(row["ctrl"]),
                                                       design, lateral=1e6, com_sway=1e6)
        out.append({**row, "gain": gain.tolist()})
        print(f"Gain ready for {row['share']:.0%}", flush=True)
    return out


def run(design, rows, side, target, ramp, kick, gif=None, trace=None):
    rig = Transfer(design, rows, side, target, ramp)
    m, d = rig.model, rig.data
    mujoco.mj_resetData(m, d)
    d.qpos[:] = rig.initial
    mujoco.mj_forward(m, d)
    period = HOLD * m.opt.timestep
    kick_tick = round(rig.hold_start / period) + round(.5 / period)
    samples, frames = [], []
    shaft = set(np.flatnonzero(m.geom_contype == 32))
    legs = {m.body(f"{side}_{part}").id for side in ("left", "right") for part in ("thigh", "shin", "foot")}
    touches = {}
    renderer = None
    if gif is not None:
        from PIL import Image, ImageDraw, ImageFont
        renderer = mujoco.Renderer(m, height=420, width=640)
        font = ImageFont.load_default(size=15)
        next_frame = SETTLE - .6
    seconds = rig.return_end + TAIL
    start_tips = d.geom_xpos[rig.tips, :2].copy()
    peak_drift, fell = 0., False
    try:
        for i in range(round(seconds / m.opt.timestep)):
            if i % HOLD == 0:
                if i // HOLD == kick_tick:
                    d.qvel[:2] += kick
                rig.targets()
            mujoco.mj_step(m, d)
            if d.time >= SETTLE:
                for c in d.contact:
                    for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                        if a in shaft and m.geom_bodyid[b] in legs:
                            body = m.body(m.geom_bodyid[b]).name
                            touches.setdefault(body, float(d.time))
            if i % HOLD:
                continue
            feet, tips, grounded = rig.loads()
            lean = float(np.degrees(np.arccos(np.clip(d.xmat[rig.body, 8], -1., 1.))))
            peak_drift = max(peak_drift, float(np.linalg.norm(d.geom_xpos[rig.tips, :2] - start_tips, axis=1).max()))
            samples.append((d.time, *feet, *tips, lean))
            if renderer is not None and d.time >= next_frame:
                next_frame += .05
                renderer.update_scene(d, camera="profile")
                frame = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 0, frame.width, 29), fill="#142222")
                draw.text((10, 6), f"Left/right cap {tips[0]:.0f}/{tips[1]:.0f} N"
                                    f"     Left/right shoe {feet[0]:.0f}/{feet[1]:.0f} N",
                          font=font, fill="white")
                frames.append(frame)
            fell = grounded or lean > 38. or d.qpos[2] < rig.initial[2] - .26 or not np.isfinite(d.qpos).all()
            if fell:
                break
    finally:
        if renderer is not None:
            renderer.close()
    if frames:
        frames[0].save(gif, save_all=True, append_images=frames[1:], duration=50, loop=0)
    data = np.asarray(samples)
    if trace is not None:
        with trace.open("x", encoding="utf-8") as stream:
            json.dump({"columns": ["time_s", "left_shoe_N", "right_shoe_N", "left_cap_N", "right_cap_N", "lean_deg"],
                       "samples": data.tolist()}, stream)
    t = data[:, 0]
    transfer = data[t >= SETTLE]
    hold = data[(t >= rig.hold_start) & (t < rig.return_start)]
    stance = 0 if side == "left" else 1
    shares = lambda a: a[:, 3 + stance] / np.maximum(a[:, 3:5].sum(axis=1), 1.)
    hold_share = float(shares(hold).mean()) if len(hold) else None
    tail = data[t >= t[-1] - 1.]
    loaded = (np.min(tail[:, 1:3], axis=1) >= .16 * rig.weight) & (
        np.min(tail[:, 3:5], axis=1) >= .12 * rig.weight) & (tail[:, 1:3].sum(axis=1) >= .75 * rig.weight)
    first_unloaded = transfer[transfer[:, 1:3].min(axis=1) < 1.] if len(transfer) else []
    end_share = float(shares(tail).mean())
    foot_fraction = float(tail[:, 1:3].sum(axis=1).mean() / rig.weight)
    stable = (not fell and d.time >= seconds - .003 and len(tail) >= round(.75 / period)
              and np.all(loaded[-round(.75 / period):]) and .80 <= foot_fraction <= 1.15
              and .45 <= end_share <= .55 and np.sqrt(np.mean(tail[:, 5] ** 2)) <= 9. and peak_drift <= .055)
    passed = stable and not len(first_unloaded) and hold_share is not None and abs(hold_share - target) <= .03
    return {"side": side, "kick": kick, "target": target, "ramp_s": ramp, "pass": passed, "fell": bool(fell),
            "end_s": float(d.time), "hold_share": hold_share, "returned_to_gate": stable,
            "final_stance_share": end_share, "final_feet_fraction": foot_fraction,
            "hold_caps_N": hold[:, 3:5].mean(axis=0).tolist() if len(hold) else None,
            "hold_shoes_N": hold[:, 1:3].mean(axis=0).tolist() if len(hold) else None,
            "min_shoes_N": transfer[:, 1:3].min(axis=0).tolist() if len(transfer) else None,
            "first_shoe_unload_s": float(first_unloaded[0, 0]) if len(first_unloaded) else None,
            "peak_lean_deg": float(data[:, 5].max()), "leg_shaft_contacts": touches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--knots", type=Path, required=True)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--target", type=float)
    parser.add_argument("--ramp", type=float, default=2.)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gif", type=Path)
    parser.add_argument("--trace", type=Path, help="save the nominal GIF replay's tick-by-tick loads")
    args = parser.parse_args()
    if args.out.exists() or args.gif and args.gif.exists() or args.trace and args.trace.exists():
        parser.error("Use fresh output paths")
    if args.trace and not args.gif:
        parser.error("A trace is available for the nominal GIF replay")
    design, rows = read(args.controller), read(args.knots)["knots"]
    if args.build:
        result = {"knots": build(design, rows)}
    else:
        target = args.target or rows[-1]["share"]
        if not .5 < target <= rows[-1]["share"]:
            parser.error("Target must be above 50% and within the static schedule")
        result = {"target": target, "cases": []}
        sides, kicks = (("left",), ((0., 0.),)) if args.gif else (("left", "right"), HELD_OUT)
        for side in sides:
            for kick in kicks:
                row = run(design, rows, side, target, args.ramp, kick, args.gif, args.trace)
                result["cases"].append(row)
                print(side, kick, row["pass"], row["hold_share"], row["end_s"], flush=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)


if __name__ == "__main__":
    main()
