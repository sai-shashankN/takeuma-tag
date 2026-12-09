"""Weight transfer: shift the rider's weight onto one stilt and back while standing in place.

This is the step before lifting a pole. The rider slides its pelvis sideways over the feet with a
parallelogram leg motion (both hip rolls by theta, both ankle rolls by -theta, so the shoes stay flat
on the footrests). The hands are kept on the pole grips by a few inverse-kinematics iterations on the
arm joints. The promoted standing LQR controller tracks this moving setpoint and keeps balance.

Profile: settle 5 s, shift over `--ramp` seconds, hold, shift back, hold. The measured outcome is the share
of body weight on each pole tip, whether each shoe stays loaded on its footrest, torso tilt, and falls.

    python rig/weight_transfer.py sweep
    python rig/weight_transfer.py run --amount 0.15 --gif rig/walking/weight-transfer/shift.gif
"""

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from continuous_train import read, write
from standing_lqr import FOLDER as LQR_FOLDER, HOLD, LqrStanding

FOLDER = LQR_FOLDER.parent / "weight-transfer"
SIDES = ("left", "right")


def smooth(x):
    x = min(1., max(0., x))
    return x * x * (3 - 2 * x)


class WeightShift(LqrStanding):
    def __init__(self, design, amount, settle=5., ramp=2., hold=2.):
        super().__init__(design)
        m = self.model
        self.amount, self.settle, self.ramp_s, self.hold = amount, settle, ramp, hold
        joint = {m.joint(j).name: m.jnt_qposadr[j] for j in range(m.njnt)}
        self.hips = [joint[f"{s}_hip_roll"] for s in SIDES]
        self.ankles = [joint[f"{s}_ankle_roll"] for s in SIDES]
        self.arm_joints = [m.joint(f"{s}_{n}").id for s in SIDES for n in ("shoulder_roll", "shoulder_pitch", "elbow")]
        self.arm_q = [m.jnt_qposadr[j] for j in self.arm_joints]
        self.arm_v = [m.jnt_dofadr[j] for j in self.arm_joints]
        self.act_q = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        self.shoe_ids = [m.geom(f"{s}_shoe").id for s in SIDES]
        self.scratch = mujoco.MjData(m)
        self.jac = np.zeros((3, m.nv))

    def theta(self, time):
        t = time - self.settle
        up = smooth(t / self.ramp_s)
        down = smooth((t - self.ramp_s - self.hold) / self.ramp_s)
        # Positive hip roll swings the feet toward +y, i.e. moves the pelvis toward -y (right).
        # A positive amount therefore shifts the weight to the LEFT stilt with theta = -amount.
        return -self.amount * (up - down)

    def shifted(self, q, theta):
        m, s = self.model, self.scratch
        s.qpos[:] = q
        mujoco.mj_kinematics(m, s)
        shoes = s.geom_xpos[self.shoe_ids].mean(axis=0).copy()
        palms = s.site_xpos[self.palms].copy()
        q2 = q.copy()
        for hip, ankle in zip(self.hips, self.ankles):
            q2[hip] += theta
            q2[ankle] -= theta
        s.qpos[:] = q2
        mujoco.mj_kinematics(m, s)
        q2[:3] += shoes - s.geom_xpos[self.shoe_ids].mean(axis=0)  # keep the shoes where they were
        for _ in range(12):  # keep the palms on the grips
            s.qpos[:] = q2
            mujoco.mj_kinematics(m, s)
            mujoco.mj_comPos(m, s)
            for side, site in enumerate(self.palms):
                err = palms[side] - s.site_xpos[site]
                if np.linalg.norm(err) < 2e-4:
                    continue
                mujoco.mj_jacSite(m, s, self.jac, None, site)
                cols = self.arm_v[3 * side:3 * side + 3]
                j = self.jac[:, cols]
                step = j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(3), err)
                for adr, dq in zip(self.arm_q[3 * side:3 * side + 3], step):
                    q2[adr] += dq
        return q2

    def setpoint(self, time):
        q, u, support = super().setpoint(time)
        theta = self.theta(time)
        if abs(theta) < 1e-9:
            return q, u, support
        q2 = self.shifted(q, theta)
        # Position motors: keep the same torque offsets, move the targets with the joints.
        return q2, u + (q2[self.act_q] - q[self.act_q]), support


class ScheduledShift(WeightShift):
    """Gain-scheduled shift: interpolates setpoints and LQR gains between equilibria recorded along the shift.

    One controller linearized at the centred stance lost balance beyond about 59% load on one tip: off
    centre, the loaded leg needs more torque and the roll dynamics change. Each knot is a settled
    closed-loop state at a larger shift, re-linearized with the same LQR weights.
    """

    def __init__(self, design, amount, knots, settle=5., ramp=2., hold=2.):
        super().__init__(design, amount, settle, ramp, hold)
        self.knots = knots
        self.thetas = np.array([abs(k["theta"]) for k in knots])
        self.k_q = [np.asarray(k["qpos"]) for k in knots]
        self.k_u = [np.asarray(k["ctrl"]) for k in knots]
        self.k_gain = [np.asarray(k["gain"]) for k in knots]
        self.delta = np.zeros(self.model.nv)
        self.base_gain = self.gain.copy()
        self.scheduled = False

    def bracket(self, theta):
        size = abs(theta)
        if size >= self.thetas[-1]:
            return len(self.thetas) - 1, len(self.thetas) - 1, 0.
        hi = int(np.searchsorted(self.thetas, size, side="right"))
        lo = hi - 1
        return lo, hi, (size - self.thetas[lo]) / (self.thetas[hi] - self.thetas[lo])

    def setpoint(self, time):
        q, u, support = LqrStanding.setpoint(self, time)
        if time < self.settle:  # still settling into the standing equilibrium
            return q, u, support
        theta = self.theta(time)
        lo, hi, w = self.bracket(theta)
        if lo == hi:  # beyond the last knot: extrapolate kinematically from it
            extra = -(abs(theta) - self.thetas[-1])
            q2 = self.shifted(self.k_q[-1], extra) if abs(extra) > 1e-9 else self.k_q[-1]
            return q2, self.k_u[-1] + (q2[self.act_q] - self.k_q[-1][self.act_q]), support
        mujoco.mj_differentiatePos(self.model, self.delta, 1., self.k_q[lo], self.k_q[hi])
        q2 = self.k_q[lo].copy()
        mujoco.mj_integratePos(self.model, q2, self.delta, w)
        return q2, (1 - w) * self.k_u[lo] + w * self.k_u[hi], support

    def targets(self, policy=None):
        time = self.data.time
        if time == 0.:
            self.scheduled = False
        if time < self.settle:
            self.gain = self.base_gain
        else:
            if not self.scheduled:
                # Knot motor commands already contain the settled integral correction; start it from zero.
                self.scheduled = True
                self.integral = np.zeros(2)
            lo, hi, w = self.bracket(self.theta(time))
            self.gain = (1 - w) * self.k_gain[lo] + w * self.k_gain[hi]
        self.gain = self.adjust_gain(self.gain)
        super().targets(policy)

    def adjust_gain(self, gain):
        """Hook for subclasses (pole_lift.py blends in a landing gain)."""
        return gain


class ShareTracking(ScheduledShift):
    """Commands the tip-load share instead of the shift angle (outer loop over the scheduled LQR).

    Past about 73% on the left tip a fixed shift angle is not an equilibrium: at 0.079 rad the angle was held
    constant and the load kept running onto the left pole (72% -> 87%) while the loaded knee sagged, until the
    right pole unloaded and the rider fell. Here the angle is a feedforward from the knots' share-vs-angle
    curve plus a PI correction on the measured (filtered) share, rate-limited, so a runaway is met by easing
    the shift back. The gains are still scheduled on the resulting angle.
    """

    def __init__(self, design, target, knots, settle=5., ramp=2., hold=2., kp=.1, ki=.3, rate=.06, filter_s=.08, margin=.02):
        self.th = 0.
        super().__init__(design, target, knots, settle, ramp, hold)
        self.target, self.kp, self.ki, self.rate, self.filter_s = target, kp, ki, rate, filter_s
        self.k_share = np.array([.5] + [k["left_tip_share"] for k in knots[1:]])
        self.th_max = self.thetas[-1] + margin
        self.measured = .5

    def share_goal(self, time):
        t = time - self.settle
        return .5 + (self.target - .5) * (smooth(t / self.ramp_s) - smooth((t - self.ramp_s - self.hold) / self.ramp_s))

    def feedforward(self, share):
        if share <= self.k_share[-1]:
            return float(np.interp(share, self.k_share, self.thetas))
        slope = (self.thetas[-1] - self.thetas[-2]) / max(self.k_share[-1] - self.k_share[-2], 1e-3)
        return self.thetas[-1] + slope * (share - self.k_share[-1])

    def theta(self, time):
        return self.th if time >= self.settle else 0.

    def targets(self, policy=None):
        time, period = self.data.time, HOLD * self.model.opt.timestep
        if time == 0.:
            self.th, self.share_integral, self.measured = 0., 0., .5
        if time >= self.settle:
            _, tips, _ = self.loads()
            share = tips[0] / max(tips[0] + tips[1], 1.)
            self.measured += period / (self.filter_s + period) * (share - self.measured)
            goal = self.share_goal(time)
            error = goal - self.measured
            size = self.feedforward(goal) + self.kp * error + self.ki * self.share_integral
            if 0. < size < self.th_max:  # simple anti-windup
                self.share_integral += error * period
            size = min(max(size, 0.), self.th_max)
            step = self.rate * period
            self.th = min(max(-size, self.th - step), self.th + step)
        super().targets(policy)


def first_knot(design, settle, log=print, lateral=0., foot_hold=0., sway=0., height=0., fore_aft=None):
    """The settled closed-loop standing posture, re-linearized. The design equilibrium is not where the
    controller actually settles (knees differed by about 0.24 rad), so it cannot anchor the schedule."""
    from standing_lqr import gain_from_design
    rig = LqrStanding(design)
    rig.run(None, settle)
    d = rig.data
    qpos, ctrl, speed = d.qpos.copy(), d.ctrl.copy(), np.abs(d.qvel[:22]).max()  # before linearizing touches data
    gain = gain_from_design(rig, qpos, ctrl, design, lateral=lateral, fore_aft=fore_aft, foot_hold=foot_hold,
                            com_sway=sway, height=height)
    log(f"  knot at 0.000 rad: settled after {settle:g} s, max joint speed {speed:.3f}")
    return {"theta": 0., "qpos": qpos.tolist(), "ctrl": ctrl.tolist(), "gain": gain.tolist()}


def build_schedule(design, step=.025, limit=.4, settle=5., ramp=1.5, hold=3., share_stop=.95, log=print, lateral=0., settled_speed=.1, foot_hold=0., knots=None, sway=0., height=0., fore_aft=None):
    from standing_lqr import gain_from_design
    knots = list(knots) if knots else [first_knot(design, settle, log, lateral, foot_hold, sway, height, fore_aft)]
    while abs(knots[-1]["theta"]) + step <= limit + 1e-9:
        amount = abs(knots[-1]["theta"]) + step
        rig = ScheduledShift(design, amount, knots, settle, ramp, hold)
        m, d = rig.model, rig.data
        seconds = settle + ramp + hold  # shift out and hold; never shift back while building
        tips_end = []
        result = rig.run(None, seconds, observer=lambda a, s: tips_end.append(s[4:6]) if s[0] > seconds - .5 else None)
        speed = float(np.abs(d.qvel[:22]).max())
        if result["fell"] or result["seconds"] < seconds - .003:
            log(f"  knot at {amount:.3f} rad: fell at {result['seconds']:.2f} s, schedule stops")
            break
        if speed > settled_speed:
            # Still moving at the end of the hold: not an equilibrium (one such "90%" knot was mid-fall).
            log(f"  knot at {amount:.3f} rad: not settled (max joint speed {speed:.3f}), schedule stops")
            break
        share = float(np.mean([t[0] / max(t[0] + t[1], 1.) for t in tips_end]))
        qpos, ctrl = d.qpos.copy(), d.ctrl.copy()
        gain = gain_from_design(rig, qpos, ctrl, design, lateral=lateral, fore_aft=fore_aft, foot_hold=foot_hold,
                                com_sway=sway, height=height)
        knots.append({"theta": -amount, "qpos": qpos.tolist(), "ctrl": ctrl.tolist(), "gain": gain.tolist(),
                      "left_tip_share": round(share, 3), "max_joint_speed": round(speed, 4)})
        log(f"  knot at {amount:.3f} rad: settled, left tip share {share:.1%}, max joint speed {speed:.3f}")
        if share >= share_stop:
            break
    return knots


def trial(design, amount, settle=5., ramp=2., hold=2., tail=2., observer=None, knots=None, share=None):
    if share:
        rig = ShareTracking(design, share, knots, settle, ramp, hold)
    else:
        rig = ScheduledShift(design, amount, knots, settle, ramp, hold) if knots else WeightShift(design, amount, settle, ramp, hold)
    seconds = settle + 2 * ramp + hold + tail
    m, d = rig.model, rig.data
    rows = []

    offsets = []
    pad, shoe = rig.pads[1], rig.shoes[1]

    def watch(arena, sample):
        time, _, foot_l, foot_r, tip_l, tip_r = sample
        if time <= settle + 2 * ramp + hold:
            offsets.append(float(d.geom_xmat[pad].reshape(3, 3)[:, 1] @ (d.geom_xpos[shoe] - d.geom_xpos[pad])))
        mujoco.mj_subtreeVel(m, d)
        com = d.subtree_com[rig.body][1] - d.geom_xpos[rig.tips, 1].mean()
        lean = math.degrees(math.acos(min(1., d.xmat[rig.body, 8])))
        rows.append((time, foot_l, foot_r, tip_l, tip_r, com, lean, rig.theta(time)))
        if observer:
            observer(arena, sample, rows[-1])

    result = rig.run(None, seconds, observer=watch)
    rows = np.asarray(rows)
    tip_share = rows[:, 3] / np.maximum(rows[:, 3] + rows[:, 4], 1.)
    held = (rows[:, 0] >= settle + ramp) & (rows[:, 0] <= settle + ramp + hold)
    final = rows[:, 0] >= seconds - .5
    weight = rig.weight
    summary = {
        "amount_rad": amount, "share_target": share, "theta_hold_rad": round(float(rows[held, 7].mean()), 4) if held.any() else None,
        "right_shoe_offset_max_mm": round(1000 * float(np.max(np.abs(offsets))), 1) if offsets else None, "seconds": result["seconds"], "fell": result["fell"],
        "left_tip_share_hold_min": round(float(tip_share[held].min()), 3) if held.any() else None,
        "left_tip_share_hold_mean": round(float(tip_share[held].mean()), 3) if held.any() else None,
        "left_tip_share_end": round(float(tip_share[final].mean()), 3) if final.any() else None,
        "right_foot_min_share_hold": round(float(rows[held, 2].min() / weight), 3) if held.any() else None,
        "left_foot_min_share_hold": round(float(rows[held, 1].min() / weight), 3) if held.any() else None,
        "com_lateral_hold_mm": round(1000 * float(rows[held, 5].mean()), 1) if held.any() else None,
        "lean_peak_deg": round(float(rows[:, 6].max()), 1), "torso_rms_deg": result["torso_rms_deg"],
        "tip_drift_m": result["tip_drift_m"],
    }
    summary["completed"] = bool(not result["fell"] and result["seconds"] >= seconds - .003)
    return summary, rows


def render(design, amount, path, settle=5., ramp=2., hold=2., tail=2., knots=None, share=None):
    from PIL import Image, ImageDraw, ImageFont
    rig_frames = []
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [.06, 0., 1.03]
    camera.distance, camera.azimuth, camera.elevation = 3.4, -150., -8.  # three-quarter front view
    state = {"renderer": None, "next": 0.}
    font, small = ImageFont.load_default(size=21), ImageFont.load_default(size=15)

    def observe(arena, sample, row):
        if state["renderer"] is None:
            state["renderer"] = mujoco.Renderer(arena.model, width=840, height=560)
        if row[0] < state["next"]:
            return
        state["next"] += 1 / 24
        r = state["renderer"]
        r.update_scene(arena.data, camera=camera)
        frame = Image.fromarray(r.render())
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, 0, frame.width, 64), fill="#17221e")
        mode = "gain-scheduled LQR" if knots else "single LQR"
        goal = f"target {share:.0%} on left tip  /  shift {-row[7]:.3f} rad" if share else f"shift {amount:.2f} rad"
        draw.text((18, 8), f"Weight transfer  /  {mode}  /  {goal}", font=font, fill="#edf0e7")
        total = max(row[3] + row[4], 1.)
        draw.text((18, 36), f"{row[0]:.2f} s   Pole tips {row[3]:.0f} N left / {row[4]:.0f} N right   "
                  f"Footrests {row[1]:.0f} / {row[2]:.0f} N", font=small, fill="#c0d4c6")
        # load bar: left share of the tip load
        x0, y0, w = 18, frame.height - 34, frame.width - 36
        draw.rectangle((x0, y0, x0 + w, y0 + 16), fill="#2a3531")
        draw.rectangle((x0, y0, x0 + int(w * row[3] / total), y0 + 16), fill="#36a083")
        draw.line((x0 + w // 2, y0 - 4, x0 + w // 2, y0 + 20), fill="#edf0e7", width=2)
        draw.text((x0, y0 - 20), f"left {row[3] / total:.0%}", font=small, fill="#edf0e7")
        draw.text((x0 + w - 80, y0 - 20), f"right {row[4] / total:.0%}", font=small, fill="#edf0e7")
        rig_frames.append(frame)

    summary, _ = trial(design, amount, settle, ramp, hold, tail, observer=observe, knots=knots, share=share)
    if state["renderer"] is not None:
        state["renderer"].close()
    rig_frames[0].save(path, save_all=True, append_images=rig_frames[1:], duration=42, loop=0)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("run", "sweep", "schedule"))
    parser.add_argument("--schedule", type=Path, help="knot file from the schedule mode; enables gain scheduling")
    parser.add_argument("--step", type=float, default=.025)
    parser.add_argument("--extend", type=Path, help="schedule mode: continue from this knot file's knots")
    parser.add_argument("--limit", type=float, default=.4, help="schedule mode: largest shift to try, rad")
    parser.add_argument("--foot-hold", type=float, default=0., help="LQR weight on each shoe's sideways offset on its footrest")
    parser.add_argument("--sway", type=float, default=0., help="LQR weight on the centre of mass's sideways offset from the tip midpoint, for knots")
    parser.add_argument("--height", type=float, default=0., help="LQR weight on rider height for knots (default design value 10)")
    parser.add_argument("--lateral", type=float, default=0., help="LQR weight on rider-vs-poles lateral position for knots")
    parser.add_argument("--fore-aft", type=float, help="schedule: LQR weight on rider-vs-poles fore-aft position")
    parser.add_argument("--controller", type=Path, default=LQR_FOLDER / "lqr-controller.json")
    parser.add_argument("--amount", type=float, default=.15, help="parallelogram shift angle, rad (positive = onto left stilt)")
    parser.add_argument("--amounts", type=float, nargs="+", default=[.05, .1, .15, .2, .25, .3, .35])
    parser.add_argument("--ramp", type=float, default=2.)
    parser.add_argument("--hold", type=float, default=2.)
    parser.add_argument("--gif", type=Path)
    parser.add_argument("--share", type=float, nargs="+", help="run/sweep: command these left tip-load shares (needs --schedule)")
    parser.add_argument("--report", type=Path, default=FOLDER / "sweep.json")
    args = parser.parse_args()
    design = read(args.controller)
    FOLDER.mkdir(parents=True, exist_ok=True)
    knots = read(args.schedule)["knots"] if args.schedule and args.mode != "schedule" else None
    if args.mode == "schedule":
        fore_aft = design.get("fore_aft_weight", 0.) if args.fore_aft is None else args.fore_aft
        if not math.isfinite(fore_aft) or fore_aft < 0.:
            parser.error("--fore-aft must be finite and nonnegative")
        previous = read(args.extend) if args.extend else None
        if previous and args.fore_aft is not None and previous.get("fore_aft_weight", 0.) != fore_aft:
            parser.error("Existing knots use a different fore-aft weight; rebuild them")
        knots = build_schedule(design, step=args.step, limit=args.limit, lateral=args.lateral, foot_hold=args.foot_hold,
                               sway=args.sway, height=args.height, fore_aft=fore_aft,
                               knots=previous["knots"] if previous else None)
        out = args.schedule or FOLDER / "schedule-left.json"
        write(out, {"controller": str(args.controller).replace("\\", "/"), "step_rad": args.step, "lateral_weight": args.lateral, "fore_aft_weight": fore_aft, "foot_hold_weight": args.foot_hold, "com_sway_weight": args.sway, "height_weight": args.height,
                    "knots": knots})
        print(f"{len(knots)} knots saved to {out}")
    elif args.mode == "run":
        share = args.share[0] if args.share else None
        summary = render(design, args.amount, args.gif, ramp=args.ramp, hold=args.hold, knots=knots, share=share) if args.gif else             trial(design, args.amount, ramp=args.ramp, hold=args.hold, knots=knots, share=share)[0]
        print(json.dumps(summary, indent=2))
    else:
        results = []
        for amount in (args.share or args.amounts):
            share = amount if args.share else None
            summary, _ = trial(design, amount, ramp=args.ramp, hold=args.hold, knots=knots, share=share)
            for key, value in summary.items():
                if isinstance(value, np.ndarray):
                    print(f"  (note: {key} was an array {value.shape})")
                    summary[key] = value.tolist()
            results.append(summary)
            label = f"share {share:.2f} (angle {summary['theta_hold_rad']})" if share else f"shift {amount:.3f} rad"
            print(f"{label}: {'ok  ' if summary['completed'] else 'FELL'} right shoe max offset {summary['right_shoe_offset_max_mm']} mm; "
                  f"left tip share during hold {summary['left_tip_share_hold_min']} (min) "
                  f"{summary['left_tip_share_hold_mean']} (mean), back to {summary['left_tip_share_end']}; "
                  f"right shoe min {summary['right_foot_min_share_hold']} of weight; CoM {summary['com_lateral_hold_mm']} mm; "
                  f"peak lean {summary['lean_peak_deg']}°; rms {summary['torso_rms_deg']}°", flush=True)
        write(args.report, {"controller": str(args.controller).replace("\\", "/"), "schedule": str(args.schedule),
                            "ramp_s": args.ramp, "hold_s": args.hold, "results": results})


if __name__ == "__main__":
    main()
