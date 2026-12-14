"""v4 scripted lift and replant: pose-table reference, force-target feedforward, time-varying LQR.

python v4_lift.py [--gif out.gif]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import mujoco

from v4_ref import Ref

HERE = Path(__file__).resolve().parent
TICK = .012
LQR_DT = .012            # feedback period; .002 runs the LQR every physics step inside a tick
SHOE_TOTAL = 2 * 286.5
LIFT_SHOE_N = 30.
LIFT_MM = 8.
BLEND_N = 60.
BACK_APPROACH = True
SINGLE_K_SCALE = 1.
SINGLE_YAW_W = (0., 1.)
SINGLE_CAP_W = 1000.      # single stance: task weight on the lifted cap xy (v4.1 hip yaw lets the swing pole drift)
SINGLE_LAT_W = (10., 1.)    # single-stance (root y pos, vel) weights: let the CoM follow the planned inward fall
SWING_W = (1.5, .04)       # single-stance (pos, vel) weights on right-side joints   # (yaw angle, yaw rate) LQR weights in single stance
SHIFT_RATE = 2.2          # 1/s, below sqrt(9.81 / 1.2 m) = 2.86
TASK_W = dict(com=0., cap=0., seat=0., seat_rot=0.)
# (name, duration s) of each segment; the knots are built per segment below.
TIMING = dict(settle=.3, shift=4.0, pre=.05, lift=.25, hold=.30, lower=.25, post=.05, back=1.2, end=.6)


def smooth(x):
    x = np.clip(x, 0., 1.)
    return x * x * (3. - 2. * x)


class Plan:
    """Knots (q, ctrl, contact mode) along the lift, plus an LQR gain per knot."""

    def __init__(self, ref, n_shift=9, n_lift=4, lqr=None):
        self.ref = f = ref
        m = f.m
        f._kin(f.q0)
        com0 = f.d.subtree_com[f.rider, :2].copy()
        cap = f.tip0[0, :2].copy()
        self.lqr = lqr or {}
        q = f.q0.copy()
        shift = []
        for s in np.linspace(0., 1., n_shift):
            q, _ = f.ik(q.copy(), com0 + s * (cap - com0), 0.)
            right = 286.5 + s * (LIFT_SHOE_N - 286.5)
            shift.append(self.knot(q, right, True))
        lift = [shift[-1]]
        for h in np.linspace(1.5, LIFT_MM, n_lift) / 1000.:
            q, _ = f.ik(q.copy(), cap, h)
            lift.append(self.knot(q, LIFT_SHOE_N, False))
        self.shift, self.lift = shift, lift
        # contact-aware segments: (start time, duration, knot list, forward?)
        T = TIMING
        t = T["settle"]
        self.segments = []
        for name, knots, fwd in (("shift", shift, True), ("pre", None, None), ("lift", lift, True),
                                 ("hold", None, None), ("lower", lift, False), ("post", None, None),
                                 ("back", shift, False), ("end", None, None)):
            self.segments.append((name, t, T[name], knots, fwd))
            t += T[name]
        self.duration = t

    def knot(self, q, right_shoe, right_cap):
        f = self.ref
        st = f.statics(q, right_shoe, right_cap)
        tau = st["tau"]
        return dict(q=q.copy(), u=f.ctrl(q, tau), tau=tau, right_cap=right_cap,
                    sat=float(np.max(np.abs(tau) / f.flim)))

    def at(self, t):
        """Reference (q, qdot, ctrl, gain-key) at time t."""
        m = self.ref.m
        state = (self.shift, 0)   # (knot list, index) of the current resting knot
        for name, t0, dur, knots, fwd in self.segments:
            if knots is None:
                if t < t0 + dur:
                    break
                continue
            if t < t0:
                break
            if t >= t0 + dur:
                state = (knots, len(knots) - 1 if fwd else 0)
                continue
            x = (t - t0) / dur
            p = smooth(x)
            dp = 6. * x * (1. - x) / dur
            if not fwd:
                p, dp = 1. - p, -dp
            mix = p * (len(knots) - 1)
            a = min(int(mix), len(knots) - 2)
            fr = mix - a
            k0, k1 = knots[a], knots[a + 1]
            dq = np.empty(m.nv)
            mujoco.mj_differentiatePos(m, dq, 1., k0["q"], k1["q"])
            q = k0["q"].copy()
            mujoco.mj_integratePos(m, q, dq, fr)
            key = (id(knots), a + (1 if fr > .5 else 0))
            near = k1 if fr > .5 else k0
            if knots is self.lift and a == 0 and fr <= .5:
                near = knots[1]            # keep single-stance gains once the lift starts
                key = (id(knots), 1)
            return q, dq * dp * (len(knots) - 1), (1. - fr) * k0["u"] + fr * k1["u"], key, near
        knots, i = state
        k = knots[i]
        return k["q"], np.zeros(m.nv), k["u"], (id(knots), i), k

    def gain(self, key, knot, single=False):
        key = key + (single,)
        if key not in self.lqr:
            self.lqr[key] = lqr_gain(self.ref, knot, right_contact=knot["right_cap"] and not single)
        return self.lqr[key]


def lqr_gain(ref, knot, right_contact=True):
    m = ref.m
    if not right_contact:                      # linearize with the right cap-floor pair switched off
        m = ref.m_single
    d = mujoco.MjData(m)
    d.qpos[:], d.ctrl[:] = knot["q"], knot["u"]
    mujoco.mj_forward(m, d)
    nv, nu = m.nv, m.nu
    A, B = np.empty((2 * nv, 2 * nv)), np.empty((2 * nv, nu))
    mujoco.mjd_transitionFD(m, d, 1e-6, True, A, B, None, None)
    Z = np.vstack((np.hstack((A, B)), np.hstack((np.zeros((nu, 2 * nv)), np.eye(nu)))))
    Z = np.linalg.matrix_power(Z, round(LQR_DT / m.opt.timestep))
    A, B = Z[:2 * nv, :2 * nv], Z[:2 * nv, 2 * nv:]
    Q = np.diag(np.r_[[150, 150, 350, 100, 100, 45], np.full(nv - 6, 1.5),
                      [10, 10, 10, 2, 2, 1], np.full(nv - 6, .04)])
    # optional task-space terms: CoM over support, caps in place, shoes seated (per metre / radian)
    J = ref.task_jac(knot["q"]) if any(TASK_W.values()) else np.zeros((20, nv))
    w = np.r_[TASK_W["com"], TASK_W["com"], np.full(3, TASK_W["cap"]), np.full(3, TASK_W["cap"]),
              np.tile(np.r_[np.full(3, TASK_W["seat"]), np.full(3, TASK_W["seat_rot"])], 2)]
    Q[:nv, :nv] += J.T @ np.diag(w) @ J
    Q[nv:, nv:] += .02 * J.T @ np.diag(w) @ J
    if not right_contact:          # single stance: the free right leg/arm must not be used as a counterweight
        Q[1, 1], Q[nv + 1, nv + 1] = SINGLE_LAT_W    # let the CoM follow the planned inward fall
        for j in range(m.njnt):
            if m.joint(j).name.startswith("right_") and m.jnt_type[j] in (2, 3):
                Q[m.jnt_dofadr[j], m.jnt_dofadr[j]] = SWING_W[0]
                Q[nv + m.jnt_dofadr[j], nv + m.jnt_dofadr[j]] = SWING_W[1]
    if not right_contact and SINGLE_CAP_W:
        Jc = ref.task_jac(knot["q"])[5:7]
        Q[:nv, :nv] += SINGLE_CAP_W * Jc.T @ Jc
        Q[nv:, nv:] += .02 * SINGLE_CAP_W * Jc.T @ Jc
    R = np.eye(nu) * .4
    P = Q.copy()
    for _ in range(3000):
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        Pn = Q + A.T @ P @ (A - B @ K)
        if np.max(np.abs(Pn - P)) < 1e-7 * max(1., np.max(np.abs(P))):
            P = Pn
            break
        P = (Pn + Pn.T) / 2.
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)


def rollout(plan, frames=None, clip=.30, seed=None):
    f, m = plan.ref, plan.ref.m
    d = mujoco.MjData(m)
    d.qpos[:], d.ctrl[:] = f.q0, f.u0
    rng = np.random.default_rng(seed) if seed is not None else None
    if rng is not None:
        mujoco.mj_integratePos(m, d.qpos, rng.normal(0., .00015, m.nv), 1.)
    mujoco.mj_forward(m, d)
    rig = f.rig
    rig.d, rig_m = d, m
    sub = round(TICK / m.opt.timestep)
    err = np.empty(m.nv)
    rows = []
    right_cap_N = 1e3
    for tick in range(int(plan.duration / TICK)):
        t = tick * TICK
        q, qd, u, key, knot = plan.at(t)
        K = plan.gain(key, knot)
        if knot["right_cap"]:                   # blend toward single-stance gains as the right cap unloads
            w = float(np.clip(right_cap_N / BLEND_N, 0., 1.))
            if w < 1.:
                K = w * K + (1. - w) * plan.gain(key, knot, single=True)
        mujoco.mj_differentiatePos(m, err, 1., q, d.qpos)
        d.ctrl[:] = np.clip(u - np.clip(K @ np.r_[err, d.qvel - qd], -clip, clip), rig.lo, rig.hi)
        for _ in range(sub):
            mujoco.mj_step(m, d)
        shoes, caps, _ = rig.loads()
        right_cap_N = caps[1]
        clear = 1000. * (d.geom_xpos[f.tip[1], 2] - f.r)
        up = d.xmat[f.rider, 8]
        tilt = float(np.degrees(np.arccos(np.clip(up, -1., 1.))))
        rows.append([d.time, *shoes, *caps, clear, tilt, 1000. * float(np.abs(err[:3]).max())])
        if frames is not None and tick % 3 == 0:
            frames.append(d.qpos.copy())
        if not np.isfinite(d.qpos).all() or tilt > 30.:
            break
    rig.d = mujoco.MjData(m)
    return np.array(rows)


def approach(t, rate):
    """Critically damped step 0 -> 1 and its rate. With rate below sqrt(g/h) the zero-moment point never passes
    the target before the CoM gets there, so the unloading cap stays loaded until the shift is nearly done."""
    e = np.exp(-rate * t)
    return 1. - (1. + rate * t) * e, rate * rate * t * e


def seg(plan, knots, x, dur, forward=True, p=None, dp=None):
    """Reference along a knot list at fraction x of a segment of length dur (or at progress p, rate dp)."""
    m = plan.ref.m
    x = float(np.clip(x, 0., 1.))
    if p is None:
        p, dp = smooth(x), 6. * x * (1. - x) / dur
    if not forward:
        p, dp = 1. - p, -dp
    mix = p * (len(knots) - 1)
    a = min(int(mix), len(knots) - 2)
    fr = mix - a
    k0, k1 = knots[a], knots[a + 1]
    dq = np.empty(m.nv)
    mujoco.mj_differentiatePos(m, dq, 1., k0["q"], k1["q"])
    q = k0["q"].copy()
    mujoco.mj_integratePos(m, q, dq, fr)
    i = a + (1 if fr > .5 else 0)
    return q, dq * dp * (len(knots) - 1), (1. - fr) * k0["u"] + fr * k1["u"], (id(knots), i), knots[i]


def rollout_event(plan, frames=None, clip=.30, seed=None, unload_N=20., min_shift=.7, log=None):
    """Shift on a clock; start the lift when the right cap has actually unloaded; lower; shift back."""
    f, m, rig, T = plan.ref, plan.ref.m, plan.ref.rig, TIMING
    d = mujoco.MjData(m)
    d.qpos[:], d.ctrl[:] = f.q0, f.u0
    if seed is not None:
        rng = np.random.default_rng(seed)
        mujoco.mj_integratePos(m, d.qpos, rng.normal(0., .00015, m.nv), 1.)
    mujoco.mj_forward(m, d)
    rig.d = d
    sub, err, rows = round(TICK / m.opt.timestep), np.empty(m.nv), []
    phase, t_phase, right_cap_N, s_now = "settle", 0., 1e3, 0.
    events = {}
    for tick in range(int(12. / TICK)):
        t = tick * TICK
        el = t - t_phase
        single = False
        if phase == "settle":
            ref = seg(plan, plan.shift, 0., 1.)
            if el >= T["settle"]:
                phase, t_phase = "shift", t
        if phase == "shift":
            s_now, ds = approach(el, SHIFT_RATE)
            ref = seg(plan, plan.shift, 0., 1., p=s_now, dp=ds)
            if (right_cap_N < unload_N and s_now >= min_shift) or el >= T["shift"]:
                events["lift"] = t
                phase, t_phase, el = "lift", t, 0.
        if phase == "lift":
            ref = seg(plan, plan.lift, el / T["lift"], T["lift"])
            single = True
            if el >= T["lift"] + T["hold"]:
                phase, t_phase, el = "lower", t, 0.
        if phase == "lower":
            ref = seg(plan, plan.lift, el / T["lower"], T["lower"], forward=False)
            single = el < T["lower"] * .8
            if el >= T["lower"] + T["post"]:
                events["lowered"] = t
                phase, t_phase, el = "back", t, 0.
        if phase == "back":
            if BACK_APPROACH:
                pb, dpb = approach(el, SHIFT_RATE)
                ref = seg(plan, plan.shift, 0., 1., p=1. - pb, dp=-dpb)
            else:
                ref = seg(plan, plan.shift, el / T["back"], T["back"], forward=False)
            if el >= T["back"] + T["end"]:
                break
        q, qd, u, key, knot = ref
        if single:
            K = SINGLE_K_SCALE * plan.gain(key, knot, single=True)
        else:
            K = plan.gain(key, knot)
            if knot["right_cap"]:
                w = float(np.clip(right_cap_N / BLEND_N, 0., 1.))
                if w < 1.:
                    K = w * K + (1. - w) * plan.gain(key, knot, single=True)
        inner = round(LQR_DT / m.opt.timestep)
        for k_sub in range(sub):
            if k_sub % inner == 0:
                mujoco.mj_differentiatePos(m, err, 1., q, d.qpos)
                d.ctrl[:] = np.clip(u - np.clip(K @ np.r_[err, d.qvel - qd], -clip, clip), rig.lo, rig.hi)
            mujoco.mj_step(m, d)
        shoes, caps, _ = rig.loads()
        right_cap_N = caps[1]
        clear = 1000. * (d.geom_xpos[f.tip[1], 2] - f.r)
        tilt = float(np.degrees(np.arccos(np.clip(d.xmat[f.rider, 8], -1., 1.))))
        rows.append([d.time, *shoes, *caps, clear, tilt, 1000. * float(np.abs(err[:3]).max()), "settle shift lift lower back".split().index(phase)])
        if frames is not None and tick % 3 == 0:
            frames.append(d.qpos.copy())
        if log is not None and tick % 8 == 0:
            yaw = np.degrees(np.arctan2(d.xmat[f.rider, 3], d.xmat[f.rider, 0]))
            log.append((round(d.time, 2), phase, np.round(1000 * err[:3], 1).tolist(), np.round(np.degrees(err[3:6]), 2).tolist(),
                        round(float(yaw), 2), np.round(1000 * (d.geom_xpos[f.tip[0], :2] - f.tip0[0, :2]), 1).tolist()))
        if not np.isfinite(d.qpos).all() or tilt > 30.:
            break
    rig.d = mujoco.MjData(m)
    return np.array(rows), events


def report(rows, plan):
    w = (rows[:, 8] == 2) | (rows[:, 8] == 3)
    unloaded = w & (rows[:, 4] < 5.) & (rows[:, 5] > 2.)
    band = unloaded & (rows[:, 2] >= 20.) & (rows[:, 2] <= 40.)
    return dict(survived_s=float(rows[-1, 0]), full=bool(rows[-1, 8] == 4 and rows[-1, 6] < 30.),
                peak_clear_mm=float(rows[w, 5].max()) if w.any() else 0.,
                unloaded_s=float(unloaded.sum() * TICK), in_band_s=float(band.sum() * TICK),
                max_tilt=float(rows[:, 6].max()), max_root_err_mm=float(rows[:, 7].max()))


def render(plan, frames, out):
    from PIL import Image, ImageDraw
    m = plan.ref.m
    d = mujoco.MjData(m)
    imgs = []
    with mujoco.Renderer(m, width=480, height=480) as r:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [.05, 0, .8], 3.4, 180, -5
        for i, q in enumerate(frames):
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera=cam)
            im = Image.fromarray(r.render())
            ImageDraw.Draw(im).text((8, 8), f"v4 scripted lift  t={i * 3 * TICK:.2f}s", fill=(255, 255, 255))
            imgs.append(im)
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=36, loop=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif")
    ap.add_argument("--seeds", type=int, default=0)
    a = ap.parse_args()
    plan = Plan(Ref())
    print("knot torque use (max |tau|/limit):", [round(k["sat"], 2) for k in plan.shift + plan.lift[1:]], flush=True)
    frames = [] if a.gif else None
    rows, ev = rollout_event(plan, frames)
    rep = report(rows, plan)
    rep.update({k: round(v, 3) for k, v in ev.items()})
    print("nominal", json.dumps(rep), flush=True)
    for t in np.arange(0, rows[-1, 0], .15):
        r = rows[np.argmin(np.abs(rows[:, 0] - t))]
        print(f"  ph {int(r[8])} t {r[0]:5.2f} shoe {r[1]:5.0f}/{r[2]:5.0f} cap {r[3]:5.0f}/{r[4]:5.0f} clear {r[5]:5.1f} tilt {r[6]:4.1f}")
    for s in range(a.seeds):
        print("seed", s, json.dumps(report(rollout_event(plan, seed=s)[0], plan)), flush=True)
    if a.gif:
        render(plan, frames, a.gif)


if __name__ == "__main__":
    main()
