"""PPO residual environment for the v4 lift: scripted base (pose table, force-target feedforward, phase-switched
LQR) plus a learned per-joint correction to the servo targets.

Stages (curriculum):
  0  start standing on the left pole with the right cap just lifted; lift, hold, lower, settle.
  1  start in double support (at rest or partway through the weight shift); shift, lift on unload, hold, lower, settle.
  2  as 1, then shift back to double support.
"""
from pathlib import Path
import pickle

import gymnasium as gym
import mujoco
import numpy as np

import v4_lift as L
from v4_ref import Ref

HERE = Path(__file__).resolve().parent
CACHE = HERE / "plan-cache.pkl"
PHASES = ("settle", "shift", "lift", "lower", "back")
UNLOAD_N, MIN_SHIFT = 20., .9
BLEND_TICKS = 4                  # ~50 ms gain blend at phase boundaries
CLEAR_TARGET, CLEAR_WIDTH = .006, .003
SHOE_BAND = (20., 40.)
ADAPT_ITERS = 12
CONTACT_N, CONTACT_CLEAR = 5., .0005   # right cap in contact: gates the shift back
STAGE1_BACK_S = .6               # stage < 2 ends this long into the shift back (s ~ 0.62)
REPLANT_OK_N = 80.               # success: mean right-cap load over the last 0.2 s of the settle
PRESS_M = .002                   # press the right cap this much deeper until it is loaded
REPLANT_TIMEOUT = 1.
BACK_PRESS_N, BACK_PRESS_M = 50., .004   # keep pressing the right cap down in the shift back until loaded
LAND_TOL = .080                  # replanted right cap within 80 mm of its (yaw-rotated) spot
HOLD_S = .18                     # single-stance hold after the lift
ADAPT = True                     # at touchdown, re-solve the shift-back reference for the actual cap layout
COMPLIANT_ARM = True
LIFT_GAIN_MIN = 1                # skip the s=1 lift knot's gains (linearized with the cap sunk in the floor)
FALL = True                      # single stance: CoM starts DELTA0 inside the left cap and follows the natural fall
DELTA0 = .0                      # m inside the left cap the shift aims at (it unloads ~10-20 mm early anyway)
STAGE0_DELTA = .010              # stage 0 start: CoM this far inside the left cap
BACK_RATE = 2.2                  # 1/s, critically damped shift back from the touchdown state
LIFT_COMPOSE = False            # finish the remaining shift during the lift (worse: CoM short of the cap)
LIFT_REBASE = 0                 # at lift: 1 = rotate reference by measured yaw, 2 = also keep joint offsets as zero
SINGLE_UNTIL = .8               # fraction of the lowering after which double-stance gains take over


def residual_scales(m):
    out = np.empty(m.nu)
    for a in range(m.nu):
        name = m.actuator(a).name
        out[a] = .025 if "ankle" in name else .10 if "hip_yaw" in name else .05 if ("hip" in name or "knee" in name) else .10
    return out


def build_cache():
    """Knots and all LQR gains, computed once and shared by every worker."""
    ref = Ref()
    plan = L.Plan(ref)
    gains = {}
    for name, knots in (("shift", plan.shift), ("lift", plan.lift)):
        for i, k in enumerate(knots):
            if k["right_cap"]:
                gains[(name, i, False)] = L.lqr_gain(ref, k, right_contact=True)
            gains[(name, i, True)] = L.lqr_gain(ref, k, right_contact=False)
    strip = lambda ks: [{key: v for key, v in k.items()} for k in ks]
    with open(CACHE, "wb") as fh:
        pickle.dump(dict(shift=strip(plan.shift), lift=strip(plan.lift), gains=gains,
                         q0=ref.q0, u0=ref.u0), fh)
    return CACHE


class CachedPlan:
    def __init__(self, ref, cache):
        self.ref = ref
        self.shift, self.lift = cache["shift"], cache["lift"]
        self.gains = cache["gains"]


def knot_ref(plan, name, knots, p, dp):
    """(q, qdot, ctrl, knot index) at progress p in [0, 1] along a knot list, rate dp (1/s)."""
    m = plan.ref.m
    p = float(np.clip(p, 0., 1.))
    mix = p * (len(knots) - 1)
    a = min(int(mix), len(knots) - 2)
    fr = mix - a
    k0, k1 = knots[a], knots[a + 1]
    dq = np.empty(m.nv)
    mujoco.mj_differentiatePos(m, dq, 1., k0["q"], k1["q"])
    q = k0["q"].copy()
    mujoco.mj_integratePos(m, q, dq, fr)
    return q, dq * dp * (len(knots) - 1), (1. - fr) * k0["u"] + fr * k1["u"], a + (1 if fr > .5 else 0)


class V4LiftEnv(gym.Env):
    metadata = {}

    def __init__(self, stage=0, evaluation=False):
        with open(CACHE, "rb") as fh:
            cache = pickle.load(fh)
        self.f = Ref(mount=(cache["q0"], cache["u0"]))
        self.plan = CachedPlan(self.f, cache)
        self.m = self.f.m
        self.d = mujoco.MjData(self.m)
        self.f.rig.d = self.d
        self.stage, self.evaluation = stage, evaluation
        self.scale = residual_scales(self.m)
        self.arm = np.array([a for a in range(self.m.nu) if self.m.actuator(a).name.startswith("right_")
                             and any(k in self.m.actuator(a).name for k in ("shoulder", "elbow", "wrist"))])
        self.sub = round(L.TICK / self.m.opt.timestep)
        self.omega_g = 9.81
        n_obs = 2 * self.m.nv + 3 + 3 + 2 + 1 + 3 + 2 + 4 + len(PHASES) + 4 + self.m.nu
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        self.action_space = gym.spaces.Box(-1., 1., (self.m.nu,), np.float32)
        self.err = np.empty(self.m.nv)
        self.T = dict(L.TIMING)
        self.T["hold"] = HOLD_S
        self.land_w = .08
        # per-metre direction of the right-cap lift (first lift knot minus the s=1 pose; right cap rises ~4.8 mm)
        k0, k1 = self.plan.lift[0], self.plan.lift[1]
        dq = np.empty(self.m.nv)
        mujoco.mj_differentiatePos(self.m, dq, 1., k0["q"], k1["q"])
        self.d.qpos[:] = k0["q"]; mujoco.mj_kinematics(self.m, self.d); z0 = self.d.geom_xpos[self.f.tip[1], 2]
        self.d.qpos[:] = k1["q"]; mujoco.mj_kinematics(self.m, self.d); z1 = self.d.geom_xpos[self.f.tip[1], 2]
        self.lift_dir = dq / (z1 - z0)
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:] = self.f.q0
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        self.com0 = self.d.subtree_com[self.f.rider, :2].copy()
        self.D = float(np.linalg.norm(self.f.tip0[0, :2] - self.com0))       # centre -> left cap, ~0.162 m
        self.omega = float(np.sqrt(9.81 / self.d.subtree_com[self.f.rider, 2]))
        self.s_target = 1. - DELTA0 / self.D if FALL else 1.
        self.s_start0 = 1. - STAGE0_DELTA / self.D        # stage 0 starts this far inside the left cap

    def set_land_w(self, w):
        self.land_w = float(w)

    def set_stage(self, stage):
        self.stage = int(stage)

    # ---------- reference / base controller ----------
    def reference(self):
        """Advance the phase machine and return (q, qdot, ctrl, gain)."""
        T, el = self.T, self.t - self.t_phase
        pl = self.plan
        if self.phase == "settle":
            if el >= T["settle"]:
                self.switch("shift")
                el = 0.
            else:
                q, qd, u, i = knot_ref(pl, "shift", pl.shift, self.s0, 0.)
                return q, qd, u, ("shift", i, False)
        if self.phase == "shift":
            s, ds = L.approach(el + self.shift_t0, L.SHIFT_RATE)
            s, ds = s * self.s_target, ds * self.s_target
            self.s = s
            if (self.caps[1] < UNLOAD_N and s >= MIN_SHIFT * self.s_target) or el + self.shift_t0 >= T["shift"]:
                self.switch("lift")
                self.unload_t = self.t
                self.s_lift = s
                el = 0.
            else:
                q, qd, u, i = knot_ref(pl, "shift", pl.shift, s, ds)
                return q, qd, u, ("shift", i, False)
        if self.phase == "lift":
            dur = T["lift"]
            x = min(el / dur, 1.)
            q, qd, u, i = knot_ref(pl, "lift", pl.lift, L.smooth(x) if el >= 0 else 0., 6 * x * (1 - x) / dur)
            if FALL:
                q, qd, u = self.compose(*self.fall(), q, qd, u)
            if el >= dur + T["hold"]:
                self.switch("lower")
            return q, qd, u, ("lift", max(i, LIFT_GAIN_MIN), True)
        if self.phase == "lower":
            dur = T["lower"]
            x = min(el / dur, 1.)
            q, qd, u, i = knot_ref(pl, "lift", pl.lift, 1. - L.smooth(x), -6 * x * (1 - x) / dur)
            if FALL:
                q, qd, u = self.compose(*self.fall(), q, qd, u)
            single = x < SINGLE_UNTIL
            if self.adapted:
                q, qd, u, i = knot_ref(pl, "shift", self.back_knots, 1., 0.)
                single = False
            if x >= 1.:
                if self.lowered_t is None:
                    self.lowered_t = self.t
                if not self.right_contact():
                    q = self.pressed(q)
            if x >= .5 and self.right_contact():
                # touchdown: start loading the right cap at once by shifting back (no hold over the left cap)
                self.land_err = self.landing_error()
                self.gate_log = (round(float(self.caps[1]), 1), round(1000. * self.right_clear(), 2))
                self.switch("back")
                self.back_t0 = self.t
                self.back_s0 = self.fall() if FALL else (1., 0.)
            elif el >= dur + self.post:
                self.land_err = self.landing_error()
                self.switch("back")
            return q, qd, u, ("lift", i, True) if single else ("shift", len(pl.shift) - 1, False)
        # back: hold s=1, pressing the cap down, until the right cap carries load; then shift back
        knots = self.back_knots if self.adapted else pl.shift
        if self.back_t0 is None:
            if self.right_contact():
                self.back_t0 = self.t
                self.back_s0 = self.fall() if FALL else (1., 0.)
                self.gate_log = (round(float(self.caps[1]), 1), round(1000. * self.right_clear(), 2))
            else:
                q, qd, u, i = knot_ref(pl, "shift", knots, 1., 0.)
                return self.pressed(q), qd, u, ("shift", i, False)
        el = self.t - self.back_t0
        x0, v0 = self.back_s0
        lam = BACK_RATE
        e = np.exp(-lam * el)
        sb = (x0 + (v0 + lam * x0) * el) * e
        dsb = (v0 - lam * (v0 + lam * x0) * el) * e
        q, qd, u, i = knot_ref(pl, "shift", knots, float(np.clip(sb, 0., 1.)), dsb)
        if self.caps[1] < BACK_PRESS_N:
            q = self.pressed(q, BACK_PRESS_M)
        if el >= (STAGE1_BACK_S if self.stage < 2 else T["back"] + T["end"]):
            self.done_ok = True
        return q, qd, u, ("shift", i, False)

    def rotate(self, ref):
        """Rotate a reference (q, qdot, ctrl, key) by the frozen yaw psi about the left cap's vertical axis."""
        if self.psi == 0. or self.adapted:
            return ref
        q, qd, u, key = ref
        q, qd = q.copy(), qd.copy()
        c, Rz = self.pivot, self.Rz
        q[:2] = c + Rz[:2, :2] @ (q[:2] - c)
        quat = np.empty(4)
        mujoco.mju_mulQuat(quat, self.qz, q[3:7])
        q[3:7] = quat
        qd[:3] = Rz @ qd[:3]
        return q, qd, u, key

    def set_psi(self, psi):
        self.psi = float(psi)
        cz, sz = np.cos(psi), np.sin(psi)
        self.Rz = np.array([[cz, -sz, 0.], [sz, cz, 0.], [0., 0., 1.]])
        self.qz = np.array([np.cos(psi / 2), 0., 0., np.sin(psi / 2)])
        self.pivot = self.d.geom_xpos[self.f.tip[0], :2].copy() if psi != 0. else self.f.tip0[0, :2].copy()

    def local(self, v):
        """World-frame vector into the psi-aligned frame."""
        return self.Rz.T @ v if self.psi != 0. else v

    def errors(self, ref):
        q, qd, u, key = ref
        mujoco.mj_differentiatePos(self.m, self.err, 1., q, self.d.qpos)
        self.err -= self.e0
        verr = self.d.qvel - qd
        if self.psi != 0.:
            self.err[:3] = self.Rz.T @ self.err[:3]
            verr[:3] = self.Rz.T @ verr[:3]
        return self.err, verr

    def landing_error(self):
        c = self.pivot
        target = c + self.Rz[:2, :2] @ (self.f.tip0[1, :2] - c) if self.psi != 0. else self.f.tip0[1, :2]
        return float(np.linalg.norm(self.d.geom_xpos[self.f.tip[1], :2] - target))

    def adapt(self):
        """Snapshot the touchdown: re-solve the shift-back pose table for the actual cap positions (control only)."""
        f, d = self.f, self.d
        tip0 = f.tip0.copy()
        tips = d.geom_xpos[f.tip].copy()
        tips[:, 2] = tip0[:, 2]
        f.tip0 = tips
        try:
            com0 = self.com0 + .5 * ((tips[0, :2] - tip0[0, :2]) + (tips[1, :2] - tip0[1, :2]))
            cap = tips[0, :2]
            q, knots = d.qpos.copy(), []
            for s in np.linspace(1., 0., len(self.plan.shift)):
                q, _ = f.ik(q.copy(), com0 + s * (cap - com0), 0., iters=ADAPT_ITERS)
                st = f.statics(q, 286.5 + s * (30. - 286.5), True)
                knots.append(dict(q=q.copy(), u=f.ctrl(q, st["tau"]), tau=st["tau"], right_cap=True))
        finally:
            f.tip0 = tip0
        self.back_knots = knots[::-1]
        self.adapted = True

    def fall(self):
        """(s', ds') of the natural single-stance fall: delta(t) = delta_start cosh(w t) inside the left cap."""
        if self.unload_t is None:
            return self.s_lift, 0.
        tau = max(self.t - self.unload_t, 0.)
        d0 = max(1. - self.s_lift, 0.) * self.D
        delta = d0 * np.cosh(self.omega * tau)
        return max(1. - delta / self.D, .3), -d0 * self.omega * np.sinh(self.omega * tau) / self.D

    def compose(self, s, ds, q, qd, u):
        """Shift pose at s plus the offset of a lift-table pose from the s=1 pose."""
        pl = self.plan
        qs, qds, us, _ = knot_ref(pl, "shift", pl.shift, s, ds)
        top = pl.shift[-1]
        off = np.empty(self.m.nv)
        mujoco.mj_differentiatePos(self.m, off, 1., top["q"], q)
        mujoco.mj_integratePos(self.m, qs, off, 1.)
        return qs, qd + qds, us + (u - top["u"])

    def right_clear(self):
        return float(self.d.geom_xpos[self.f.tip[1], 2] - self.f.r)

    def right_contact(self):
        return self.caps[1] >= CONTACT_N or self.right_clear() <= CONTACT_CLEAR

    def pressed(self, q, depth=None):
        """q with the right cap pushed deeper along the lift direction (PRESS_M by default)."""
        q = q.copy()
        mujoco.mj_integratePos(self.m, q, self.lift_dir, -(PRESS_M if depth is None else depth))
        return q

    def tau_ff(self, key):
        name, i, _ = key
        return (self.plan.shift if name == "shift" else self.plan.lift)[i]["tau"]

    def switch(self, phase):
        if phase == "lower":                      # freeze the measured yaw for the replant and the shift back
            self.set_psi(self.yaw() - self.yaw0)
        if phase == "lift" and LIFT_REBASE and self.stage > 0:
            # the double-support loop drifts internally during the shift (pelvis twist/roll); take it as the new zero
            self.set_psi(self.yaw() - self.yaw0)
            if LIFT_REBASE >= 2:
                q, qd, u, key = self.cur
                e = np.empty(self.m.nv)
                mujoco.mj_differentiatePos(self.m, e, 1., q, self.d.qpos)
                self.e0[6:] = e[6:]
        self.phase, self.t_phase = phase, self.t
        self.blend_from, self.blend_left = self.K_last, BLEND_TICKS

    def gain(self, key):
        K = self.plan.gains[key]
        if self.blend_left > 0 and self.blend_from is not None:
            w = self.blend_left / (BLEND_TICKS + 1.)
            K = w * self.blend_from + (1. - w) * K
            self.blend_left -= 1
        return K

    # ---------- gym ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        m, d, pl = self.m, self.d, self.plan
        mujoco.mj_resetData(m, d)
        self.t, self.t_phase, self.shift_t0, self.s0, self.s = 0., 0., 0., 0., 0.
        self.unload_t, self.done_ok, self.land_err = None, False, None
        self.s_lift = 1.
        self.double, self.touched = True, False
        self.adapted, self.back_knots, self.touch_err = False, None, None
        self.lowered_t, self.back_t0, self.back_s0 = None, None, (1., 0.)
        self.cap_hist = []
        self.gate_log = None
        self.tipR_prev = None
        self.set_psi(0.)
        self.e0 = np.zeros(m.nv)
        self.K_last, self.blend_from, self.blend_left = None, None, 0
        self.post = self.T["post"] + .45          # settle after the replant before success
        self.T["settle"] = .3
        if self.stage == 0:
            k = pl.lift[1]
            self.s_lift = self.s_start0
            q0, _, u0 = self.compose(self.s_start0, 0., k["q"], np.zeros(m.nv), k["u"]) if FALL else (k["q"], None, k["u"])
            d.qpos[:], d.ctrl[:] = q0, u0
            self.phase, self.t_phase = "lift", -self.T["lift"] / (len(pl.lift) - 1)   # already 1 knot in
            self.unload_t = 0.
        else:
            start = 0. if (self.evaluation or rng.random() < .5) else float(rng.uniform(0., 2.))
            self.phase = "settle" if start == 0. else "shift"
            if start > 0.:
                self.shift_t0 = start
                s, _ = L.approach(start, L.SHIFT_RATE)
                q, _, u, _ = knot_ref(pl, "shift", pl.shift, s, 0.)
            else:
                q, u = pl.shift[0]["q"], pl.shift[0]["u"]
            d.qpos[:], d.ctrl[:] = q, u
        mujoco.mj_integratePos(m, d.qpos, rng.normal(0., .00015, m.nv), 1.)
        d.qvel[:] = rng.normal(0., .001, m.nv)
        mujoco.mj_forward(m, d)
        self.prev_a = np.zeros(m.nu)
        self.shoes, self.caps, _ = self.f.rig.loads()
        self.stats = dict(in_band=0, unloaded=0, max_yaw=0.)
        self.yaw0 = self.yaw()
        self.cur = self.rotate(self.reference())
        return self.obs(), {}

    def yaw(self):
        R = self.d.xmat[self.f.rider]
        return float(np.arctan2(R[3], R[0]))

    def com_state(self):
        d = self.d
        mujoco.mj_subtreeVel(self.m, d)
        com, vel = d.subtree_com[self.f.rider].copy(), d.subtree_linvel[self.f.rider].copy()
        cp = com[:2] + vel[:2] / np.sqrt(9.81 / max(com[2], .5))
        return com, vel, cp

    def obs(self):
        m, d = self.m, self.d
        err, verr = self.errors(self.cur)
        R = d.xmat[self.f.rider].reshape(3, 3)
        com, vel, cp = self.com_state()
        cap = d.geom_xpos[self.f.tip[0]]
        loc2 = lambda v: (self.Rz[:2, :2].T @ v) if self.psi != 0. else v
        onehot = np.zeros(len(PHASES))
        onehot[PHASES.index(self.phase)] = 1.
        clear = d.geom_xpos[self.f.tip[1], 2] - self.f.r
        return np.concatenate([
            err * 10., verr * .5, R[2], self.local(d.cvel[self.f.rider][:3]) * .5,
            loc2(com[:2] - cap[:2]) * 10., [com[2] - 1.2], self.local(vel) * 2., loc2(cp - cap[:2]) * 10.,
            np.r_[self.shoes, self.caps] / 400., onehot,
            [min(self.t - self.t_phase, 3.), float(self.double), self.s, clear * 50.], self.prev_a]).astype(np.float32)

    def step(self, action):
        m, d = self.m, self.d
        a = np.clip(np.asarray(action, dtype=float), -1., 1.)
        q, qd, u, key = self.cur
        K = self.gain(key)
        self.K_last = K
        self.double = not key[2]
        err, verr = self.errors(self.cur)
        fb = np.clip(K @ np.r_[err, verr], -.30, .30)
        ctrl = u - fb + self.scale * a
        if COMPLIANT_ARM and key[2]:
            # single stance: the right arm and wrist carry the pole as torque sources (target = measured angle +
            # planned torque / kp), so they do not fight the right leg through the rigid pole
            arm = self.arm
            ctrl[arm] = d.qpos[self.f.rig.qadr[arm]] + self.tau_ff(key)[arm] / self.f.kp[arm] + self.scale[arm] * a[arm]
        d.ctrl[:] = np.clip(ctrl, self.f.rig.lo, self.f.rig.hi)
        for _ in range(self.sub):
            mujoco.mj_step(m, d)
        self.t += L.TICK
        self.shoes, self.caps, _ = self.f.rig.loads()
        # reward
        com, vel, cp = self.com_state()
        single = self.phase in ("lift", "lower") and self.caps[1] < UNLOAD_N
        clear = d.geom_xpos[self.f.tip[1], 2] - self.f.r
        yaw = self.yaw() - self.yaw0
        yaw_rate = d.cvel[self.f.rider][2]
        tilt = float(np.degrees(np.arccos(np.clip(d.xmat[self.f.rider, 8], -1., 1.))))
        r = .5
        if single or self.phase in ("lift", "lower"):
            # keep the lifted pole over its spot and the right shoe seated: no counterweight swinging
            r -= min(self.landing_error() / self.land_w, 2.)
            if self.shoes[1] < 10.:
                r -= 1.
        if single:
            r -= min(np.linalg.norm(cp - d.geom_xpos[self.f.tip[0], :2]) / .05, 2.)
            self.stats["unloaded"] += 1
            if self.phase == "lift":
                r += np.exp(-((clear - CLEAR_TARGET) / CLEAR_WIDTH) ** 2)
                if SHOE_BAND[0] <= self.shoes[1] <= SHOE_BAND[1]:
                    r += 1.
                    self.stats["in_band"] += 1
        tipR = d.geom_xpos[self.f.tip[1], :2].copy()
        if self.phase == "lower" and not self.touched and self.caps[1] >= UNLOAD_N:
            self.touched = True
            speed = 0. if self.tipR_prev is None else float(np.linalg.norm(tipR - self.tipR_prev)) / L.TICK
            r -= min(speed / .2, 3.) + min(self.landing_error() / self.land_w, 3.)
            self.touch_err = self.landing_error()
            if ADAPT:
                self.adapt()
        self.tipR_prev = tipR
        if self.phase == "back" and self.back_t0 is not None:
            if self.caps[1] >= 50.:
                r += .5
            elif self.t - self.back_t0 > .3 and self.caps[1] < UNLOAD_N:
                r -= .5
            self.cap_hist.append(self.caps[1])
        r -= .25 * min((yaw / .1) ** 2, 4.) + .05 * min(yaw_rate ** 2, 10.)
        r -= .05 * float(np.mean((a - self.prev_a) ** 2))
        self.stats["max_yaw"] = max(self.stats["max_yaw"], abs(np.degrees(yaw)))
        self.prev_a = a
        fell = (not np.isfinite(d.qpos).all()) or tilt > 25. or d.qpos[2] < .8
        terminated = False
        if fell:
            r -= 20.
            terminated = True
        if not fell:
            self.cur = self.rotate(self.reference())
        success = False
        if self.done_ok and not fell:
            replanted = len(self.cap_hist) >= 17 and float(np.mean(self.cap_hist[-17:])) >= REPLANT_OK_N
            success = (self.stats["in_band"] * L.TICK >= .15 and replanted
                       and (self.land_err is None or self.land_err <= LAND_TOL))
            r += 20. if success else 0.
            terminated = True
        truncated = self.t > 12.
        if (not terminated and self.phase == "back" and self.back_t0 is None and self.lowered_t is not None
                and self.t - self.lowered_t > self.post + REPLANT_TIMEOUT):
            r -= 10.
            terminated = True
        info = dict(fell=fell, success=success, in_band_s=self.stats["in_band"] * L.TICK,
                    unloaded_s=self.stats["unloaded"] * L.TICK, max_yaw_deg=self.stats["max_yaw"], stage=self.stage,
                    land_err_mm=-1. if self.land_err is None else 1000. * self.land_err,
                    touch_err_mm=-1. if self.touch_err is None else 1000. * self.touch_err,
                    gate=self.gate_log, end_capR=float(np.mean(self.cap_hist[-17:])) if self.cap_hist else 0.)
        return self.obs(), float(r), terminated, truncated, info


if __name__ == "__main__":
    import sys
    if "--build" in sys.argv:
        print("cache", build_cache())
    env = V4LiftEnv(stage=int(sys.argv[-1]) if sys.argv[-1].isdigit() else 0, evaluation=True)
    for seed in range(3):
        obs, _ = env.reset(seed=seed)
        total, done = 0., False
        while not done:
            obs, r, te, tr, info = env.step(np.zeros(env.m.nu))
            total += r
            done = te or tr
        print("seed", seed, "return", round(total, 1), "t", round(env.t, 2), info)
