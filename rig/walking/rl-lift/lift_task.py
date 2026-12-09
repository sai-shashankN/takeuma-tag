"""One right-pole lift and replant on the approved v3.3 rig."""

from copy import copy
import json
from pathlib import Path

import mujoco
import numpy as np

from contact_geometry import cap_floor_clearance
from lift_search import D0, NAMES, bump, context, pull_level
from seed_run import HOLD, fall


BASELINE = D0 / "lift-v3.3/cma-3.json"



import os as _os
# Diagnostic only (default 1 = unchanged): LIFT_LQR_ALPHA scales the periodic LQR feedback inside the lift window.
LQR_ALPHA = float(_os.environ.get("LIFT_LQR_ALPHA", "1"))
LQR_SCOPE = _os.environ.get("LIFT_LQR_SCOPE", "window")
RES_SCALE = float(_os.environ.get("LIFT_RES_SCALE", "1"))          # diagnostic: scale the policy residual
RES_ZERO_HOLD = _os.environ.get("LIFT_RES_ZERO_HOLD") == "1"       # diagnostic: no residual during the hold   # "window" (whole lift window) or "hold" (hold phase only)

class LiftTask:
    """Normalized residual commands. Zero reproduces the CMA-3 controller."""

    def __init__(self):
        self.ctx = context()
        self.rig = copy(self.ctx["rig"])
        self.m = self.rig.model
        self.d = self.rig.data = mujoco.MjData(self.m)
        self.rig.wrench = np.zeros(6)
        self.orbit = {key: self.ctx["z"][key] for key in ("qpos", "qvel", "ctrl", "warm", "gain")}
        self.period = HOLD * self.m.opt.timestep
        self.peak = round(1. / self.period)
        self.jitter_ticks = round(.1 / self.period)
        self.need = int(np.ceil(.3 / self.period - 1e-9))
        self.settle_ticks = int(np.ceil(.18 / self.period))
        best = json.loads(BASELINE.read_text(encoding="utf-8"))["best_x"]
        self.baseline = np.array([best[k] for k in NAMES])
        self.pull_start = self.baseline[4]
        self.window = .6
        self.recovery = 1.5
        self.delay = .15
        self.action_shape = (self.m.nu + 2,)
        # Tangent pose, velocity, phase, four contact forces, CoP, time, streak,
        # previous effective action and the pull/height filter's internal state.
        self.observation_shape = (2 * self.m.nv + 9 + self.m.nu + 4,)
        self.err = np.zeros(self.m.nv)
        self.jac = np.zeros((3, self.m.nv))
        self.wrench = np.zeros(6)
        self.weights = np.asarray([80., .025])
        self.build_shift_table()

    def build_shift_table(self):
        self.shift_table = {}
        shift, lead, duration, _, pull_lead, hold, release, foreaft, _ = self.baseline
        for offset in range(-self.peak - self.jitter_ticks - 1, round(3. / self.period)):
            t = (offset + self.peak) * self.period
            b = bump(t, 1. + lead, duration)
            lateral = shift / 1000. * b
            lateral_v = (shift / 1000. * bump(t + .001, 1. + lead, duration) - lateral) / .001
            dq = self.rig.dq_at(lateral)
            slope = (self.rig.dq_at(lateral + .0001) - self.rig.dq_at(lateral - .0001)) / .0002
            dq[0] += foreaft / 1000. * b
            lvl = pull_level(t, 1. + pull_lead, self.delay, hold, release)
            lvl_v = pull_level(t + .001, 1. + pull_lead, self.delay, hold, release) - lvl
            self.shift_table[offset] = dq, lateral_v * slope, lvl, lvl_v

    def reset(self, rng, options=None):
        self.hold_lqr_ramp = 0.
        options = options or {}
        jitter = (int(rng.integers(-self.jitter_ticks, self.jitter_ticks + 1))
                  if options.get("randomize", True) else 0)
        self.peak_tick = self.peak + jitter
        self.k = 0
        self.end_tick = round((1. + jitter * self.period + self.pull_start + self.window + self.recovery)
                              / self.period)
        i = self.orbit_index
        d, m = self.d, self.m
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.ctrl[:] = (self.orbit[key][i] for key in ("qpos", "qvel", "ctrl"))
        d.qacc_warmstart[:] = self.orbit["warm"][i]
        if options.get("randomize", True):
            mujoco.mj_integratePos(m, d.qpos, rng.normal(0., .00015, m.nv), 1.)
            d.qvel[:] += rng.normal(0., .001, m.nv)
        mujoco.mj_forward(m, d)
        self.streak = self.longest = self.replanted = 0
        self.previous = np.zeros(self.action_shape)
        self.filtered = np.zeros(2)
        self.previous_height_delta = 0.
        self.caps, self.shoes, self.cop, self.shoe_xy = self.contacts()
        return self.observation(), {}

    @property
    def orbit_index(self):
        return (self.ctx["peak"] + self.k - self.peak_tick) % self.ctx["L"]

    def contacts(self):
        m, d, r = self.m, self.d, self.rig
        caps, shoes = np.zeros(2), np.zeros(2)
        weighted_x = 0.
        pad = r.pads[0]
        frame = d.geom_xmat[pad].reshape(3, 3)
        normal = frame[:, 2]
        top = d.geom_xpos[pad] + normal * m.geom_size[pad, 2]
        pole = d.qpos[r.poles[0]:r.poles[0] + 3]
        axis = d.xmat[m.geom_bodyid[pad]].reshape(3, 3)[:, 2]
        at_top = pole + axis * ((top - pole) @ normal / max(axis @ normal, .1))
        for j, con in enumerate(d.contact):
            a, b = con.geom1, con.geom2
            if r.floor in (a, b):
                other = b if a == r.floor else a
                if other in r.tips:
                    mujoco.mj_contactForce(m, d, j, self.wrench)
                    caps[r.tips.index(other)] += self.wrench[0]
            else:
                for side, (shoe, block) in enumerate(zip(r.shoes, r.pads)):
                    if (a, b) not in ((shoe, block), (block, shoe)):
                        continue
                    mujoco.mj_contactForce(m, d, j, self.wrench)
                    load = self.wrench[0]
                    shoes[side] += load
                    if side == 0:
                        weighted_x += load * ((at_top - con.pos) @ frame[:, 0])
        shoe_xy = np.array([(d.geom_xmat[block].reshape(3, 3).T @
                             (d.geom_xpos[shoe] - d.geom_xpos[block]))[:2]
                            for shoe, block in zip(r.shoes, r.pads)])
        return caps, shoes, weighted_x / max(shoes[0], 1.), shoe_xy

    def observation(self):
        i = self.orbit_index
        phase = 2. * np.pi * i / self.ctx["L"]
        mujoco.mj_differentiatePos(self.m, self.err, 1., self.orbit["qpos"][i], self.d.qpos)
        obs = np.r_[self.err * 10., self.d.qvel - self.orbit["qvel"][i],
                    np.sin(phase), np.cos(phase), self.caps / 330., self.shoes / 330.,
                    self.cop * 10., self.k / self.end_tick, min(1., self.streak / self.need),
                    self.previous, self.filtered]
        return np.clip(obs, -20., 20.).astype(np.float32)

    def commands(self, a, window_t, level, rate):
        envelope = np.clip(min(window_t / .12, (self.window - window_t) / .12), 0., 1.)
        baseline = level * self.baseline[[3, 8]] * [1., .001]
        self.filtered += self.period / (.04 + self.period) * (a[-2:] - self.filtered)
        # Signed interpolation gives the learner the full physical range, while 0 keeps the script.
        delta = envelope * self.filtered * np.where(self.filtered >= 0., self.weights - baseline, baseline)
        force, height = baseline + delta
        height_v = (self.baseline[8] / 1000. * rate / .001
                    + (delta[1] - self.previous_height_delta) / self.period)
        self.previous_height_delta = delta[1]
        residual = envelope * a[:self.m.nu]
        return force, height, height_v, .15 * residual, np.r_[residual, delta / self.weights]

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1., 1.)
        m, d, i, ctx = self.m, self.d, self.orbit_index, self.ctx
        offset = self.k - self.peak_tick
        window_t = (offset + self.peak) * self.period - (1. + self.pull_start)
        lifting = 0. <= window_t < self.window
        dq_base, dv_base, level, rate = self.shift_table[offset]
        dq_base, dv_base = self.shift_reference(dq_base, dv_base)
        force, height, height_v, residual, current = self.commands(a, window_t, level, rate)
        dq = dq_base + height * ctx["lift"]
        q_ref = self.orbit["qpos"][i].copy()
        mujoco.mj_integratePos(m, q_ref, dq, 1.)
        v_ref = self.orbit["qvel"][i] + dv_base + height_v * ctx["lift"]
        u_ref = self.orbit["ctrl"][i] + dq[6:22]
        self.adjust_reference(offset, q_ref, v_ref, u_ref)
        if force > 0.:
            mujoco.mj_jacSite(m, d, self.jac, None, ctx["palm"])
            arm = ctx["arm"]
            u_ref[arm] += force * self.jac[2, ctx["dofs"][arm]] / ctx["kp"][arm]
        mujoco.mj_differentiatePos(m, self.err, 1., q_ref, d.qpos)
        alpha = 1.
        if LQR_ALPHA < 1. and LQR_SCOPE == "hold":   # diagnostic: only while the cap is held up, 3-tick ramp
            self.hold_lqr_ramp = min(1., getattr(self, "hold_lqr_ramp", 0.) + 1. / 3.)                 if getattr(self, "phase", None) == "hold" else max(0., getattr(self, "hold_lqr_ramp", 0.) - 1. / 3.)
            alpha = 1. - (1. - LQR_ALPHA) * self.hold_lqr_ramp
        elif LQR_ALPHA < 1. and lifting:      # diagnostic: scale the LQR feedback down inside the lift window
            ramp = np.clip(min(window_t / .12, (self.window - window_t) / .12), 0., 1.)
            alpha = 1. - (1. - LQR_ALPHA) * ramp
        base = u_ref + alpha * np.clip(-self.orbit["gain"][i] @ np.r_[self.err, d.qvel - v_ref], -.3, .3)
        residual = residual * RES_SCALE                     # diagnostic, default 1
        if RES_ZERO_HOLD and getattr(self, "phase", None) == "hold":
            residual = 0. * residual
        d.ctrl[:] = np.clip(base + residual, *m.actuator_ctrlrange.T)
        for _ in range(HOLD):
            mujoco.mj_step(m, d)
        self.k += 1
        self.caps, self.shoes, self.cop, xy = self.contacts()
        slip = float(np.linalg.norm(xy - self.shoe_xy, axis=1).max())
        self.shoe_xy = xy
        fell = bool(fall(self.rig))
        good = (lifting and self.hold_eligible() and self.caps[1] < 5.
                and 20. <= self.shoes[1] <= 40. and not fell)
        self.streak = self.streak + 1 if good else 0
        self.longest = max(self.longest, self.streak)
        settled = (window_t >= self.window and min(self.caps) > 20. and min(self.shoes) > 1.
                   and d.xmat[self.rig.body, 8] > np.cos(np.deg2rad(12.))
                   and np.linalg.norm(d.qvel[3:6]) < 1.)
        self.replanted = self.replanted + 1 if settled else 0
        done = self.k >= self.end_tick
        replant = done and not fell and self.replanted >= self.settle_ticks
        reward, extra = self.score(window_t, current, force, slip, good, fell, replant)
        self.previous = current
        info = {"right_cap_N": float(self.caps[1]), "right_shoe_N": float(self.shoes[1]),
                "stance_cop_mm": float(self.cop * 1000.),
                "clearance_mm": 1000. * cap_floor_clearance(m, d, self.rig.tips[1], self.rig.floor),
                "lift_window": bool(lifting), "unloaded_seated_s": self.longest * self.period,
                "replanted": bool(replant), "fell": fell,
                "is_success": bool(replant and self.longest >= self.need), **extra}
        return self.observation(), float(reward), bool(fell or done), False, info

    def hold_eligible(self):
        return True

    def shift_reference(self, dq, dv):
        return dq, dv

    def adjust_reference(self, offset, q_ref, v_ref, u_ref):
        pass

    def score(self, window_t, current, force, slip, good, fell, replant):
        reward = -.02 * np.mean(current ** 2) - .03 * np.mean((current - self.previous) ** 2)
        if 0. <= window_t < self.window:
            # Dense terms expose progress before the first sparse, clean unloading tick.
            reward += .12 * np.exp(-self.caps[1] / 60.)
            reward -= .25 * max(0., (20. - self.shoes[1]) / 20.)
            reward -= .08 * min(2., max(0., (self.shoes[1] - 40.) / 60.))
            reward -= .08 * min(3., abs(self.cop - np.clip(self.cop, .115, .145)) / .03)
            reward += float(good) + (6. if self.streak == self.need else 0.)
        reward -= .08 * min(3., slip / .001)
        reward += (4. if replant else 0.) - (15. if fell else 0.)
        return reward, {}
