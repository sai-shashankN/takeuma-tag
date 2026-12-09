"""Transitions from the lift plan to the centered standing controller."""

import mujoco
import numpy as np

from standing_lqr import HOLD


def smoothstep(x):
    x = float(np.clip(x, 0., 1.))
    return x * x * (3. - 2. * x)


class LiftHandback:
    def __init__(self, rig, mode):
        self.rig, self.mode = rig, mode
        self.duration = .6 if mode == "state" else 1.
        self.period = HOLD * rig.model.opt.timestep
        self.q_delta = np.zeros(rig.model.nv)
        self.error = np.zeros(rig.model.nv)
        self.q_last, self.v_last, self.previous_last = rig.plan["xs"][-1]
        self.gain = rig.plan["gains"][-1]
        scratch = mujoco.MjData(rig.model)
        scratch.qpos[:] = self.q_last
        mujoco.mj_kinematics(rig.model, scratch)
        self.nominal_support = scratch.geom_xpos[rig.tips, :2].mean(axis=0)
        self.reset()

    def reset(self):
        self.start_time = None

    def track_memory(self, pose_error):
        """Keep the standing estimator and pitch/roll integral live while the plan owns control."""
        rig = self.rig
        if rig.velocity_filter:
            weight = self.period / (self.period + rig.velocity_filter)
            rig.filtered += weight * (rig.data.qvel - rig.filtered)
        if rig.k_gain[0].shape[1] > 2 * rig.model.nv:
            rig.integral += self.period * pose_error[3:5]

    def start(self, previous):
        rig = self.rig
        m, d = rig.model, rig.data
        self.start_time = float(d.time)
        self.q_start = d.qpos.copy() if self.mode == "state" else self.q_last.copy()
        self.support_start = (d.geom_xpos[rig.tips, :2].mean(axis=0)
                              if self.mode == "state" else self.nominal_support)
        mujoco.mj_differentiatePos(m, self.q_delta, 1., self.q_start, rig.k_q[0])
        if self.mode == "state":
            v = d.qvel
            if rig.velocity_filter:
                weight = self.period / (self.period + rig.velocity_filter)
                v = rig.filtered + weight * (d.qvel - rig.filtered)
            state = np.r_[np.zeros(m.nv), v]
            if rig.k_gain[0].shape[1] > state.size:
                state = np.r_[state, rig.integral]
            correction = -rig.k_gain[0] @ state
            limit = rig.limit
        else:
            correction = self.tvlqr_correction(0., self.q_start, previous)
            limit = rig.cap
        # Choose the feedforward intercept so the first applied command equals the last plan command.
        self.u_start = previous - np.clip(correction, -limit, limit)

    def progress(self, time):
        return smoothstep((time - self.start_time) / self.duration)

    def setpoint(self, time):
        rig = self.rig
        fraction = self.progress(time)
        q_goal = self.q_start.copy()
        mujoco.mj_integratePos(rig.model, q_goal, self.q_delta, fraction)
        u_goal = (1. - fraction) * self.u_start + fraction * rig.k_u[0]
        support = (1. - fraction) * self.support_start + fraction * rig.support0
        return q_goal, u_goal, support

    def tvlqr_correction(self, fraction, q_goal, previous):
        rig = self.rig
        mujoco.mj_differentiatePos(rig.model, self.error, 1., q_goal, rig.data.qpos)
        v_goal = (1. - fraction) * self.v_last
        prev_goal = (1. - fraction) * self.previous_last + fraction * rig.k_u[0]
        return self.gain @ np.r_[self.error, rig.data.qvel - v_goal, previous - prev_goal]

    def blend_tvlqr(self, previous):
        rig = self.rig
        d, m = rig.data, rig.model
        elapsed = d.time - self.start_time
        if elapsed >= self.duration:
            return
        fraction = self.progress(d.time)
        q, u, support = self.setpoint(d.time)
        xy_shift = fraction * (d.geom_xpos[rig.tips, :2].mean(axis=0) - support)
        for address in rig.free:
            q[address:address + 2] += xy_shift
        correction = self.tvlqr_correction(fraction, q, previous)
        tvlqr = np.clip(u + np.clip(correction, -rig.cap, rig.cap), *m.actuator_ctrlrange.T)
        # Standing runs in the background; release the terminal gain over the last quarter-second.
        mix = smoothstep((elapsed - (self.duration - .25)) / .25)
        standing = d.ctrl.copy()
        d.ctrl[:] = (1. - mix) * tvlqr + mix * standing
