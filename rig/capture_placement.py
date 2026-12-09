"""Capture-point correction for the right stilt's nominal swing."""

import mujoco
import numpy as np
from contact_geometry import cap_floor_clearance


ACTUATORS = ("right_hip_pitch", "right_hip_roll", "right_knee",
             "right_shoulder_pitch", "right_shoulder_roll", "right_elbow")
OMEGA = 2.75
JOINT_CAP = .18
DAMPING = .008
FD_RAD = .0005


def smoothstep(value):
    value = np.clip(value, 0., 1.)
    return float(value * value * (3. - 2. * value))


class CapturePlacement:
    def __init__(self, rig, plan, hold, gain, limit_m, lead_ticks, record=True):
        self.rig, self.plan, self.hold = rig, plan, hold
        self.gain, self.limit_m = gain, limit_m
        self.indices = [rig.model.actuator(name).id for name in ACTUATORS]
        self.tip = rig.tips[1]
        self.scratch = mujoco.MjData(rig.model)
        self.jac_com = np.zeros((3, rig.model.nv))
        self.jac_tip = np.zeros_like(self.jac_com)
        self.wrench = np.zeros(6)
        self.record = record
        self.local = {}
        self.prepare(lead_ticks)
        self.reset()

    def reset(self):
        self.has_flown = False
        self.landed = False
        self.trace = []
        self.active_ticks = set()

    def geometry(self, qpos, qvel):
        m, d = self.rig.model, self.scratch
        d.qpos[:] = qpos
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_jacSubtreeCom(m, d, self.jac_com, 0)
        capture = d.subtree_com[0, :2] + (self.jac_com[:2] @ qvel) / OMEGA
        return capture, d.geom_xpos[self.tip].copy()

    def prepare(self, lead_ticks):
        states = self.plan["xs"]
        dt = self.hold * self.rig.model.opt.timestep
        references, clearances = [], []
        for q, v, _ in states:
            references.append(self.geometry(q, v))
            clearances.append(cap_floor_clearance(self.rig.model, self.scratch, self.tip, self.rig.floor))
        threshold = max(clearances[0] + .002, 0.) + .0002
        airborne = [k for k, gap in enumerate(clearances) if gap > threshold]
        if not airborne:
            raise ValueError("The capture-placement plan has no nominal right-tip flight")
        self.lift_tick = airborne[0]
        self.land_tick = next((k for k in range(self.lift_tick + 1, len(states))
                               if clearances[k] <= threshold), len(states) - 1)
        self.first_tick = max(0, self.lift_tick - lead_ticks)
        for k in range(self.first_tick, self.land_tick):
            look = min(3, self.land_tick - k)
            jac = self.sensitivity(k, look, dt)
            # Include the vertical row with no requested vertical offset to protect tip clearance.
            inverse = np.linalg.solve(jac @ jac.T + DAMPING ** 2 * np.eye(3), jac).T
            enter = smoothstep((k - self.first_tick + 1) / 3.)
            exit_ = smoothstep((self.land_tick - k) / 3.)
            self.local[k] = (references[k], jac, inverse, enter * exit_)

    def sensitivity(self, tick, look, dt):
        m, d = self.rig.model, self.scratch
        q, v, _ = self.plan["xs"][tick]
        tape = self.plan["us"]
        lo, hi = m.actuator_ctrlrange.T

        def tip_after(actuator, delta):
            mujoco.mj_resetData(m, d)
            d.qpos[:], d.qvel[:] = q, v
            d.time = self.plan["start"] + tick * dt
            d.ctrl[:] = tape[tick]
            mujoco.mj_forward(m, d)
            for k in range(tick, tick + look):
                d.ctrl[:] = tape[k]
                d.ctrl[actuator] = np.clip(tape[k][actuator] + delta, lo[actuator], hi[actuator])
                for _ in range(self.hold):
                    mujoco.mj_step(m, d)
            mujoco.mj_kinematics(m, d)
            return d.geom_xpos[self.tip].copy()

        return np.column_stack([(tip_after(i, FD_RAD) - tip_after(i, -FD_RAD)) / (2. * FD_RAD)
                                for i in self.indices])

    def tip_load(self, data):
        load = 0.
        for i, contact in enumerate(data.contact):
            a, b = contact.geom1, contact.geom2
            if (a, b) not in ((self.tip, self.rig.floor), (self.rig.floor, self.tip)):
                continue
            mujoco.mj_contactForce(self.rig.model, data, i, self.wrench)
            if self.wrench[0] >= 1.:
                load += abs(float(self.wrench[:3] @ contact.frame.reshape(3, 3)[:, 2]))
        return load

    def placement_error(self, tick, q, v):
        (nominal_capture, nominal_tip), _, _, _ = self.local[tick]
        capture, tip = self.geometry(q, v)
        capture_error = capture - nominal_capture
        desired = self.gain * capture_error
        size = np.linalg.norm(desired)
        bounded = desired * min(1., self.limit_m / size) if size else desired
        return bounded, capture_error, tip[:2] - nominal_tip[:2]

    def correct(self, tick, command, data=None):
        if tick >= self.land_tick or self.landed:
            return command
        m = self.rig.model
        if data is None:
            data = self.rig.data
        if tick < self.first_tick:
            return command
        load = self.tip_load(data)
        if load < 1.:
            self.has_flown = True
        elif self.has_flown:
            self.landed = True
            return command
        if not self.has_flown and self.first_tick == self.lift_tick:
            return command
        _, jac, inverse, blend = self.local[tick]
        desired, capture_error, tip_offset = self.placement_error(tick, data.qpos, data.qvel)
        error = np.r_[desired - tip_offset, 0.]
        offset = blend * (inverse @ error)
        bounded = np.clip(offset, -JOINT_CAP, JOINT_CAP)
        lo, hi = m.actuator_ctrlrange.T
        output = command.copy()
        indices = self.indices
        # Measure effective placement authority after the existing actuator ranges are applied.
        base = np.clip(command[indices], lo[indices], hi[indices])
        output[indices] = np.clip(base + bounded, lo[indices], hi[indices])
        self.active_ticks.add(tick)
        if self.record:
            applied = output[indices] - base
            self.trace.append({
                "tick": tick, "blend": blend, "tip_load_n": load,
                "capture_error_mm": (capture_error * 1000.).tolist(),
                "target_mm": (desired * 1000.).tolist(), "tip_offset_mm": (tip_offset * 1000.).tolist(),
                "predicted_change_mm": (jac @ applied * 1000.).tolist(),
                "requested_joint_rad": offset.tolist(), "applied_joint_rad": applied.tolist(),
                "joint_cap_hits": int(np.count_nonzero(np.abs(offset) > JOINT_CAP)),
                "actuator_range_hits": int(np.count_nonzero(np.abs(bounded - applied) > 1e-9)),
            })
        return output

    def derivative(self, tick, q, v):
        """Local state derivative of the placement command with the contact phase fixed."""
        desired, capture_error, tip_offset = self.placement_error(tick, q, v)
        m = self.rig.model
        mujoco.mj_jacGeom(m, self.scratch, self.jac_tip, None, self.tip)
        raw = capture_error * self.gain
        size = np.linalg.norm(raw)
        ddesired = self.gain * np.eye(2)
        if size > self.limit_m:
            direction = raw / size
            ddesired *= self.limit_m / size
            ddesired = ddesired @ (np.eye(2) - np.outer(direction, direction))
        _, _, inverse, blend = self.local[tick]
        mapping = blend * inverse[:, :2]
        unclipped = mapping @ (desired - tip_offset)
        mapping[np.abs(unclipped) >= JOINT_CAP] = 0.
        # Freeze the CoM Jacobian within a linearization, as in a task-space velocity servo.
        dposition = ddesired @ self.jac_com[:2]
        return np.c_[mapping @ (dposition - self.jac_tip[:2]), mapping @ dposition / OMEGA]
