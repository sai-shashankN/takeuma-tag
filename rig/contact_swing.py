"""Project swing targets toward compatible shoe, peg, and support-tip positions."""

import mujoco
import numpy as np

from probe import smoothstep
from third_step import SwingMotion
from walk_handoff import capture_point


CONTACT_NAMES = ("projection_gain", "arm_share", "sole_gain", "support_anchor",
                 "initial_bias", "compression", "late_engagement", "terminal_bias",
                 "advance_arm", "advance_hip", "advance_timing", "sole_clearance",
                 "projection_limit", "alignment_brake")
CONTACT_CENTER = np.array([.74, .55, .14, .36, .64, .008, .22, .38, 0., 0., 0., .028, .56, .15])
CONTACT_SPAN = np.array([.72, .37, .14, .35, .56, .007, .22, .36, .36, .32, .35, .032, .25, .15])
PATH_CENTER = np.array([.58, .175, .32, .074, .53, .90, 0., 0., 0.])
PATH_SPAN = np.array([.54, .101, .34, .054, .30, .38, .37, .35, .31])
RESEAT_CENTER = np.r_[PATH_CENTER, .70, .95, .064, .060]
RESEAT_SPAN = np.r_[PATH_SPAN, .68, .34, .043, .034]
SUPPORT_CENTER = np.r_[RESEAT_CENTER, .05, .10, 0., .35]
SUPPORT_SPAN = np.r_[RESEAT_SPAN, .25, .30, .25, .29]


def tip_path_parameters(values):
    values = np.asarray(values, dtype=float)
    if values.shape == (6,):
        values = np.r_[values, 0., 0., 0.]
    if (values.shape not in (PATH_CENTER.shape, RESEAT_CENTER.shape, SUPPORT_CENTER.shape)
            or not np.isfinite(values).all() or values[5] <= 0):
        raise ValueError("Invalid swing-tip path settings")
    return values


def contact_parameters(values):
    values = np.asarray(values, dtype=float)
    if values.shape == (8,):
        values = np.r_[values, 0., 0., 0.]
    if values.shape == (11,):
        values = np.r_[values, 0., .42, 0.]
    if values.shape != CONTACT_CENTER.shape or not np.isfinite(values).all():
        raise ValueError("Invalid contact projection settings")
    return values


class ContactSwing(SwingMotion):
    """Use coupled arm and leg Jacobians with the normal bounded motor targets."""

    def __init__(self, chain, tuning, swing, contact, tip_path=None):
        super().__init__(chain, tuning, swing=swing)
        self.contact = contact_parameters(contact)
        self.tip_path = None if tip_path is None else tip_path_parameters(tip_path)
        self.geometry = mujoco.MjData(self.model)
        self.qindex = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]
        self.arm_axes = np.stack([self.robot.ids[name] for name in (
            "shoulder_pitch", "shoulder_roll", "elbow", "wrist_pitch", "wrist_roll",
        )]).T
        self.axes = np.hstack((self.leg_axes, self.arm_axes))
        self.shoe_position = np.zeros((3, self.model.nv))
        self.peg_position = np.zeros_like(self.shoe_position)
        self.shoe_rotation = np.zeros_like(self.shoe_position)
        self.peg_rotation = np.zeros_like(self.shoe_position)
        self.tip_position = np.zeros_like(self.shoe_position)
        self.rotation_axes = np.array([0, 1])
        self.support_tip = self.robot.tip_ids[self.support]
        self.swing_tip = self.robot.tip_ids[self.swing]

    def walk(self, values, horizon, observer=None, pulse=None):
        mujoco.mj_forward(self.model, self.data)
        self.anchor = self.data.geom_xpos[self.support_tip].copy()
        self.swing_origin = self.data.geom_xpos[self.swing_tip].copy()
        self.reseat_since = None
        self.reseat_direction = 0.
        self.support_action = np.zeros(2)
        self.projection = np.zeros(self.model.nu)
        row = super().walk(values, horizon, observer, pulse)
        data = self.data
        shoe, peg = self.shoe_ids[self.swing], self.peg_ids[self.swing]
        peg_frame = data.geom_xmat[peg].reshape(3, 3)
        aligned = peg_frame.T @ (data.geom_xpos[shoe] - data.geom_xpos[peg])
        row["swing_shoe_alignment_m"] = round(float(np.linalg.norm(aligned - [0., 0., .030])), 4)
        return row

    def targets(self, base, elapsed, values):
        super().targets(base, elapsed, values)
        arm, hip, timing = self.contact[8:11]
        brake = self.contact[13]
        reach = smoothstep((elapsed - 1.06 - timing) / .55)
        ids, ctrl = self.robot.ids, self.data.ctrl
        if brake:
            peg = self.peg_ids[self.swing]
            shoe = self.shoe_ids[self.swing]
            delta = self.data.geom_xpos[shoe] - self.data.geom_xpos[peg]
            behind = -delta @ self.data.geom_xmat[peg].reshape(3, 3)[:, 0]
            correction = brake * max(0., min(1., behind / .085))
            arm -= correction
            hip += .56 * correction
        ctrl[ids["shoulder_pitch"][self.swing]] += reach * arm
        ctrl[ids["wrist_pitch"][self.swing]] -= .85 * reach * arm
        ctrl[ids["hip_pitch"][self.swing]] += reach * hip
        ctrl[ids["ankle_pitch"][self.swing]] -= reach * hip
        if self.tip_path is not None:
            pitch, roll, arm_roll = self.tip_path[6:9]
            onset = self.tip_path[4]
            load = smoothstep(elapsed / .16) * (1 - smoothstep((elapsed - onset - .28) / .34))
            ctrl[ids["hip_pitch"][self.support]] += load * pitch
            ctrl[ids["ankle_pitch"][self.support]] -= load * pitch
            ctrl[ids["hip_roll"][self.support]] += load * roll
            ctrl[ids["ankle_roll"][self.support]] -= load * roll
            ctrl[ids["shoulder_roll"][self.support]] += load * arm_roll
            ctrl[ids["wrist_roll"][self.support]] -= load * arm_roll
        np.clip(ctrl, self.robot.low, self.robot.high, out=ctrl)

    def landing_control(self, elapsed, values):
        super().landing_control(elapsed, values)
        self.project_targets(elapsed, values[0])
        if self.tip_path is not None and len(self.tip_path) == len(SUPPORT_CENTER):
            self.support_feedback(elapsed)

    def support_feedback(self, elapsed):
        pitch, roll, arm, onset = self.tip_path[13:]
        data, robot = self.data, self.robot
        dt = max(1, round(.020 / self.dt))
        if round(elapsed / self.dt) % dt == 0:
            error, velocity = capture_point(self.chain)
            tips, pegs, _ = robot.probe.contacts()
            side = ("left", "right")[self.swing]
            if tips[side] < 10 or pegs[side] < 10:
                com = data.subtree_com[robot.rider]
                projection = com[:2] + velocity * np.sqrt(max(.4, com[2]) / 9.81)
                error = projection - data.geom_xpos[self.support_tip, :2]
            frame = data.xmat[robot.rider].reshape(3, 3)
            yaw = np.arctan2(frame[1, 0], frame[0, 0])
            to_local = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
            self.support_action = np.tanh((to_local @ error) / [.13, .14])
        x, y = self.support_action * smoothstep((elapsed - onset) / .31)
        ids, ctrl = robot.ids, data.ctrl
        ctrl[ids["hip_pitch"][self.support]] += pitch * x
        ctrl[ids["ankle_pitch"][self.support]] -= pitch * x
        ctrl[ids["hip_roll"][self.support]] += roll * y
        ctrl[ids["ankle_roll"][self.support]] -= roll * y
        ctrl[ids["shoulder_roll"][self.support]] += arm * y
        ctrl[ids["wrist_roll"][self.support]] -= arm * y
        np.clip(ctrl, robot.low, robot.high, out=ctrl)

    def project_targets(self, elapsed, plant_time):
        gain, share, sole, anchor, initial, compression, engage, terminal = self.contact[:8]
        clearance, limit, _ = self.contact[11:]
        data, geometry = self.data, self.geometry
        interval = max(1, round(.020 / self.dt))
        if round(elapsed / self.dt) % interval == 0:
            geometry.qpos[:] = data.qpos
            mix = .55
            geometry.qpos[self.qindex] = (1 - mix) * data.qpos[self.qindex] + mix * data.ctrl
            mujoco.mj_kinematics(self.model, geometry)
            mujoco.mj_comPos(self.model, geometry)
            after = smoothstep((elapsed - engage) / .32)
            loaded = smoothstep((elapsed - plant_time + .20) / .40)
            self.projection.fill(0.)
            for side, (shoe, peg, motors) in enumerate(zip(self.shoe_ids, self.peg_ids, self.axes)):
                side_gain = gain
                peg_frame = geometry.geom_xmat[peg].reshape(3, 3)
                shoe_frame = geometry.geom_xmat[shoe].reshape(3, 3)
                local = np.clip(self.shoe_offset[side], [-.045, -.029, .023], [.045, .029, .041])
                local[:2] *= initial * (1 - terminal * loaded)
                local[2] -= compression * (1 if side == self.support else loaded)
                if side == self.swing:
                    flight = smoothstep((elapsed - .45) / .30) * (1 - smoothstep((elapsed - 1.16) / .52))
                    local[2] += clearance * flight
                    if self.tip_path is not None and len(self.tip_path) >= len(RESEAT_CENTER):
                        local, boost = self.reseat_target(local, shoe, peg, elapsed)
                        side_gain += boost
                target = geometry.geom_xpos[peg] + peg_frame @ local
                body = self.model.geom_bodyid[peg]
                mujoco.mj_jacGeom(self.model, geometry, self.shoe_position, self.shoe_rotation, shoe)
                mujoco.mj_jac(self.model, geometry, self.peg_position, self.peg_rotation, target, body)
                axes = self.dofs[motors]
                position = (self.shoe_position - self.peg_position)[:, axes]
                error = target - geometry.geom_xpos[shoe]
                rotation = (self.shoe_rotation - self.peg_rotation)[self.rotation_axes][:, axes]
                aim = np.cross(shoe_frame[:, 2], peg_frame[:, 2])[self.rotation_axes]
                jacobian = np.vstack((position, sole * rotation))
                error = np.r_[error, sole * aim]
                if side == self.support and anchor > .0:
                    mujoco.mj_jacGeom(self.model, geometry, self.tip_position, None, self.support_tip)
                    tip_error = self.anchor - geometry.geom_xpos[self.support_tip]
                    tip_error[2] -= .004
                    jacobian = np.vstack((jacobian, anchor * self.tip_position[:, axes]))
                    error = np.r_[error, anchor * tip_error]
                elif side == self.swing and self.tip_path is not None:
                    weight, stride, inward, height, onset, length = self.tip_path[:6]
                    progress = smoothstep((elapsed - onset) / length)
                    target_tip = self.swing_origin.copy()
                    target_tip[0] += stride * progress
                    target_tip[1] += inward * (self.anchor[1] - self.swing_origin[1]) * progress
                    target_tip[2] += (.014 - self.swing_origin[2]) * progress + 4 * height * progress * (1 - progress)
                    mujoco.mj_jacGeom(self.model, geometry, self.tip_position, None, self.swing_tip)
                    reference = weight * smoothstep((elapsed - onset + .20) / .24)
                    jacobian = np.vstack((jacobian, reference * self.tip_position[:, axes]))
                    error = np.r_[error, reference * (target_tip - geometry.geom_xpos[self.swing_tip])]
                mobility = np.r_[np.ones(5), np.repeat(share, 5)]
                inverse = jacobian * mobility
                normal = inverse @ jacobian.T + .007 * np.eye(len(error))
                offset = inverse.T @ np.linalg.solve(normal, error)
                self.projection[motors] = side_gain * after * np.clip(offset, -limit, limit)
        np.clip(data.ctrl + self.projection, self.robot.low, self.robot.high, out=data.ctrl)

    def reseat_target(self, local, shoe, peg, elapsed):
        boost, start, clearance, bypass = self.tip_path[9:13]
        data = self.data
        if self.reseat_since is None and elapsed >= start:
            tips, loads, _ = self.robot.probe.contacts()
            side = ("left", "right")[self.swing]
            near_floor = tips[side] > 10 or data.geom_xpos[self.swing_tip, 2] < .035
            if near_floor and loads[side] < 10:
                self.reseat_since = elapsed
                frame = data.geom_xmat[peg].reshape(3, 3)
                separation = (data.geom_xpos[shoe] - data.geom_xpos[peg]) @ frame[:, 1]
                self.reseat_direction = 1. if separation >= 0 else -1.
        if self.reseat_since is None:
            return local, 0.
        age = elapsed - self.reseat_since
        out = smoothstep((age - .13) / .24)
        up = smoothstep(age / .16) * (1. - smoothstep((age - .35) / .25))
        local[1] += self.reseat_direction * bypass * (1. - out)
        local[2] += clearance * up
        return local, boost * smoothstep(age / .17)


def create_motion(chain, tuning, swing, contact=None, tip_path=None):
    if contact is None:
        if tip_path is not None:
            raise ValueError("A swing-tip path requires contact projection")
        return SwingMotion(chain, tuning, swing=swing)
    return ContactSwing(chain, tuning, swing, contact, tip_path)
