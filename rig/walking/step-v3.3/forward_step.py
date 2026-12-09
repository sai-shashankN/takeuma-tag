"""One seated forward pole step on the v3.3 periodic LQR, without a learned policy."""

from copy import copy
import json
from dataclasses import dataclass
from math import ceil
from pathlib import Path

import mujoco
import numpy as np

from contact_geometry import cap_floor_clearance, cap_floor_point
from lift_search import bump, context
from seed_run import HOLD, fall


@dataclass(frozen=True)
class Step:
    shift_mm: float = 24.
    shift_lead_s: float = .136
    pull_N: float = 39.
    onset_s: float = .025
    rise_s: float = .17
    carry_s: float = .22
    descent_s: float = .18
    lift_mm: float = 12.
    tilt_scale: float = .7
    transfer_mm: float = 15.
    toe_lead_mm: float = 0.
    policy_carry_at_s: float = .155


BOUNDS = np.array([(12, 37), (-.06, .30), (10, 60), (-.16, .16), (.13, .25), (.13, .32),
                   (.13, .28), (4, 30), (0., 1.5), (4, 27), (-8, 12)])
POLICY_BOUNDS = np.vstack((BOUNDS.copy(), (.075, .30)))
POLICY_BOUNDS[3:8] = [(-.22, .22), (.13, .25), (.060, .36), (.075, .32), (4, 36)]
POLICY_BOUNDS[8] = (0., 2.5)
MARGIN_M = .004
STABLE_S = .150


def smooth(value):
    u = float(np.clip(value, 0., 1.))
    return u * u * (3. - 2. * u)


class ForwardStep:
    def __init__(self):
        self.ctx = context()
        self.rig = copy(self.ctx["rig"])
        self.m = self.rig.model
        self.d = self.rig.data = mujoco.MjData(self.m)
        self.rig.wrench = np.zeros(6)
        self.ref = mujoco.MjData(self.m)
        self.orbit = {key: self.ctx["z"][key] for key in ("qpos", "qvel", "ctrl", "warm", "gain")}
        self.dt = HOLD * self.m.opt.timestep
        self.palms = [self.m.site(f"{side}_palm").id for side in ("left", "right")]
        self.grips = [self.m.site(f"{side}_grip").id for side in ("left", "right")]
        self.dofs = self.ctx["dofs"]
        self.joint_qpos = self.m.jnt_qposadr[self.m.actuator_trnid[:, 0]]
        self.err = np.zeros(self.m.nv)
        self.jp = np.zeros((3, self.m.nv))
        self.jr = self.jp.copy()
        self.force = np.zeros(6)
        peak = self.ctx["peak"]
        com_y = []
        for q in self.orbit["qpos"][:self.ctx["L"]]:
            self.ref.qpos[:] = q
            mujoco.mj_kinematics(self.m, self.ref)
            mujoco.mj_comPos(self.m, self.ref)
            com_y.append(self.ref.subtree_com[0, 1])
        self.peaks = (int(np.argmin(com_y)), peak)

    def points(self, data):
        return np.array([cap_floor_point(self.m, data, tip, self.rig.floor) for tip in self.rig.tips])

    def loads(self):
        caps = np.zeros(2)
        shoes = np.zeros(2)
        for i, contact in enumerate(self.d.contact):
            a, b = contact.geom1, contact.geom2
            for side, (cap, shoe, pad) in enumerate(zip(self.rig.tips, self.rig.shoes, self.rig.pads)):
                if (a, b) in ((cap, self.rig.floor), (self.rig.floor, cap)):
                    mujoco.mj_contactForce(self.m, self.d, i, self.force)
                    caps[side] += self.force[0]
                elif (a, b) in ((shoe, pad), (pad, shoe)):
                    mujoco.mj_contactForce(self.m, self.d, i, self.force)
                    shoes[side] += self.force[0]
        return caps, shoes

    def reset(self, index, rng, initial):
        if initial is not None:
            mujoco.mj_copyData(self.d, self.m, initial)
            return
        m, d, orbit = self.m, self.d, self.orbit
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.ctrl[:], d.qacc_warmstart[:] = (
            orbit[key][index] for key in ("qpos", "qvel", "ctrl", "warm"))
        mujoco.mj_integratePos(m, d.qpos, rng.normal(0., .00015, m.nv), 1.)
        d.qvel[:] += rng.normal(0., .001, m.nv)
        mujoco.mj_forward(m, d)

    def phase(self, t, params):
        elapsed = t - params.onset_s
        rise, carry, descent = params.rise_s, params.carry_s, params.descent_s
        progress = smooth((elapsed - rise) / carry)
        height = smooth(elapsed / rise) * (1. - smooth((elapsed - rise - carry) / descent))
        if elapsed < 0.:
            phase = "approach"
        elif elapsed < rise:
            phase = "lift"
        elif elapsed < rise + carry:
            phase = "carry"
        elif elapsed < rise + carry + descent:
            phase = "place"
        else:
            phase = "transfer"
        return phase, progress, height, elapsed - rise - carry - descent

    def solve_limbs(self, goals):
        m, d = self.m, self.ref
        for _ in range(2):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            for side, (shoe, palm, (foot_pos, foot_rot, hand_pos)) in enumerate(
                    zip(self.rig.shoes, self.palms, goals)):
                leg = slice(side * 8, side * 8 + 5)
                arm = slice(side * 8 + 5, side * 8 + 8)
                mujoco.mj_jacGeom(m, d, self.jp, self.jr, shoe)
                rot = d.geom_xmat[shoe].reshape(3, 3)
                angle = .5 * np.cross(rot.T, foot_rot.T).sum(axis=0)
                mat = np.vstack((self.jp[:, self.dofs[leg]], .10 * self.jr[:, self.dofs[leg]]))
                lhs = mat.T @ mat + .001 * np.eye(5)
                err = np.r_[foot_pos - d.geom_xpos[shoe], .10 * angle]
                d.qpos[self.joint_qpos[leg]] += np.clip(np.linalg.solve(lhs, mat.T @ err), -.24, .24)
                mujoco.mj_jacSite(m, d, self.jp, None, palm)
                mat = self.jp[:, self.dofs[arm]]
                lhs = mat.T @ mat + .0007 * np.eye(3)
                err = hand_pos - d.site_xpos[palm]
                d.qpos[self.joint_qpos[arm]] += np.clip(np.linalg.solve(lhs, mat.T @ err), -.24, .24)
            d.qpos[self.joint_qpos] = np.clip(d.qpos[self.joint_qpos], *m.actuator_ctrlrange.T)

    def reference(self, index, t, params, swing, anchors, distance):
        m, d = self.m, self.ref
        stance = 1 - swing
        sign = 1 if stance == 0 else -1
        phase, progress, height, after = self.phase(t, params)
        transfer = smooth(after / .37)
        shift_level = bump(t, params.shift_lead_s, 1.2)
        shift = params.shift_mm * shift_level * (1. - transfer)
        shift -= params.transfer_mm * transfer
        d.qpos[:] = self.orbit["qpos"][index]
        offset = self.rig.dq_at(sign * shift / 1000.)
        offset[0] += .00266 * shift_level * (1. - transfer)
        mujoco.mj_integratePos(m, d.qpos, offset, 1.)
        mujoco.mj_kinematics(m, d)
        if phase == "approach" and not self.chaining:
            return d.qpos.copy(), phase, height, cap_floor_clearance(m, d, self.rig.tips[swing], self.rig.floor)
        base = self.points(d)
        positions = [d.qpos[start:start + 3].copy() for start in self.rig.poles]
        rotations = [d.xmat[m.geom_bodyid[pad]].reshape(3, 3).copy() for pad in self.rig.pads]
        feet = [d.geom_xpos[shoe].copy() for shoe in self.rig.shoes]
        soles = [d.geom_xmat[shoe].reshape(3, 3).copy() for shoe in self.rig.shoes]
        grasp_errors = [d.site_xpos[palm] - d.site_xpos[grip] for palm, grip in zip(self.palms, self.grips)]
        anchor_weight = 1. if self.chaining else smooth((t - params.onset_s) / params.rise_s)
        forward_anchor = base[:, :2] + anchor_weight * (anchors[:, :2] - base[:, :2])
        translation = (forward_anchor - base[:, :2]).mean(axis=0)
        d.qpos[:2] += translation
        d.qpos[0] += distance * (.17 * progress + .33 * transfer)
        travel = np.zeros((2, 2))
        travel[swing] = [distance * progress, sign * params.toe_lead_mm / 1000. * np.sin(np.pi * progress)]
        # Rotate about the sagittal swing axis. Recheck the actual ellipsoid support point
        # after rotation so the height target includes the longer reach near vertical.
        pivot_len = np.linalg.norm(d.site_xpos[self.grips[swing]] - base[swing])
        pitch = params.tilt_scale * (distance / max(.1, pivot_len)) * (.5 - progress) * height
        quat = np.empty(4)
        mujoco.mju_axisAngle2Quat(quat, np.array([0., 1., 0.]), pitch)
        start = self.rig.poles[swing]
        mujoco.mju_mulQuat(d.qpos[start + 3:start + 7], quat, d.qpos[start + 3:start + 7].copy())
        mujoco.mj_kinematics(m, d)
        rotated = self.points(d)
        for side, start in enumerate(self.rig.poles):
            d.qpos[start:start + 2] += forward_anchor[side] + travel[side] - rotated[side, :2]
        arc_margin = distance ** 2 / (8. * max(pivot_len, .1))
        lift = max(MARGIN_M, params.lift_mm / 1000.) + arc_margin
        floor_z = d.geom_xpos[self.rig.floor, 2]
        swing_z = base[swing, 2] * (1. - height) + (floor_z + lift) * height
        d.qpos[self.rig.poles[swing] + 2] += swing_z - rotated[swing, 2]
        mujoco.mj_kinematics(m, d)
        goals = []
        for side, pole in enumerate(self.rig.poles):
            body = m.geom_bodyid[self.rig.pads[side]]
            rotation = d.xmat[body].reshape(3, 3) @ rotations[side].T
            foot = d.qpos[pole:pole + 3] + rotation @ (feet[side] - positions[side])
            hand = d.site_xpos[self.grips[side]] + rotation @ grasp_errors[side]
            goals.append((foot, rotation @ soles[side], hand))
        planned = cap_floor_clearance(m, d, self.rig.tips[swing], self.rig.floor)
        self.solve_limbs(goals)
        return d.qpos.copy(), phase, height, planned

    def readiness(self, target, points, swing):
        m, d = self.m, self.d
        mujoco.mj_subtreeVel(m, d)
        com = d.subtree_com[0]
        velocity = d.subtree_linvel[0, :2]
        projected = com[:2] + velocity * np.sqrt(max(.4, com[2]) / 9.81)
        # Aim at the next support with a corridor back toward the trailing cap.
        line = points[1 - swing, :2] - points[swing, :2]
        weight = np.clip((projected - points[swing, :2]) @ line / max(line @ line, 1e-8), 0., .55)
        capture_error = np.linalg.norm(projected - points[swing, :2] - weight * line)
        self.ref.qpos[:] = target
        mujoco.mj_kinematics(m, self.ref)
        up = d.xmat[self.rig.body].reshape(3, 3)[:, 2]
        up_ref = self.ref.xmat[self.rig.body].reshape(3, 3)[:, 2]
        lean_error = np.degrees(np.arccos(np.clip(up @ up_ref, -1., 1.)))
        pelvis_error = abs(d.qpos[2] - target[2])
        loss = np.mean([np.clip((capture_error - .025) / .05, 0., 1.),
                        np.clip((lean_error - 5.) / 12., 0., 1.),
                        np.clip((pelvis_error - .020) / .050, 0., 1.)])
        return float(1. - loss), float(capture_error), float(lean_error), float(pelvis_error)

    def torso_angles(self):
        """World tilt of actual and ready target, after readiness() sets ref."""
        return tuple(float(np.degrees(np.arccos(np.clip(d.xmat[self.rig.body, 8], -1., 1.))))
                     for d in (self.d, self.ref))

    def run(self, params, seed, distance=.060, swing=1, initial=None, observer=None):
        m, d, dt = self.m, self.d, self.dt
        self.chaining = initial is not None
        stance = 1 - swing
        rng = np.random.default_rng(seed)
        peak_tick = round(1. / dt) + int(rng.integers(-8, 9)) if initial is None else round(.65 / dt)
        begin = self.peaks[swing] - peak_tick
        self.reset(begin % self.ctx["L"], rng, initial)
        anchors = self.points(d)
        target = anchors[swing, :2] + [distance, 0.]
        end = params.onset_s + params.rise_s + params.carry_s + params.descent_s + .62
        length = ceil(end / dt) + peak_tick
        samples = [self.reference((begin + k) % self.ctx["L"], (k - peak_tick) * dt,
                                  params, swing, anchors, distance) for k in range(length + 1)]
        clearances, planned, carried_shoes, carry_caps = [], [], [], []
        dip = max_dip = scuffs = loaded = best_loaded = 0
        stance_drift = 0.
        fell = False
        airborne = False
        landing_error = None
        stance_start = anchors[stance, :2]
        arm = list(range(swing * 8 + 5, swing * 8 + 8))
        for k, (q, phase, height, floor_gap) in enumerate(samples[:-1]):
            index = (begin + k) % self.ctx["L"]
            vel = np.empty(m.nv)
            mujoco.mj_differentiatePos(m, vel, dt, q, samples[k + 1][0])
            mujoco.mj_differentiatePos(m, self.err, 1., q, d.qpos)
            ctrl = self.orbit["ctrl"][index] + q[self.joint_qpos] - self.orbit["qpos"][index, self.joint_qpos]
            if height > 0:
                mujoco.mj_jacSite(m, d, self.jp, None, self.palms[swing])
                ctrl[arm] += params.pull_N * height * self.jp[2, self.dofs[arm]] / self.ctx["kp"][arm]
            feedback = -self.orbit["gain"][index] @ np.r_[self.err, d.qvel - vel]
            d.ctrl[:] = np.clip(ctrl + np.clip(feedback, -.3, .3), *m.actuator_ctrlrange.T)
            for _ in range(HOLD):
                mujoco.mj_step(m, d)
                if phase == "carry":
                    clearances.append(cap_floor_clearance(m, d, self.rig.tips[swing], self.rig.floor))
                    if any({con.geom1, con.geom2} == {self.rig.tips[swing], self.rig.floor} for con in d.contact):
                        scuffs += 1
            points = self.points(d)
            caps, shoes = self.loads()
            stance_drift = max(stance_drift, np.linalg.norm(points[stance, :2] - stance_start))
            clearance = points[swing, 2] - d.geom_xpos[self.rig.floor, 2]
            airborne |= clearance >= .003 and caps[swing] < 5.
            error = float(np.linalg.norm(points[swing, :2] - target))
            if phase == "carry":
                planned.append(floor_gap)
                carried_shoes.append(float(shoes[swing]))
                carry_caps.append(float(caps[swing]))
                dip = dip + 1 if shoes[swing] < 20. else 0
                max_dip = max(max_dip, dip)
            if phase in ("place", "transfer") and airborne and caps[swing] > 20. and landing_error is None:
                landing_error = error
            lean = d.xmat[self.rig.body, 8]
            stable = (phase == "transfer" and min(caps) > 20. and min(shoes) > 20.
                      and lean > np.cos(np.deg2rad(15.)) and np.linalg.norm(d.qvel[3:6]) < 1.)
            loaded = loaded + 1 if stable else 0
            best_loaded = max(best_loaded, loaded)
            if observer is not None:
                observer(self, k, phase, caps, shoes, clearance, points[swing, 0] - anchors[swing, 0])
            if fall(self.rig):
                fell = True
                break
        complete = k + 1 == length
        minimum = min(clearances, default=-.030)
        carry_shoe = np.asarray(carried_shoes or [0.])
        mean_cap = float(np.mean(carry_caps or [300.]))
        readiness, cp, lean, pelvis = self.readiness(q, points, swing)
        actual_tilt, ref_tilt = self.torso_angles()
        pass_step = (complete and not fell and landing_error is not None and max(landing_error, error) <= .015
                     and minimum >= .003 and not scuffs and max_dip <= 1 and stance_drift <= .010
                     and loaded >= ceil(STABLE_S / dt))
        # Search can distinguish near misses even before any clean landings exist.
        landing = error if landing_error is None else max(error, landing_error)
        shoe_loss = np.mean(np.maximum(20. - carry_shoe, 0.) + .35 * np.maximum(carry_shoe - 40., 0.))
        cost = (75. * fell + 22. * (landing_error is None) + 240. * min(.25, landing)
                + 1100. * max(0., .003 - minimum) + 9. * scuffs / max(1, len(clearances))
                + .026 * mean_cap + .12 * shoe_loss + 2. * max(0, max_dip - 1)
                + 800. * max(0., stance_drift - .010) + 24. * max(0., STABLE_S - loaded * dt)
                + 5. * (1. - readiness) - 20. * pass_step)
        return dict(passed=bool(pass_step), fell=fell, seed=seed, swing="right" if swing else "left",
                    cost=float(cost), landing_error_m=landing_error, final_error_m=error,
                    forward_m=float(points[swing, 0] - anchors[swing, 0]), carry_s=len(carry_caps) * dt,
                    min_clearance_m=float(minimum), peak_carry_clearance_m=max(clearances, default=None),
                    planned_min_clearance_m=min(planned, default=None),
                    scuff_substeps=scuffs, max_shoe_dip_ticks=max_dip, mean_shoe_N=float(carry_shoe.mean()),
                    mean_swing_cap_N=mean_cap, stance_drift_m=float(stance_drift),
                    stable_loaded_s=loaded * dt, best_loaded_s=best_loaded * dt, ready_score=readiness,
                    capture_error_m=cp, torso_error_deg=lean, pelvis_error_m=pelvis,
                    torso_actual_tilt_deg=actual_tilt, torso_reference_tilt_deg=ref_tilt)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_step(path):
    if path is None:
        return Step()
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    return Step(**value.get("parameters", value))
