"""Full-state LQR standing controller for the rebuilt rider.

The CEM controller in standing_reset.py could not stop fore-aft falls: two side-by-side stilt tips give the
rider no fore-aft base, so standing still needs feedback on the whole body state. This script linearizes
MuJoCo around a near-equilibrium of the mounted rider and designs a discrete LQR controller that outputs the
same 16 joint position targets every 6 physics steps (12 ms). The held-out check is the trainer's own
validate() with its pass rules, starting from the standard mount pose.

    python rig/standing_lqr.py design --source rig/walking/standing-reset/standing-g001160.json
    python rig/standing_lqr.py verify
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from continuous_train import read, write
from standing_reset import DIRECTORY, HELD_OUT, MIRROR, MODEL, POSE, STAGES, Standing, validate

FOLDER = DIRECTORY.parent / "standing-lqr"
HOLD = 6
STRESS = ((.03, 0.), (-.03, 0.), (0., .03), (0., -.03), (.02, .02), (-.02, -.02))


def equilibrium(rig, policy, seconds=2.4):
    """Run a standing controller and keep the state where the CoM crosses the tip line slowest."""
    m, d = rig.model, rig.data
    mujoco.mj_resetData(m, d)
    d.qpos[:] = rig.initial
    mujoco.mj_forward(m, d)
    best, path = None, []
    for tick in range(round(seconds / m.opt.timestep)):
        if tick % HOLD == 0:
            before = d.qpos.copy()
            rig.targets(policy)
            # The source controller's path from the mount to the equilibrium, one sample per control
            # period, is kept as a dynamically consistent lead-in for the LQR setpoint.
            path.append((before, d.ctrl.copy(), d.geom_xpos[rig.tips, :2].mean(axis=0).copy()))
        mujoco.mj_step(m, d)
        if tick % HOLD == 0 and d.time > .4:
            mujoco.mj_subtreeVel(m, d)
            offset = d.subtree_com[rig.body][0] - d.geom_xpos[rig.tips, 0].mean()
            score = abs(offset) + .3 * abs(d.subtree_linvel[rig.body, 0])
            if best is None or score < best[0]:
                best = (score, d.qpos.copy(), d.ctrl.copy(), float(d.time), float(offset), len(path))
    *best, length = best
    return (*best, path[:length])


def linearize(rig, qpos, ctrl, epsilon=1e-6):
    m, d = rig.model, rig.data
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.ctrl[:] = qpos, ctrl
    mujoco.mj_forward(m, d)
    n = 2 * m.nv
    a, b = np.zeros((n, n)), np.zeros((n, m.nu))
    mujoco.mjd_transitionFD(m, d, epsilon, True, a, b, None, None)
    a_hold, b_hold = np.eye(n), np.zeros_like(b)
    for _ in range(HOLD):  # zero-order hold over the controller period
        b_hold = a @ b_hold + b
        a_hold = a @ a_hold
    return a_hold, b_hold


def riccati(a, b, q, r, iterations=80000):
    p = q.copy()
    for step in range(iterations):
        k = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
        updated = q + a.T @ p @ (a - b @ k)
        if np.max(np.abs(updated - p)) < 1e-9 * max(1., np.max(np.abs(p))):
            return k, step
        p = updated
    return k, iterations


def weights(model, tilt):
    nv = model.nv
    w = np.ones(2 * nv)
    w[[0, 1, 5]] = 0.         # rider x, y and heading cannot be held by a standing controller
    w[2] = 10.
    w[[3, 4]] = tilt          # rider roll and pitch
    w[22:nv] = 0.             # pole free joints are tied to the rider by grasp and footrest contact
    w[nv + 22:] = .1
    return np.diag(w)


class LqrStanding(Standing):
    """Standing arena whose targets() applies the saved LQR law instead of the CEM policy."""

    def __init__(self, design):
        import grip
        grip.configure(design.get("twist_grip"))  # the controller file says which grip model it was built for
        super().__init__()
        self.q0, self.u0, self.gain = (np.asarray(design[key]) for key in ("qpos", "ctrl", "gain"))
        self.limit = float(design["correction_limit_rad"])
        self.error = np.zeros(self.model.nv)
        # Free-joint position addresses (rider and both poles): the reference moves with the stilt tips,
        # because only the body's position relative to its support matters.
        self.free = [self.model.jnt_qposadr[j] for j in range(self.model.njnt)
                     if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        probe = mujoco.MjData(self.model)
        probe.qpos[:] = self.q0
        mujoco.mj_kinematics(self.model, probe)
        self.support0 = probe.geom_xpos[self.tips, :2].mean(axis=0)
        probe.qpos[:] = self.initial
        mujoco.mj_kinematics(self.model, probe)
        self.support_mount = probe.geom_xpos[self.tips, :2].mean(axis=0)
        self.reference = self.q0.copy()
        # Blend the setpoint from the mount pose to the equilibrium so the first corrections do not saturate.
        self.ramp = float(design.get("reference_ramp_s", 0.))
        self.slew = float(design.get("slew_rad_s", 0.))
        self.velocity_filter = float(design.get("velocity_filter_s", 0.))
        self.u_mount = np.clip(self.u0 if not self.ramp else
                               np.r_[POSE, MIRROR * POSE], *self.model.actuator_ctrlrange.T)
        self.to_equilibrium = np.zeros(self.model.nv)
        mujoco.mj_differentiatePos(self.model, self.to_equilibrium, 1., self.initial, self.q0)
        lead = design.get("lead_in") if design.get("use_lead_in") else None
        self.lead = None if not lead else tuple(np.asarray(lead[key]) for key in ("qpos", "ctrl", "support"))
        self.lead_velocity = np.asarray(lead["filtered_velocity"]) if lead and "filtered_velocity" in lead else None
        self.shoe_load_feedback = design.get("shoe_load_feedback")
        self.backward_mount_blend = float(design.get("backward_mount_blend_s", 0.))
        if self.shoe_load_feedback:
            self.load_indices = [self.model.actuator(f"{side}_{joint}").id
                                 for side in ("left", "right") for joint in ("hip_pitch", "ankle_pitch")]
            self.load_direction = np.tile(self.shoe_load_feedback["hip_ankle_direction"], 2)

    def setpoint(self, time):
        if self.lead is not None:
            # Follow the source controller's recorded path from the mount to the equilibrium,
            # then hold the equilibrium. Unlike the straight-line ramp, this path is one the body can follow.
            index = int(round(time / (HOLD * self.model.opt.timestep)))
            if index < len(self.lead[0]):
                return self.lead[0][index], self.lead[1][index], self.lead[2][index]
            return self.q0, self.u0, self.support0
        blend = 1. if self.ramp <= 0 else min(1., time / self.ramp)
        blend = blend * blend * (3 - 2 * blend)  # smoothstep
        base = self.initial.copy()
        mujoco.mj_integratePos(self.model, base, self.to_equilibrium, blend)
        support = self.support_mount + blend * (self.support0 - self.support_mount)
        return base, self.u_mount + blend * (self.u0 - self.u_mount), support

    def targets(self, policy=None):
        m, d = self.model, self.data
        goal, u_goal, support = self.setpoint(d.time)
        self.reference[:] = goal
        shift = d.geom_xpos[self.tips, :2].mean(axis=0) - support
        for address in self.free:
            self.reference[address:address + 2] = goal[address:address + 2] + shift
        mujoco.mj_differentiatePos(m, self.error, 1., self.reference, d.qpos)
        velocity = d.qvel
        if self.velocity_filter > 0:
            # First-order low-pass on the velocities fed back. Reacting to instantaneous velocity spikes
            # made the hips flinch on a small backward push and lifted the shoes off the footrests.
            if d.time == 0.:
                self.filtered = d.qvel.copy()
            period = HOLD * m.opt.timestep
            self.filtered = self.filtered + period / (self.velocity_filter + period) * (d.qvel - self.filtered)
            velocity = self.filtered
        if self.lead_velocity is not None:
            tick = round(d.time / (HOLD * m.opt.timestep))
            if tick < len(self.lead_velocity):
                velocity = velocity - self.lead_velocity[tick]
        if self.backward_mount_blend:
            if d.time == 0.:
                self.backward_mount = d.qvel[0] < 0.
            if self.backward_mount and d.time < self.backward_mount_blend:
                fraction = d.time / self.backward_mount_blend
                velocity = velocity.copy()
                velocity[[0, 4]] *= fraction * fraction * (3. - 2. * fraction)
        state = np.r_[self.error, velocity]
        if self.gain.shape[1] > state.size:  # integral action on rider roll and pitch
            if d.time == 0.:
                self.integral = np.zeros(2)
            state = np.r_[state, self.integral]
            self.integral = self.integral + HOLD * m.opt.timestep * self.error[3:5]
        correction = np.clip(-self.gain @ state, -self.limit, self.limit)
        if self.slew > 0:
            # Corrections may grow to the cap, but only so fast: a small push cannot flinch the hips
            # to their limit in one control period and lift the shoes off the footrests.
            if d.time == 0.:
                self.previous = np.zeros(m.nu)
            step = self.slew * HOLD * m.opt.timestep
            correction = self.previous + np.clip(correction - self.previous, -step, step)
            self.previous = correction
        command = u_goal + correction
        if self.shoe_load_feedback:
            self.apply_shoe_load_feedback(command)
        d.ctrl[:] = np.clip(command, *m.actuator_ctrlrange.T)

    def apply_shoe_load_feedback(self, command):
        cfg = self.shoe_load_feedback
        period = HOLD * self.model.opt.timestep
        if self.data.time == 0.:
            self.load_integral = 0.
            self.filtered_load = cfg["target"]
        feet, _, _ = self.loads()
        if min(feet) < 1.:
            return
        self.filtered_load += period / (period + cfg["filter_s"]) * (sum(feet) / self.weight - self.filtered_load)
        error = cfg["target"] - self.filtered_load
        error -= np.clip(error, -cfg["deadband"], cfg["deadband"])
        proposed = float(np.clip(self.load_integral + period * cfg["gain"] * error, -cfg["cap"], cfg["cap"]))
        limits = self.model.actuator_ctrlrange[self.load_indices]
        current = command[self.load_indices] + self.load_integral * self.load_direction
        trial = command[self.load_indices] + proposed * self.load_direction
        excess = lambda u: np.maximum(limits[:, 0] - u, 0.) + np.maximum(u - limits[:, 1], 0.)
        if np.all(excess(trial) <= excess(current) + 1e-12):
            self.load_integral = proposed
        command[self.load_indices] += self.load_integral * self.load_direction


def augment(a, b, period, nv):
    """Append integrators of rider roll and pitch error (dofs 3 and 4) so a lasting lean is removed."""
    n = a.shape[0]
    a_aug = np.eye(n + 2)
    a_aug[:n, :n] = a
    a_aug[n:, [3, 4]] = period * np.eye(2)
    return a_aug, np.r_[b, np.zeros((2, b.shape[1]))]


def gain_at(rig, qpos, ctrl, effort_weight, tilt, integral, arm_effort=None, ignore_pole_velocity=False,
            lateral=0., fore_aft=0., foot_hold=0., com_sway=0., height=0., yaw_rate=0.,
            pole_pitch=0., pole_pitch_rate=0., pole_angular_feedback=False):
    """Linearize at (qpos, ctrl) and return the LQR gain with the given weights, plus diagnostics.

    `lateral` and `fore_aft` penalize the rider's position relative to the mean of the two poles. Absolute
    position cannot be controlled (the whole rig could slide), but position relative to the poles can.
    Without it, an off-centre stance drifted sideways with no corrective action at all.
    """
    a, b = linearize(rig, qpos, ctrl)
    period = HOLD * rig.model.opt.timestep
    m = rig.model
    nv = m.nv
    q = weights(m, tilt)
    pole_free = [int(m.joint(f"{side}_pole_base").dofadr[0]) for side in ("left", "right")]
    for dof in pole_free:
        # The pole shafts are approximately upright. Rotation around local y changes sagittal pitch.
        q[dof + 4, dof + 4] += pole_pitch
        q[nv + dof + 4, nv + dof + 4] += pole_pitch_rate
    if yaw_rate > 0:
        # Landing after a pole lift: the rig rocked in yaw (both poles twisting with rider yaw, period ~0.4 s).
        # Penalize rider yaw rate and each pole's twist rate (free-joint angular velocity about local z).
        nv = rig.model.nv
        for dof in (5, 27, 33):
            q[nv + dof, nv + dof] += yaw_rate
    if height > 0:  # weight transfer: the knees crept into a slow crouch under the default weight of 10
        q[2, 2] = height
    for axis, weight in ((0, fore_aft), (1, lateral)):
        if weight > 0:
            c = np.zeros(2 * rig.model.nv)
            c[axis] = 1.
            c[22 + axis] = c[28 + axis] = -.5  # left and right pole base translation
            q += weight * np.outer(c, c)
    if foot_hold > 0:
        # Penalize each shoe's sideways offset across its footrest (in the footrest's frame). In weight
        # transfer the unloaded shoe slid off the side of its board once its load fell to about 60 N.
        # Scratch data: resetting rig.data here once zeroed data.ctrl, which the schedule builder then
        # saved as the knot's motor commands (every such knot collapsed at the start of the shift).
        m, d = rig.model, mujoco.MjData(rig.model)
        d.qpos[:] = qpos
        mujoco.mj_forward(m, d)
        jac_shoe, jac_peg = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for shoe, pad in zip(rig.shoes, rig.pads):
            mujoco.mj_jacGeom(m, d, jac_shoe, None, shoe)
            mujoco.mj_jacGeom(m, d, jac_peg, None, pad)
            across = d.geom_xmat[pad].reshape(3, 3)[:, 1]  # footrest's sideways axis
            c = np.zeros(2 * m.nv)
            c[:m.nv] = across @ (jac_shoe - jac_peg)
            q += foot_hold * np.outer(c, c)
    if com_sway > 0:
        # Penalize the sideways offset of the rider's centre of mass from the midpoint of the two pole tips.
        # The rider-vs-pole-tops term misses the sway mode where both poles tilt together and carry the
        # rider with them; that mode moves the load split between the tips while barely penalized, so in
        # weight transfer the share kept creeping and ran away past about 73%.
        m, d = rig.model, mujoco.MjData(rig.model)
        d.qpos[:] = qpos
        mujoco.mj_forward(m, d)
        jac_com, jac_tip, tips = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSubtreeCom(m, d, jac_com, rig.body)
        for tip in rig.tips:
            mujoco.mj_jacGeom(m, d, jac_tip, None, tip)
            tips += .5 * jac_tip
        c = np.zeros(2 * m.nv)
        c[:m.nv] = (jac_com - tips)[1]
        q += com_sway * np.outer(c, c)
    if integral > 0:
        a, b = augment(a, b, period, rig.model.nv)
        q = np.pad(q, ((0, 2), (0, 2)))
        q[-2:, -2:] = integral * np.eye(2)
    effort = np.full(rig.model.nu, float(effort_weight))
    arms = [i for i in range(rig.model.nu) if "shoulder" in rig.model.actuator(i).name or "elbow" in rig.model.actuator(i).name]
    if arm_effort is not None:
        # A takeuma rider balances largely with the hands on the pole tops; cheaper arm effort lets the
        # controller prefer arm corrections over pitching the torso at the hips. (Tested: it hurt.)
        effort[arms] = arm_effort
    gain, steps = riccati(a, b, q, np.diag(effort))
    if ignore_pole_velocity:
        # The grasp lets rider and poles move slightly apart; reacting to that relative velocity
        # kicked the rider off the footrests in pushed starts, so pole velocities are not fed back.
        gain[:, nv + 22:2 * nv] = 0.
    elif pole_angular_feedback:
        # Absolute pole translation rates remain out of the feedback, as in the standing baseline.
        for dof in pole_free:
            gain[:, nv + dof:nv + dof + 3] = 0.
    return gain, steps, a, b


def gain_from_design(rig, qpos, ctrl, design, lateral=None, fore_aft=None, foot_hold=None, com_sway=None, height=None):
    return gain_at(rig, qpos, ctrl, design["effort_weight"], design["tilt_weight"], design["integral_weight"],
                   design.get("arm_effort_weight"), design.get("ignore_pole_velocity", False),
                   design.get("lateral_weight", 0.) if lateral is None else lateral,
                   design.get("fore_aft_weight", 0.) if fore_aft is None else fore_aft,
                   design.get("foot_hold_weight", 0.) if foot_hold is None else foot_hold,
                   design.get("com_sway_weight", 0.) if com_sway is None else com_sway,
                   design.get("height_weight", 0.) if height is None else height,
                   pole_pitch=design.get("pole_pitch_weight", 0.),
                   pole_pitch_rate=design.get("pole_pitch_rate_weight", 0.),
                   pole_angular_feedback=design.get("pole_angular_feedback", False))[0]


def record_v3_lead(design, seconds):
    """Record a dynamically feasible nominal approach from the actual v3 mount."""
    arena = LqrStanding({**design, "use_lead_in": False})
    path = {key: [] for key in ("qpos", "ctrl", "support", "filtered_velocity")}
    target = arena.targets

    def record(policy):
        d = arena.data
        target(policy)
        for key, value in zip(path, (d.qpos, d.ctrl, d.geom_xpos[arena.tips, :2].mean(axis=0),
                                     arena.filtered if arena.velocity_filter else d.qvel)):
            path[key].append(value.tolist())

    arena.targets = record
    metrics = arena.run(None, seconds)
    if metrics["fell"]:
        raise ValueError(f"Mount lead-in fell at {metrics['seconds']} s")
    return path, metrics


def design(args):
    import grip
    config = ({"stiffness": args.twist_grip[0], "damping": args.twist_grip[1], "cap": args.twist_grip[2]}
              if args.twist_grip else None)
    if config and args.tilt_grip:
        config.update(tilt_stiffness=args.tilt_grip[0], tilt_damping=args.tilt_grip[1], tilt_cap=args.tilt_grip[2])
    grip.configure(config)
    rig = Standing()
    source_path = args.equilibrium or args.source
    source = read(source_path)
    if args.equilibrium:
        if (source["model_sha256"] != hashlib.sha256(MODEL.read_bytes()).hexdigest()
                or source["twist_grip"] != config):
            raise ValueError("Equilibrium model or grip settings differ from the LQR design")
        qpos, ctrl = np.asarray(source["qpos"]), np.asarray(source["ctrl"])
        when, offset, path = 0., source["summary"]["whole_rig_com_from_midpoint_mm"][0] / 1000., []
    else:
        _, qpos, ctrl, when, offset, path = equilibrium(rig, np.asarray(source["weights"]))
    gain, steps, a, b = gain_at(rig, qpos, ctrl, args.effort, args.tilt, args.integral, args.arm_effort,
                                args.ignore_pole_velocity)
    open_loop = np.abs(np.linalg.eigvals(a))
    closed = np.abs(np.linalg.eigvals(a - b @ gain))
    payload = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_checkpoint": str(source_path).replace("\\", "/"), "source_generation": source.get("generation"),
        "equilibrium_time_s": round(when, 3), "equilibrium_com_offset_mm": round(1000 * offset, 2),
        "effort_weight": args.effort, "tilt_weight": args.tilt, "integral_weight": args.integral,
        "correction_limit_rad": args.limit, "reference_ramp_s": args.ramp,
        "ignore_pole_velocity": args.ignore_pole_velocity, "slew_rad_s": args.slew,
        "velocity_filter_s": args.velocity_filter, "arm_effort_weight": args.arm_effort,
        "use_lead_in": args.lead_in, "twist_grip": grip.CONFIG,
        "lead_in": {"qpos": [p[0].tolist() for p in path], "ctrl": [p[1].tolist() for p in path],
                    "support": [p[2].tolist() for p in path]},
        "control_period_s": HOLD * rig.model.opt.timestep, "riccati_iterations": steps,
        "open_loop_unstable": sorted((round(float(x), 5) for x in open_loop if x > 1.0001), reverse=True),
        "closed_loop_max_eigenvalue": round(float(closed.max()), 6),
        "qpos": qpos.tolist(), "ctrl": ctrl.tolist(), "gain": gain.tolist(),
    }
    if args.equilibrium:
        payload["model_sha256"] = source["model_sha256"]
        if args.lead_in:
            payload["lead_in"], payload["lead_in_recording"] = record_v3_lead(payload, args.lead_seconds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, payload)
    print(json.dumps({k: v for k, v in payload.items() if k not in ("qpos", "ctrl", "gain", "lead_in")}, indent=2))


def verify(args):
    arena = LqrStanding(read(args.controller))
    report = {"controller": str(args.controller).replace("\\", "/"), "stages": {}}
    for seconds in STAGES:
        held = validate(None, seconds, arena)
        stress = validate(None, seconds, arena, STRESS)
        report["stages"][f"{seconds:g}s"] = {"held_out": held, "stress": stress}
        print(f"{seconds:>4g} s  held-out {held['passed']}/{held['total']}  stress {stress['passed']}/{stress['total']}")
        for row in held["cases"] + stress["cases"]:
            print(f"    {str(row['start_velocity_m_s']):<14} {'pass' if row['passed'] else 'FAIL'}  "
                  f"{row['seconds']:5.2f} s  tilt {row['torso_rms_deg']:4.1f}° rms  drift {1000 * row['tip_drift_m']:4.0f} mm  "
                  f"feet {row['feet_weight_fraction']:.0%}")
    write(args.report or args.controller.with_name(args.controller.stem + "-verify.json"), report)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("design", "verify"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--source", type=Path, help="CEM checkpoint used to find the equilibrium (design)")
    source.add_argument("--equilibrium", type=Path, help="direct static equilibrium JSON (design)")
    parser.add_argument("--output", type=Path, default=FOLDER / "lqr-controller.json")
    parser.add_argument("--controller", type=Path, default=FOLDER / "lqr-controller.json")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--effort", type=float, default=100.)
    parser.add_argument("--tilt", type=float, default=400.)
    parser.add_argument("--limit", type=float, default=.3)
    parser.add_argument("--ignore-pole-velocity", action="store_true")
    parser.add_argument("--arm-effort", type=float, help="separate effort weight for shoulder and elbow motors")
    parser.add_argument("--lead-in", action="store_true", help="follow the source controller's path to the equilibrium instead of the ramp")
    parser.add_argument("--lead-seconds", type=float, default=4.,
                        help="duration recorded from the mount for a directly solved equilibrium")
    parser.add_argument("--velocity-filter", type=float, default=0., help="low-pass time constant on fed-back velocities, s")
    parser.add_argument("--slew", type=float, default=0., help="max rate of change of corrections, rad/s; 0 disables")
    parser.add_argument("--ramp", type=float, default=1., help="seconds to blend the setpoint from mount to equilibrium")
    parser.add_argument("--tilt-grip", type=float, nargs=3, metavar=("K", "C", "CAP"),
                        help="with --twist-grip: also resist pole tilt relative to the hand (grip.py)")
    parser.add_argument("--twist-grip", type=float, nargs=3, metavar=("K", "C", "CAP"),
                        help="twist-resisting grip: stiffness N m/rad, damping N m s/rad, torque cap N m (grip.py)")
    parser.add_argument("--integral", type=float, default=50., help="weight on integrated roll/pitch error; 0 disables")
    args = parser.parse_args()
    if args.mode == "design":
        if not (args.source or args.equilibrium):
            parser.error("design requires --source or --equilibrium")
        if args.equilibrium and args.output.exists():
            parser.error("Use a new controller filename for the static equilibrium")
        if not math.isfinite(args.lead_seconds) or args.lead_seconds <= 0.:
            parser.error("--lead-seconds must be positive")
        design(args)
    else:
        verify(args)


if __name__ == "__main__":
    main()
