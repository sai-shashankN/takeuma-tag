"""Sensor-triggered cap braking with a bounded swing-leg reference and torque."""

import argparse
import csv
import json

import mink
import mujoco
import numpy as np
from mink.limits import Constraint, Limit

from step_multistep_bandwidth import SNAPSHOT
from step_multistep_reach2 import HERE, event, fp, ms
from step_multistep_tipservo import CONTACT_SPEED, TipServo, plant_geometry

OUT = HERE / "step-part31"
LEG_EXTENSION = .88
ARM_EXTENSION = .90
BRAKE_ACCEL = 9.
BRAKE_MARGIN = .008
LANDING_VZ = -.020
PULL_LIMIT = 50.


def knee_for_extension(lengths, fraction):
    thigh, shin = lengths
    cosine = ((fraction*(thigh + shin))**2 - thigh**2 - shin**2)/(2.*thigh*shin)
    return float(-np.arccos(np.clip(cosine, -1., 1.)))


def brake_zone(height, vz):
    return vz < 0. and height <= vz**2/(2.*BRAKE_ACCEL) + BRAKE_MARGIN


class KneeLimit(Limit):
    def __init__(self, dof, qadr, nv, bound):
        self.jac = np.zeros((1, nv))
        self.jac[0, dof] = 1.
        self.qadr = qadr
        self.bound = bound

    def compute_qp_inequalities(self, configuration, dt):
        return Constraint(self.jac, np.array([self.bound - configuration.q[self.qadr]]))


def reach_map(geometry, lengths, target, origin_x, drop, **label):
    """Geometric reach with the pole at 3° and the pelvis held at the sample."""
    rows = []
    for fraction in (.82, .85, LEG_EXTENSION, .90, .93):
        for height in (0., .010, .020):
            forward = []
            rear = []
            for (anchor, offset, length), limit in zip(geometry, (fraction, ARM_EXTENSION)):
                delta = target + [0., 0., height] + offset - anchor + [0., 0., drop]
                width_sq = (limit*length)**2 - delta[1]**2 - delta[2]**2
                if width_sq < 0.:
                    break
                centre = anchor[0] - offset[0]
                width = np.sqrt(width_sq)
                forward.append(centre + width)
                rear.append(centre - width)
            feasible = len(forward) == 2 and min(forward) >= max(rear)
            rows.append(dict(**label, leg_extension_pct=100.*fraction,
                             knee_flex_deg=-np.rad2deg(knee_for_extension(lengths, fraction)),
                             cap_height_m=height, pelvis_drop_m=drop,
                             max_cap_advance_m=float(min(forward) - origin_x) if feasible else None,
                             min_cap_advance_m=float(max(rear) - origin_x) if feasible else None))
    return rows


class MeasuredDescent(TipServo):
    def __init__(self, ref, params, repaired, p, *, effective_brake):
        super().__init__(ref, params, repaired, p, stronger=True, immediate=True)
        self.effective_brake = effective_brake
        self.sides = ("left", "right")
        self.lengths = [tuple(np.linalg.norm(self.m.body(f"{s}_{part}").pos) for part in ("shin", "foot"))
                        for s in self.sides]
        self.knees = [self.m.joint(f"{s}_knee") for s in self.sides]
        self.knee_limits = [
            KneeLimit(int(k.dofadr[0]), int(k.qposadr[0]), self.m.nv, knee_for_extension(lengths, LEG_EXTENSION))
            for k, lengths in zip(self.knees, self.lengths)
        ]
        self.swing_task = [mink.FrameTask(f"{s}_tip", "geom", [26., 18., 28.], 0.) for s in self.sides]
        self.leg_mask = [mask & ~self.arm_mask for mask in self.swing_masks]
        self.ankle_jac = np.empty((3, self.m.nv))
        self.jac_dot = np.empty_like(self.ankle_jac)
        self.mass = np.empty((self.m.nv, self.m.nv))
        self.samples = []
        self.maps = []
        self.prev_sample = None
        self.soft = False
        self.peak_swing_pull = 0.

    def plant_limits(self):
        return LEG_EXTENSION, ARM_EXTENSION

    def release(self, d, com, v, tips, sw, started_on_contact):
        super().release(d, com, v, tips, sw, started_on_contact)
        self.prev_sample = None
        self.soft = False
        self.liftoff = False
        if self.active is not None:
            geometry = plant_geometry(d, self.ref, sw, self.limbs[sw])
            self.maps.extend(reach_map(geometry, self.lengths[sw], self.target, self.origin[0],
                                       self.active["pelvis_drop_m"], flight=len(self.flights), pose="planned"))
            self.active.update(soft_enter_s=None, chosen_cap_advance_m=float(self.target[0] - self.origin[0]),
                               chosen_cap_height_m=0.)

    def update_swing_stage(self, d, tips):
        if self.soft:
            self.stage = "descend"
        elif self.stage == "lift":
            h = tips[self.sw, 2] - self.ground
            error = abs(tips[self.sw, 0] - self.target[0])
            if h >= self.clearance_for(error):
                self.stage = "travel"

    def reference_problem(self):
        tasks, constraints, limits = super().reference_problem()
        if self.active is None:
            return tasks, constraints, limits
        sw = self.sw
        soft_tip = self.swing_task[sw]
        soft_tip.set_target(mink.SE3.from_translation(self.cap_targets[sw]))
        return [*tasks, soft_tip], [self.caps[1-sw], *self.seats], [*limits, self.knee_limits[sw]]

    def enforce_reference_limits(self):
        if self.active is not None:
            limit = self.knee_limits[self.sw]
            if self.cfg.q[limit.qadr] > limit.bound:
                q = self.cfg.q.copy()
                q[limit.qadr] = limit.bound
                self.cfg.update(q)

    def reference_velocity(self, q0):
        velocity = super().reference_velocity(q0)
        return np.clip(velocity, -6., 6.) if self.active is not None else velocity

    def achieved_extension(self, d, sw):
        hip, ankle, length = self.limbs[sw][0]
        return float(np.linalg.norm(d.xanchor[hip] - d.xanchor[ankle])/length)

    def targets(self, t, com, v):
        share, pitch, angles, com_target = super().targets(t, com, v)
        if self.active is not None and self.soft:
            h = self.tip_actual[2] - self.ground
            self.tip_velocity_ref[2] = LANDING_VZ
            self.cap_targets[self.sw, 2] = self.ground + max(-.001, h + LANDING_VZ*event.TICK)
            if self.effective_brake:
                self.cap_targets[self.sw, 0] = self.tip_actual[0]
                self.tip_velocity_ref[0] = self.tip_velocity[0]
        return share, pitch, angles, com_target

    def cap_leg_torque(self, tau, peg_direction, tension):
        # Project a 50 N pad-normal force into each joint's moment arm.
        # Remove knee-extension drive, then limit the combined normal effort.
        limits = PULL_LIMIT * np.abs(peg_direction)
        result = np.clip(tau, -limits, limits)
        result[self.leg_knee_index] = min(0., result[self.leg_knee_index])
        moment_sq = float(peg_direction @ peg_direction)
        if moment_sq > 1e-10:
            effort = abs(float(peg_direction @ result))/moment_sq
            result *= min(1., PULL_LIMIT/max(effort, PULL_LIMIT))
        if tension > PULL_LIMIT:
            result *= PULL_LIMIT/tension
        return result

    def pad_direction(self, d, sw):
        leg = self.leg_mask[sw]
        dofs = self.ref.act_dof[leg]
        knee_dof = int(self.knees[sw].dofadr[0])
        self.leg_knee_index = int(np.flatnonzero(dofs == knee_dof)[0])
        ankle = int(self.m.joint(f"{self.sides[sw]}_ankle_pitch").id)
        body = self.ref.foot[sw]
        mujoco.mj_jac(self.m, d, self.ankle_jac, None, d.xanchor[ankle], body)
        normal = d.geom_xmat[self.ref.peg[sw]].reshape(3, 3)[:, 2]
        return normal @ self.ankle_jac[:, dofs]

    def command(self, d, t, com, v):
        command = super().command(d, t, com, v)
        if self.active is not None:
            passive = self.m.actuator_biasprm[:, 2]*d.qvel[self.ref.act_dof]
            self.held_torque = np.clip(self.ref.kp*(command-d.qpos[self.ref.rig.qadr]) + passive,
                                       -self.ref.flim, self.ref.flim)
            self.commanded_extension = self.achieved_extension(self.cfg.data, self.sw)
            assert self.commanded_extension <= LEG_EXTENSION + 1e-8
        return command

    def write_torque(self, d, tau, mask):
        ref = self.ref
        passive = self.m.actuator_biasprm[mask, 2]*d.qvel[ref.act_dof[mask]]
        target = d.qpos[ref.rig.qadr[mask]] + (tau[mask] - passive)/ref.kp[mask]
        d.ctrl[mask] = np.clip(target, ref.rig.lo[mask], ref.rig.hi[mask])

    def brake_arm(self, d, tau, sw, vz):
        """Apply the arm torque increment needed for a cap acceleration."""
        mujoco.mj_forward(self.m, d)
        cap = d.geom_xpos[self.ref.tip[sw]]
        mujoco.mj_jacGeom(self.m, d, self.jac, None, self.ref.tip[sw])
        mujoco.mj_jacDot(self.m, d, self.jac_dot, None, cap, self.ref.pole[sw])
        current_accel = float(self.jac[2] @ d.qacc + self.jac_dot[2] @ d.qvel)
        desired = np.clip((LANDING_VZ - vz)/event.TICK, -BRAKE_ACCEL, BRAKE_ACCEL)
        if desired <= current_accel:
            return tau
        weld = d.efc_J.reshape(d.nefc, self.m.nv)[np.concatenate(event.strap_rows(self.ref, d))]
        st = 1 - sw
        stance = event.point_jac(self.m, d, self.ref.pole[st], d.geom_xpos[self.ref.tip[st]] - [0., 0., self.ref.r])
        fixed = np.vstack((weld, stance))
        mujoco.mj_fullM(self.m, d, self.mass)
        response = np.linalg.solve(self.mass, np.column_stack((self.jac[2], fixed.T)))
        direct, fixed_response = response[:, 0], response[:, 1:]
        effect = direct - fixed_response @ np.linalg.solve(
            fixed @ fixed_response + 1e-6*np.eye(len(fixed)), fixed @ direct)
        arm = self.swing_masks[sw] & self.arm_mask
        effect = effect[self.ref.act_dof[arm]]
        arm_torque = tau[arm].copy()
        remaining = desired - current_accel
        for _ in range(3):
            movable = ((effect > 0.) & (arm_torque < self.ref.flim[arm] - 1e-8)
                       | (effect < 0.) & (arm_torque > -self.ref.flim[arm] + 1e-8))
            direction = effect * movable
            if remaining <= 1e-6 or np.dot(direction, direction) < 1e-8:
                break
            free_torque = remaining*direction/(direction @ direction)
            next_torque = np.clip(arm_torque + free_torque, -self.ref.flim[arm], self.ref.flim[arm])
            remaining -= float(effect @ (next_torque - arm_torque))
            arm_torque = next_torque
        tau[arm] = arm_torque
        return tau

    def prepare_substep(self, d, dt):
        super().prepare_substep(d, dt)
        if self.active is None:
            return
        sw = self.sw
        # After integration, geom transforms can still describe the previous
        # substep. Refresh them before taking the finite difference.
        mujoco.mj_kinematics(self.m, d)
        t = float(d.time)
        h = float(d.geom_xpos[self.ref.tip[sw], 2] - self.ground)
        vz = None
        if self.prev_sample is not None:
            last_t, last_h = self.prev_sample
            if t > last_t:
                vz = (h - last_h)/(t - last_t)
        self.prev_sample = (t, h)
        self.liftoff |= self.airborne or h > .002
        if self.liftoff and vz is not None and not self.soft and brake_zone(h, vz):
            self.soft = True
            self.stage = "descend"
            self.active["soft_enter_s"] = t

        weld_idx = event.strap_rows(self.ref, d)[sw]
        tension = float(event.strap_loads(self.ref, d)[sw])
        mask = self.swing_masks[sw]
        leg = self.leg_mask[sw]
        tau = self.held_torque.copy()
        if self.soft and vz is not None:
            dofs = self.ref.act_dof[mask]
            mujoco.mj_jacGeom(self.m, d, self.jac, None, self.ref.tip[sw])
            weld = d.efc_J.reshape(d.nefc, self.m.nv)[weld_idx][:, dofs]
            vertical = self.jac[2, dofs]
            compatible = vertical - weld.T @ np.linalg.solve(weld @ weld.T + 1e-5*np.eye(len(weld)),
                                                              weld @ vertical)
            force = np.clip(380.*(LANDING_VZ - vz), -35., 300.)
            tau[mask] += compatible*force
        tau[leg] = self.cap_leg_torque(tau[leg], self.pad_direction(d, sw), tension)
        tau = np.clip(tau, -self.ref.flim, self.ref.flim)
        self.write_torque(d, tau, mask)
        if self.effective_brake and self.soft and h > 0. and vz is not None and vz < -CONTACT_SPEED:
            tau = self.brake_arm(d, tau, sw, vz)
            self.write_torque(d, tau, mask)
        self.substep = dict(t_s=t, flight=len(self.flights), side=self.sides[sw], h_m=h, vz_fd_mps=vz,
                            commanded_leg_extension_pct=100.*self.commanded_extension,
                            achieved_leg_extension_pct=100.*self.achieved_extension(d, sw),
                            soft_descent=self.soft, phase=self.stage,
                            command_vz_mps=LANDING_VZ if self.soft else float(self.tip_velocity_ref[2]),
                            max_swing_leg_torque_Nm=float(np.max(np.abs(tau[leg]))))

    def observe_substep(self, d, dt):
        before = len(self.contacts)
        super().observe_substep(d, dt)
        if self.active is None:
            return
        strap = event.strap_loads(self.ref, d)
        row = self.substep
        strike = len(self.contacts) > before
        row.update(contact=self.floor_contact, strike=strike, strap_pull_N=float(strap[self.sw]),
                   peak_either_strap_pull_N=float(np.max(strap)))
        self.peak_swing_pull = max(self.peak_swing_pull, row["strap_pull_N"])
        self.samples.append(row)
        if strike:
            contact = self.contacts[-1]
            contact.update(soft_descent=row["soft_descent"], vz_fd_mps=row["vz_fd_mps"],
                           achieved_leg_extension_pct=row["achieved_leg_extension_pct"],
                           commanded_leg_extension_pct=row["commanded_leg_extension_pct"],
                           strap_pull_N=row["strap_pull_N"])
            if abs(contact["capture_error_m"]) > .040:
                geometry = plant_geometry(d, self.ref, self.sw, self.limbs[self.sw])
                self.maps.extend(reach_map(geometry, self.lengths[self.sw], self.target, self.origin[0], 0.,
                                           flight=len(self.flights), pose="actual_contact", t_s=row["t_s"]))


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as report:
        writer = csv.DictWriter(report, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_gate(ref, frozen, snapshot, effective_brake):
    rows, samples, maps, best = [], [], [], None
    for seed in event.SEEDS:
        ctrl = None

        def factory(*args):
            nonlocal ctrl
            ctrl = MeasuredDescent(*args, effective_brake=effective_brake)
            return ctrl

        result, trace = ms.run(ref, frozen, seed, snapshot["params"], record=True, controller=factory)
        assert ctrl.swing is None or (ctrl.swing["vx_rise"] > 0. and ctrl.swing["vx"] > 0.)
        contacts = ctrl.contacts
        false_strikes = sum(not c["soft_descent"] for c in contacts)
        slow = bool(contacts) and all(abs(c["vz"]) <= CONTACT_SPEED for c in contacts)
        placement = bool(contacts) and all(abs(c["capture_error_m"]) <= .040 for c in contacts)
        clean = bool(contacts) and false_strikes == 0 and all(f.get("accepted", False) for f in ctrl.flights)
        row = dict(seed=seed, catches=result["n_steps"], first_lean=ctrl.swing, end_s=result["end_s"],
                   soft_strikes=sum(c["soft_descent"] for c in contacts), pre_soft_strikes=false_strikes,
                   slow=slow, placement=placement, clean=clean, tilt_trip=result["tilt_fail"],
                   max_strap_pull_N=ctrl.peak_pull, max_swing_strap_pull_N=ctrl.peak_swing_pull,
                   max_commanded_extension_pct=max((s["commanded_leg_extension_pct"] for s in ctrl.samples),
                                                   default=None),
                   max_abs_contact_vz_mps=max((abs(c["vz"]) for c in contacts), default=None),
                   max_contact_error_m=max((abs(c["capture_error_m"]) for c in contacts), default=None),
                   contact=contacts, flights=ctrl.flights, tick_count=len(ctrl.samples))
        rows.append(row)
        samples.extend(dict(seed=seed, **s) for s in ctrl.samples)
        maps.extend(dict(seed=seed, selected_advance_m=ctrl.flights[s["flight"]-1]["chosen_cap_advance_m"],
                         selected_height_m=0., **s) for s in ctrl.maps)
        key = (row["catches"], bool(contacts), -false_strikes, slow, placement,
               -(row["max_abs_contact_vz_mps"] or 0.), row["end_s"])
        if best is None or key > best[0]:
            best = key, row, trace
        print(seed, row["catches"], len(contacts), false_strikes,
              row["max_abs_contact_vz_mps"], row["max_strap_pull_N"], flush=True)

    totals = dict(strikes=sum(len(r["contact"]) for r in rows),
                  pre_soft_strikes=sum(r["pre_soft_strikes"] for r in rows),
                  velocity=sum(r["slow"] for r in rows),
                  strap=sum(r["max_strap_pull_N"] <= PULL_LIMIT for r in rows),
                  two_catches=sum(r["catches"] >= 2 for r in rows),
                  placement=sum(r["placement"] for r in rows),
                  clean_two_catches_with_placement=sum(r["catches"] >= 2 and r["clean"] and r["placement"]
                                                       for r in rows),
                  tilt_trips=sum(r["tilt_trip"] for r in rows))
    passed = (totals["pre_soft_strikes"] == 0 and totals["velocity"] >= 10 and totals["strap"] == len(rows)
              and totals["clean_two_catches_with_placement"] >= 6)
    _, row, trace = best
    event.write_json(OUT/"gate.json", dict(source_round=snapshot["round"], passed=passed, totals=totals,
                                          best_seed=row["seed"], brake_accel_mps2=BRAKE_ACCEL,
                                          brake_margin_m=BRAKE_MARGIN, extension_cap_pct=100.*LEG_EXTENSION,
                                          seeds=rows))
    swing_fields = ["seed", "t_s", "flight", "side", "phase", "h_m", "vz_fd_mps",
                    "commanded_leg_extension_pct", "achieved_leg_extension_pct",
                    "soft_descent", "contact", "strike", "command_vz_mps",
                    "strap_pull_N", "peak_either_strap_pull_N", "max_swing_leg_torque_Nm"]
    write_csv(OUT/"swing-vz.csv", samples, swing_fields)
    if any(abs(c["capture_error_m"]) > .040 for r in rows for c in r["contact"]):
        reach_fields = ["seed", "flight", "pose", "t_s", "leg_extension_pct", "knee_flex_deg",
                        "cap_height_m", "pelvis_drop_m", "min_cap_advance_m", "max_cap_advance_m",
                        "selected_advance_m", "selected_height_m"]
        write_csv(OUT/"reach-map.csv", maps, reach_fields)
    print(totals, flush=True)
    event.publish(ref, "measured-descent", trace,
                  f"The cap brakes from measured height and speed and makes {row['catches']} catches "
                  f"on seed {row['seed']} before the run ends at {row['end_s']:.2f} seconds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--velocity-brake-only", action="store_true")
    args = parser.parse_args()
    ref, frozen = fp.load_inputs()
    assert ref.model_path.name == "takeuma_v4.2.xml"
    snapshot = json.loads(SNAPSHOT.read_text())
    OUT.mkdir(exist_ok=True)
    event.OUT = OUT
    if args.velocity_brake_only:
        OUT = OUT/"velocity-brake"
        OUT.mkdir(exist_ok=True)
        event.OUT = OUT
    run_gate(ref, frozen, snapshot, effective_brake=not args.velocity_brake_only)
