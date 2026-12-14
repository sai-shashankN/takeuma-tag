"""Measured pole-tip swing with a weld-compatible task-space servo."""

import argparse
import csv
import json

import mujoco
import numpy as np

from step_multistep_bandwidth import SNAPSHOT
from step_multistep_intercept import solve_intercept
from step_multistep_reach2 import HERE, event, fp, ms

OUT = HERE / "step-part30"
EXTENSION_LIMIT = .90
CONTACT_SPEED = .030
PLANT_BAND = .040
MAX_SWING = 1.2
LAG_BOOST = .080
CAPTURE_BAND = .105


def limb_geometry(m, side):
    spec = (("hip_pitch", "ankle_pitch", ("shin", "foot")),
            ("shoulder_pitch", "wrist_pitch", ("forearm", "hand")))
    return [(m.joint(f"{side}_{proximal}").id, m.joint(f"{side}_{distal}").id,
             sum(np.linalg.norm(m.body(f"{side}_{link}").pos) for link in links))
            for proximal, distal, links in spec]


def plant_geometry(d, ref, side, limbs):
    tip = d.geom_xpos[ref.tip[side]]
    axis = d.xmat[ref.pole[side]].reshape(3, 3)[:, 2]
    pitch = np.deg2rad(3.) - np.arctan2(axis[0], axis[2])
    c, s = np.cos(pitch), np.sin(pitch)
    rotation = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    return [(d.xanchor[a].copy(), rotation @ (d.xanchor[b] - tip), length)
            for a, b, length in limbs]


def extension(geometry, target, drop=0.):
    lowering = np.array([0., 0., drop])
    return [float(np.linalg.norm(target + offset - anchor + lowering) / length)
            for anchor, offset, length in geometry]


def plant_with_margin(geometry, target, origin_x, *, allow_lower=True,
                      limits=(EXTENSION_LIMIT, EXTENSION_LIMIT)):
    """Shorten along x. If the entire band is high, lower the pelvis first."""
    candidates = np.linspace(target[0], origin_x, 121)
    probe = np.broadcast_to(target, (len(candidates), 3)).copy()
    probe[:, 0] = candidates
    lower = np.zeros(len(probe))
    upper = np.full(len(probe), np.inf)
    for (anchor, offset, length), limit in zip(geometry, limits):
        delta = probe + offset - anchor
        vertical_sq = (limit*length)**2 - np.sum(delta[:, :2]**2, axis=1)
        vertical = np.sqrt(np.maximum(0., vertical_sq))
        lower = np.maximum(lower, -delta[:, 2] - vertical)
        upper = np.minimum(upper, np.where(vertical_sq >= 0., -delta[:, 2] + vertical, -np.inf))
    possible = lower <= upper
    if not allow_lower:
        okay = possible & (lower <= 1e-9)
        if not np.any(okay):
            return None
        return probe[int(np.flatnonzero(okay)[0])], 0.
    if not np.any(possible):
        return None
    # Preserve the tallest feasible posture. Give it 10 mm of additional
    # bend if needed so numerical noise does not put the target on the limit.
    drop = float(np.min(lower[possible]))
    if drop > 0.:
        drop += .010
    okay = possible & (lower <= drop) & (drop <= upper)
    if not np.any(okay):
        index = int(np.argmin(np.where(possible, lower, np.inf)))
        drop = float(lower[index])
    else:
        index = int(np.flatnonzero(okay)[0])
    return probe[index], drop


def landing_velocity(height, vz):
    # Brake to the ground-speed budget with a one-tick clearance prediction.
    room = max(0., height + min(0., vz)*event.TICK)
    limit = np.sqrt(CONTACT_SPEED**2 + 2.*1.2*room)
    if vz < -limit:
        return min(.25, -limit - vz)
    return -min(.32, limit)


class TipServo(ms.MultiStep):
    first_swing_timeout = MAX_SWING + .10

    def __init__(self, ref, params, repaired, p, *, stronger, immediate=True):
        super().__init__(ref, params, repaired, p)
        self.stronger = stronger
        self.immediate = immediate
        self.ground = self.floor_z + ref.r
        self.active = None
        self.flights = []
        self.contacts = []
        self.ticks = []
        self.peak_pull = 0.
        self.jac = np.empty((3, self.m.nv))
        self.com_jac = np.empty_like(self.jac)
        self.limbs = [limb_geometry(self.m, side) for side in ("left", "right")]
        self.swing_masks = [np.array([n.startswith(side+"_") for n in self.act_names])
                            for side in ("left", "right")]
        self.gain_joints = np.array([any(k in n for k in ("shoulder", "elbow", "wrist", "hip"))
                                     for n in self.act_names])
        self.twist = np.empty(self.m.nv)

    def capture(self, com, v, stance):
        return float(com[0] + v[0]*np.sqrt(max(com[2] - stance[2], .05)/-self.m.opt.gravity[2]))

    def plant_limits(self):
        return EXTENSION_LIMIT, EXTENSION_LIMIT

    def release(self, d, com, v, tips, sw, started_on_contact):
        st = 1 - sw
        t = float(d.time)
        mujoco.mj_jacGeom(self.m, d, self.jac, None, self.ref.tip[sw])
        x0 = float(tips[sw, 0])
        geometry = plant_geometry(d, self.ref, sw, self.limbs[sw])
        aim = solve_intercept(t, com, v, tips[st], x0, float(self.jac[0] @ d.qvel),
                              np.inf, -self.m.opt.gravity[2])
        requested = np.array([aim.x_cap, tips[sw, 1], self.ground])
        extensions = extension(geometry, requested)
        candidate = requested.copy()
        ratio = max(value / limit for value, limit in zip(extensions, self.plant_limits()))
        if self.stronger and ratio > 1.:
            candidate[0] = x0 + (candidate[0] - x0)/ratio
        reach = plant_with_margin(geometry, candidate, x0, limits=self.plant_limits())
        flight = dict(start_s=t, side=sw, requested_x=aim.x_cap, launch_vx=float(v[0]),
                      started_on_contact=started_on_contact,
                      requested_extension=extensions, touches=[])
        self.flights.append(flight)
        if reach is None:
            self.failure = "no plant pose with extension margin"
            flight["aborted"] = self.failure
            return
        target, drop = reach
        self.begin_flight(d, com, tips, sw, started_on_contact, flight, target, drop)
        flight["plant_extension"] = extension(geometry, target, drop)

    def begin_flight(self, d, com, tips, sw, started_on_contact, flight, target, drop):
        t = float(d.time)
        flight.update(target_x=float(target[0]), clip_x_m=float(flight["requested_x"] - target[0]),
                      pelvis_drop_m=drop,
                      gain_boost_s=None, scuffs=0, max_lag_m=0., accepted=False)
        self.active = flight
        self.sw = sw
        self.stage = "lift"
        self.origin = tips[sw].copy()
        self.target = target
        self.swing_start = tips[sw].copy()
        self.goal = target.copy()
        self.cap_targets[sw] = tips[sw]
        self.ms_enter = t
        self.swing_t0 = t
        self.ref_x = float(self.origin[0])
        self.airborne = self.floor_contact = False
        self.boosted = False
        self.lean_com_z = float(com[2])
        self.phase = "swing" if self.stance is None else "ms_swing"
        if started_on_contact:
            self.attempts += 1

    def advance(self, d, com, v, tips, shoes, caps):
        t = float(d.time)
        self.last_com_xy = com[:2].copy()
        if self.initial_com_xy is None:
            self.initial_com_xy = self.last_com_xy
        if self.active is None and self.stance is None:
            super().advance(d, com, v, tips, shoes, caps)
            if self.phase == "swing":
                self.release(d, com, v, tips, 1, False)
            return
        if self.active is None:
            return
        sw, st = self.sw, 1 - self.sw
        cp = self.capture(com, v, tips[st])
        # Accept a detected cap contact when the rider is inside the same
        # forward capture band used to qualify a new support.
        strike = self.plant_contact(tips, caps, cp, v)
        if strike is not None:
            x, cp = strike.get("catch_pose", (float(tips[sw, 0]), cp))
            strike.update(accepted=True, catch_s=t, release_delay_s=t - strike["t"])
            self.active.update(accepted=True, end_s=t)
            if self.touch is None:
                self.touch = dict(t=t, vx=float(v[0]), x=float(x-self.cap0[sw, 0]), xy=tips[sw, :2].copy())
            self.steps.append((t, sw, float(x), float(x - cp)))
            self.catch_com_x.append(float(com[0]))
            self.protected_shortfalls.append(cp - float(x))
            self.stance = sw
            self.active = None
            self.init_catch(d, com, tips)
            self.release(d, com, v, tips, st, True)
            return
        if t - self.active["start_s"] >= MAX_SWING - 1e-9:
            self.failure = "swing exceeded 1.2 s"
            self.active.update(aborted=self.failure, end_s=t)
            return
        self.update_swing_stage(d, tips)
        lag = abs(float(self.ref_x - tips[sw, 0]))
        self.active["max_lag_m"] = max(self.active["max_lag_m"], lag)
        tracking_error = np.linalg.norm(tips[sw] - self.cap_targets[sw])
        if max(lag, tracking_error) > LAG_BOOST and not self.boosted:
            self.active["gain_boost_s"] = t
            self.boosted = True

    def plant_contact(self, tips, caps, cp, v):
        sw, st = self.sw, 1 - self.sw
        if ((self.immediate or self.stage == "descend") and self.airborne and self.floor_contact and caps[sw] >= 20.
                and abs(cp - tips[sw, 0]) <= CAPTURE_BAND and v[0] > 0.
                and (self.stance is None or tips[sw, 0] - tips[st, 0] > .030)):
            return self.active["touches"][-1]
        return None

    def update_swing_stage(self, d, tips):
        sw = self.sw
        dz = float(tips[sw, 2] - self.ground)
        x_error = abs(float(tips[sw, 0] - self.target[0]))
        clearance = self.clearance_for(x_error)
        if self.stage == "lift" and dz >= clearance:
            self.stage = "travel"
        if self.stage in ("travel", "descend"):
            self.stage = "travel"
            if x_error <= PLANT_BAND:
                geometry = plant_geometry(d, self.ref, sw, self.limbs[sw])
                plant = plant_with_margin(geometry, self.target, self.origin[0], allow_lower=False,
                                          limits=self.plant_limits())
                if plant is None:
                    ticks = self.active.get("plant_blocked_by_extension_ticks", 0)
                    self.active["plant_blocked_by_extension_ticks"] = ticks + 1
                else:
                    self.target = plant[0]
                    self.active["target_x"] = float(self.target[0])
                    self.active["clip_x_m"] = self.active["requested_x"] - self.active["target_x"]
                    if abs(tips[sw, 0] - self.target[0]) <= PLANT_BAND:
                        self.stage = "descend"

    def clearance_for(self, x_error):
        if self.stronger:
            if self.immediate:
                return float(np.clip(.009 + .050*x_error, .009, .037))
            return float(np.clip(.012 + .080*x_error, .012, .050))
        return float(np.clip(.020 + .20*x_error, .020, .075))

    def targets(self, t, com, v):
        share, pitch, angles, com_target = super().targets(t, com, v)
        if self.active is None:
            return share, pitch, angles, com_target
        d, sw = self.ref.rig.d, self.sw
        xyz = d.geom_xpos[self.ref.tip[sw]].copy()
        mujoco.mj_jacGeom(self.m, d, self.jac, None, self.ref.tip[sw])
        vel = self.jac @ d.qvel
        z = float(xyz[2] - self.ground)
        error = float(self.target[0] - xyz[0])
        clearance = self.clearance_for(abs(error))
        if self.stage == "lift":
            vx = float(np.clip(8.*(self.origin[0] - xyz[0]), -.25, .25))
            target_z = clearance + .006
            vz = np.clip(10.*(target_z - z), -.18, .65)
        elif self.stage == "travel":
            # A dipping tip gets vertical authority before any more travel.
            drive = np.clip(z/max(clearance, .001), 0., 1.)
            vx = float(np.clip(8.*error, -1.3, 1.3)*drive)
            target_z = clearance
            vz = np.clip(10.*(target_z - z), -.14, .50)
        else:
            vx = float(np.clip(8.*error, -.32, .32))
            vz = landing_velocity(z, float(vel[2]))
            target_z = max(-.001, z + event.TICK*vz)
        # Advance a velocity-driven reference, and measure its error separately
        # from distance still to go to the final plant.
        if self.stage != "lift":
            if vx > 0.:
                self.ref_x = min(self.target[0], self.ref_x + event.TICK*vx)
            elif vx < 0.:
                self.ref_x = max(self.target[0], self.ref_x + event.TICK*vx)
        self.cap_targets[sw] = [self.ref_x, self.target[1], self.ground + target_z]
        vy = float(np.clip(8.*(self.target[1] - xyz[1]), -.30, .30))
        self.tip_velocity_ref = np.array([vx, vy, vz])
        self.tip_actual = xyz
        self.tip_velocity = vel
        com_target[2] = min(com_target[2], self.lean_com_z - self.active["pelvis_drop_m"])
        axis = self.pole0_axis[sw]
        forward = np.deg2rad(3.) - np.arctan2(axis[0], axis[2])
        measured_angle = self.measured_pole_angle(sw)
        if self.stage == "lift":
            angles[sw] = measured_angle
        elif self.immediate:
            angles[sw] = measured_angle + np.clip(forward - measured_angle, -.025, .025)
        else:
            angles[sw] = forward
        return share, pitch, angles, com_target

    def scale_tracking_gains(self, kp, kv):
        super().scale_tracking_gains(kp, kv)
        if self.active is not None and (self.boosted or self.stronger):
            selected = self.swing_masks[self.sw] & self.gain_joints
            multiplier = 2.5 if self.stronger else 2.
            kp[selected] *= multiplier*(1.3 if self.boosted and self.stronger else 1.)
            kv[selected] *= 1.65 if self.stronger else 1.45

    def hand_pull(self, d, t):
        if self.active is None:
            return super().hand_pull(d, t)
        self.arm_pull_N = 0.
        return np.zeros(self.m.nu)

    def add_task_torque(self, d, requested):
        if self.stance is not None:
            super().add_task_torque(d, requested)
        if self.active is None:
            return
        sw = self.sw
        ref = self.ref
        mask = self.swing_masks[sw]
        dofs = ref.act_dof[mask]
        mujoco.mj_jacGeom(self.m, d, self.jac, None, ref.tip[sw])
        weld_idx = event.strap_rows(ref, d)[sw]
        weld = d.efc_J.reshape(d.nefc, self.m.nv)[weld_idx][:, dofs]
        jac = self.jac[:, dofs]
        projector = np.eye(len(dofs)) - weld.T @ np.linalg.solve(weld @ weld.T + 1e-5*np.eye(len(weld)), weld)
        compatible = jac @ projector
        v_des = self.tip_velocity_ref
        # Feed the tip velocity through the same closed chain as the wrench.
        qdot = compatible.T @ np.linalg.solve(compatible @ compatible.T + .015*np.eye(3), v_des)
        qdot /= max(1., np.max(np.abs(qdot))/6.)
        error = self.cap_targets[sw] - self.tip_actual
        if self.stage == "descend":
            # Velocity feedback supplies braking near the floor. The moving
            # vertical setpoint contributes only a one-tick position error.
            error[2] = event.TICK*v_des[2]
        force = np.clip(np.array([1850., 850., 2200.])*error
                        + np.array([155., 85., 175.])*(v_des - self.tip_velocity), -300., 300.)
        feedforward = projector @ (np.minimum(20., -self.m.actuator_biasprm[mask, 2])*qdot)
        correction = compatible.T @ force + feedforward
        requested[mask] = np.clip(requested[mask] + correction, -ref.flim[mask], ref.flim[mask])

    def command(self, d, t, com, v):
        command = super().command(d, t, com, v)
        if self.active is not None:
            sw = self.sw
            geometry = plant_geometry(d, self.ref, sw, self.limbs[sw])
            lag = abs(float(self.cap_targets[sw, 0] - self.tip_actual[0]))
            self.active["max_lag_m"] = max(self.active["max_lag_m"], lag)
            self.ticks.append(dict(
                t=t, flight=len(self.flights), phase=self.stage,
                actual_xyz=self.tip_actual.tolist(), actual_v_xyz=self.tip_velocity.tolist(),
                command_xyz=self.cap_targets[sw].tolist(), command_v_xyz=self.tip_velocity_ref.tolist(),
                ik_xyz=self.cfg.data.geom_xpos[self.ref.tip[sw]].tolist(),
                joint_error_rad=event.position_error(self.m, d.qpos, self.q)[self.ref.act_dof].tolist(),
                extension_at_plant=extension(geometry, self.target),
                x_tracking_lag_m=float(self.cap_targets[sw, 0] - self.tip_actual[0]),
                endpoint_error_m=float(self.target[0] - self.tip_actual[0]),
                actuator_demand=self.actuator_demand.tolist(), gain_boost=self.boosted))
        return command

    def prepare_substep(self, d, dt):
        if self.active is not None:
            self.twist[:] = d.qvel

    def observe_substep(self, d, dt):
        self.peak_pull = max(self.peak_pull, float(np.max(event.strap_loads(self.ref, d))))
        if self.active is None:
            return
        geom = self.ref.tip[self.sw]
        floor = self.ref.rig.floor
        x, _, z = d.geom_xpos[geom]
        live = any(c.efc_address >= 0 and geom in c.geom and floor in c.geom for c in d.contact)
        if not live and z > self.ground:
            self.airborne = True
        if self.airborne and live and not self.floor_contact:
            mujoco.mj_jacGeom(self.m, d, self.jac, None, geom)
            mujoco.mj_jacSubtreeCom(self.m, d, self.com_jac, self.ref.rider)
            velocity = self.jac @ self.twist
            cp = self.capture(d.subtree_com[self.ref.rider], self.com_jac @ self.twist,
                              d.geom_xpos[self.ref.tip[1-self.sw]])
            row = dict(t=float(d.time-dt), flight=len(self.flights), phase=self.stage,
                       accepted=False, scuff=self.stage != "descend", vz=float(velocity[2]),
                       x_actual=float(x), x_target=self.active["target_x"], live_capture_x=cp,
                       capture_error_m=float(x-cp), placement_error_m=float(x-self.active["requested_x"]),
                       endpoint_error_m=float(x-self.active["target_x"]), lag_m=float(self.ref_x-x))
            geometry = plant_geometry(d, self.ref, self.sw, self.limbs[self.sw])
            row["extension_at_plant"] = extension(geometry, self.target)
            self.active["max_lag_m"] = max(self.active["max_lag_m"], abs(row["lag_m"]))
            self.contacts.append(row)
            self.active["touches"].append(row)
            self.active["scuffs"] += int(row["scuff"])
        self.floor_contact = live


def run_gate(ref, frozen, snapshot, panel):
    stronger = panel != "initial"
    rows, best = [], None
    for seed in event.SEEDS:
        ctrl = None

        def factory(*args):
            nonlocal ctrl
            ctrl = TipServo(*args, stronger=stronger, immediate=panel == "tip-servo")
            return ctrl

        result, trace = ms.run(ref, frozen, seed, snapshot["params"], record=True, controller=factory)
        assert ctrl.swing is None or (ctrl.swing["vx_rise"] > 0. and ctrl.swing["vx"] > 0.)
        flights, strikes = ctrl.flights, ctrl.contacts
        scuff_free = bool(strikes) and all(f.get("accepted", False) and f.get("scuffs", 0) == 0 for f in flights)
        slow = bool(strikes) and all(abs(c["vz"]) <= CONTACT_SPEED for c in strikes)
        placement = bool(strikes) and all(abs(c["capture_error_m"]) <= PLANT_BAND for c in strikes)
        max_lag = max((f.get("max_lag_m", 0.) for f in flights), default=None)
        lag = bool(strikes) and max_lag is not None and max_lag < .060
        row = dict(seed=seed, catches=result["n_steps"], flight_count=len(flights),
                   strikes=len(strikes), scuffs=sum(c["scuff"] for c in strikes), scuff_free=scuff_free,
                   velocity_pass=slow, placement_pass=placement, lag_pass=lag, max_lag_m=max_lag,
                   max_strap_pull_N=ctrl.peak_pull, tilt_trip=result["tilt_fail"], first_lean=ctrl.swing,
                   immediate_releases=sum(f["started_on_contact"] for f in flights), end_s=result["end_s"],
                   max_contact_abs_vz_mps=max((abs(c["vz"]) for c in strikes), default=None),
                   max_contact_capture_error_m=max((abs(c["capture_error_m"]) for c in strikes), default=None),
                   max_contact_endpoint_error_m=max((abs(c["endpoint_error_m"]) for c in strikes), default=None),
                   flights=flights, touchdown=strikes, ticks=ctrl.ticks)
        rows.append(row)
        key = (row["catches"], scuff_free, not row["tilt_trip"], bool(strikes), row["end_s"])
        if best is None or key > best[0]:
            best = key, row, trace
        print(seed, row["catches"], len(strikes), row["scuffs"], max_lag, ctrl.peak_pull,
              result["tilt_fail"], [(round(f.get("clip_x_m", 0.), 3), f.get("aborted")) for f in flights], flush=True)

    totals = dict(two_catches=sum(r["catches"] >= 2 for r in rows),
                  scuff_free=sum(r["scuff_free"] for r in rows),
                  velocity=sum(r["velocity_pass"] for r in rows),
                  lag=sum(r["lag_pass"] for r in rows),
                  placement=sum(r["placement_pass"] for r in rows),
                  strap=sum(r["max_strap_pull_N"] <= 50. for r in rows),
                  tilt_trips=sum(r["tilt_trip"] for r in rows),
                  immediate_releases=sum(r["immediate_releases"] for r in rows))
    passed = (totals["two_catches"] >= 10 and totals["tilt_trips"] == 0 and
              all(totals[k] == len(rows) for k in ("scuff_free", "velocity", "lag", "placement", "strap")))
    _, row, trace = best
    audit = "gate" if panel == "tip-servo" else f"{panel}-gate"
    table = "tip-lag" if panel == "tip-servo" else f"{panel}-tip-lag"
    event.write_json(OUT/f"{audit}.json", dict(passed=passed, totals=totals, seeds=rows,
                                          actuator_names=[ref.m.actuator(i).name for i in range(ref.m.nu)],
                                          source_round=snapshot["round"], best_seed=row["seed"]))
    with (OUT/f"{table}.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ("seed", "catches", "flight_count", "strikes", "scuffs", "max_lag_m", "lag_pass",
                  "max_contact_abs_vz_mps", "max_contact_capture_error_m", "max_contact_endpoint_error_m",
                  "max_strap_pull_N", "tilt_trip", "immediate_releases", "end_s")
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(totals, flush=True)
    event.publish(ref, panel, trace, f"The measured pole-tip servo makes {row['catches']} catches "
                  f"on seed {row['seed']} before the run ends at {row['end_s']:.2f} seconds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("initial", "stronger", "tip-servo"), default="tip-servo")
    args = parser.parse_args()
    ref, frozen = fp.load_inputs()
    assert ref.model_path.name == "takeuma_v4.2.xml"
    snapshot = json.loads(SNAPSHOT.read_text())
    OUT.mkdir(exist_ok=True)
    event.OUT = OUT
    run_gate(ref, frozen, snapshot, args.panel)
