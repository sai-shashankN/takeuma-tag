"""Measure swing travel time, then test the soft landing mechanism on v4.2."""
import argparse
import csv
from dataclasses import replace
import json

import mink
import mujoco
import numpy as np

from step_multistep_intercept import FLIGHT, SWING, InterceptWalker
from step_multistep_bandwidth import SNAPSHOT
from step_multistep_reach2 import HERE, event, fp, ms

OUT = HERE / "step-part29"
DISTANCES = np.array([.20, .25, .30, .35, .40])
HEIGHTS = np.array([.05, .10, .15])
JOINT_RATE = 6.  # Controller's existing joint-reference rate ceiling, rad/s.
PRELOAD = .003
PRELOAD_S = .30  # Quintic peak speed is 1.875 * 3 mm / 0.30 s.
MAX_CONTACT_VZ = .020


def smooth(segment):
    u = float(np.clip(segment, 0., 1.))
    return event.c2_move(u), 30.*u**2*(1. - u)**2


def vertical(age, duration, initial_height, height):
    u = age / duration
    if u <= .40:
        blend, rate = smooth(u/.40)
        return initial_height + (height - initial_height)*blend, (height - initial_height)*rate/(.40*duration)
    if u <= .70:
        return height, 0.
    if u <= 1.:
        blend, rate = smooth((u - .70)/.30)
        return height*(1. - blend), -height*rate/(.30*duration)
    blend, rate = smooth((age - duration)/PRELOAD_S)
    return -PRELOAD*blend, -PRELOAD*rate/PRELOAD_S


def release_fixture(ref, frozen, params):
    class ReleaseProbe(InterceptWalker):
        def advance(self, d, *state):
            super().advance(d, *state)
            if len(self.steps) == 1 and self.plan is not None:
                fixture.update(qpos=d.qpos.copy(), swing=self.sw)
                self.failure = "bench release pose"

    fixture = {}
    ms.run(ref, frozen, 11, params,
           controller=lambda *args: ReleaseProbe(*args, tracking=True, shaped=False))
    if not fixture:
        raise RuntimeError("Seed 11 did not release the second swing")
    return fixture["qpos"], fixture["swing"]


def bench(ref, release, sw, distance, height, replay=None):
    m = ref.m
    d = mujoco.MjData(m)
    d.qpos[:] = release
    mujoco.mj_forward(m, d)
    ground = float(m.geom_pos[ref.rig.floor, 2] + ref.r)
    origin = d.geom_xpos[ref.tip[sw]].copy()
    plant = np.array([origin[0] + distance, origin[1], ground])
    side = ("left", "right")[sw]
    active = np.array([m.actuator(i).name.startswith(side+"_") for i in range(m.nu)])
    adr, dof = ref.rig.qadr[active], ref.act_dof[active]
    held = np.ones(m.nq, bool)
    held[adr] = False
    held_dofs = np.ones(m.nv, bool)
    held_dofs[dof] = False
    config = mink.Configuration(m, release)
    shoe, peg = f"{side}_shoe", f"{side}_peg"
    seat = mink.RelativeFrameTask(shoe, "geom", peg, "geom", 1., 1.)
    translation, rotation = ref.rel0[sw]
    seat.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(rotation), translation))
    cap = event.CapPoint(ref.tip[sw])
    posture = mink.PostureTask(m, .45)
    posture.set_target(release)
    pole = mink.FrameTask(f"{side}_pole", "body", 0., [1.5, 8., 2.5])
    pole.set_target(mink.SE3.from_rotation(mink.SO3.from_y_radians(np.deg2rad(3.))))
    hold = mink.DofFreezingTask(m, np.flatnonzero(held_dofs).tolist())
    path = [release.copy()]
    dt = m.opt.timestep
    kinematic_s = 0.
    for u in np.linspace(0., 1., 61)[1:]:
        z, _ = vertical(u, 1., origin[2] - ground, height)
        cap.target = np.array([origin[0] + smooth(u)[0]*distance, origin[1], ground + z])
        q0 = config.q.copy()
        for _ in range(8):
            if np.linalg.norm(cap.compute_error(config)) < 1e-5 and np.linalg.norm(seat.compute_error(config)) < 1e-5:
                break
            velocity = mink.solve_ik(config, [posture, pole], event.TICK, "daqp",
                                     constraints=[hold, seat, cap], damping=3e-5)
            config.integrate_inplace(velocity, event.TICK)
        dq = config.q[adr] - q0[adr]
        steps = max(1, int(np.ceil(np.max(np.abs(dq))/(JOINT_RATE*dt))))
        path.extend(q0 + fraction*(config.q - q0) for fraction in np.linspace(0., 1., steps+1)[1:])
        kinematic_s += steps*dt
    ik_error = float(np.linalg.norm(config.data.geom_xpos[ref.tip[sw]] - plant))

    probe = mujoco.MjData(m)
    desired = []
    for q in path:
        probe.qpos[:] = q
        mujoco.mj_kinematics(m, probe)
        desired.append(probe.geom_xpos[ref.tip[sw]].copy())
    jac = np.empty((3, m.nv))
    positions = []
    integral = np.zeros(len(dof))
    samples = len(path) + round(3./dt)
    kp = ref.kp[active]
    damp = m.actuator_biasprm[active, 2]
    for i in range(samples):
        j = min(i, len(path)-1)
        previous = min(max(0, i-1), len(path)-1)
        target = path[j][adr]
        rate = (target - path[previous][adr])/dt
        mujoco.mj_forward(m, d)
        error = target - d.qpos[adr]
        integral = np.clip(integral + error*dt, -.25, .25)
        tau = (d.qfrc_bias[dof] - d.qfrc_passive[dof] + kp*(error + 4.*integral)
               - damp*(rate - d.qvel[dof]))
        target_tip = desired[j]
        velocity_tip = (target_tip - desired[previous])/dt
        mujoco.mj_jacGeom(m, d, jac, None, ref.tip[sw])
        weld = d.efc_J.reshape(d.nefc, m.nv)[event.strap_rows(ref, d)[sw]][:, dof]
        active_jac = jac[:, dof]
        compatible = active_jac - np.linalg.solve(weld @ weld.T + 1e-5*np.eye(len(weld)),
                                                   weld @ active_jac.T).T @ weld
        tip_force = np.clip(1550.*(target_tip - d.geom_xpos[ref.tip[sw]])
                            + 110.*(velocity_tip - jac @ d.qvel), -220., 220.)
        tau += compatible.T @ tip_force
        clipped = np.clip(tau, -ref.flim[active], ref.flim[active])
        d.ctrl[active] = np.clip(d.qpos[adr] + (clipped - damp*d.qvel[dof])/kp,
                                 ref.rig.lo[active], ref.rig.hi[active])
        positions.append(d.geom_xpos[ref.tip[sw]].copy())
        if replay is not None and i % round(event.TICK/dt) == 0:
            loads = [0., 0.]
            wrench = np.zeros(6)
            for index, contact in enumerate(d.contact):
                if ref.rig.floor in contact.geom:
                    for slot, tip in enumerate(ref.tip):
                        if tip in contact.geom:
                            mujoco.mj_contactForce(m, d, index, wrench)
                            loads[slot] += abs(float(wrench[:3] @ contact.frame.reshape(3, 3)[:, 2]))
            replay.append(dict(q=d.qpos.copy(), caps_N=loads))
        mujoco.mj_step(m, d)
        d.qpos[held] = release[held]
        d.qvel[held_dofs] = 0.

    positions = np.array(positions)
    delta = positions - plant
    inside = (np.abs(delta[:, 0]) <= .010) & (np.abs(delta[:, 2]) <= .005)
    arrived = np.flatnonzero(inside[:-2] & inside[1:-1] & inside[2:])
    arrival = float(arrived[0]*dt) if arrived.size else None
    return dict(distance_m=float(distance), height_m=float(height), joint_rate_rad_s=JOINT_RATE,
                kinematic_s=kinematic_s, observation_s=float((samples - 1)*dt), time_to_arrive_s=arrival,
                overshoot_m=float(max(0., np.max(delta[:, 0]))),
                ik_plant_error_m=ik_error, final_residual_m=delta[-1].tolist(),
                closest_residual_m=delta[np.argmin(np.linalg.norm(delta[:, [0, 2]], axis=1))].tolist(), t_min_s=max(kinematic_s, arrival) if arrival is not None else None)


def make_table(ref, frozen, params):
    release, sw = release_fixture(ref, frozen, params)
    rows, replay = [], []
    for distance in DISTANCES:
        for height in HEIGHTS:
            row = bench(ref, release, sw, distance, height, replay if distance == .30 and height == .10 else None)
            rows.append(row)
            print(row, flush=True)
    return rows, release, sw, replay


def duration_bound(rows, distance, height):
    """Use the enclosing measured distances/heights, including censored runs."""
    def neighbors(grid, value):
        idx = np.searchsorted(grid, np.clip(value, grid[0], grid[-1]))
        return grid[max(0, idx-1):idx+1]

    distances = neighbors(DISTANCES, distance)
    heights = neighbors(HEIGHTS, height)
    cells = [r for r in rows if r["distance_m"] in distances and r["height_m"] in heights]
    censored = any(r["t_min_s"] is None for r in cells)
    measured = max(r["t_min_s"] if r["t_min_s"] is not None else r["observation_s"] for r in cells)
    scale = max(1., distance/DISTANCES[-1], height/HEIGHTS[-1])
    return measured*scale, censored, scale


def predicted_impact(height, vz, vz_target, dt):
    """One tick of constant acceleration toward the candidate tip velocity."""
    if height <= 0.:
        return max(0., -vz, -vz_target)
    a = (vz_target - vz)/dt
    discriminant = vz*vz - 2.*a*height
    if discriminant < 0.:
        return None
    speed = np.sqrt(discriminant)
    denom = speed - vz
    if denom <= 0.:
        return None
    time = 2.*height/denom
    return float(speed) if time <= dt else None


class SoftLand(InterceptWalker):
    def __init__(self, ref, params, repaired, p, table):
        super().__init__(ref, params, repaired, p, tracking=True, shaped=False)
        self.table = table
        self.next_shift = 0.
        self.pickup_advance = 0.
        self.max_peg_depth = 0.
        self.max_floor_depth = 0.
        self.rejects = []
        self.timing = []

    def start_descent(self, t, progress, capture_x):
        return self.plan is not None and t >= self.plan.start + .70*self.plan.duration - 1e-9

    def pickup_support_ready(self):
        # Keep live support confirmation even when the next swing is advanced.
        return self.support_ticks >= (1 if self.next_shift >= event.TICK - 1e-9 else 2)

    def pickup_allowed(self, com, stance_tip):
        return self.body_vx > 0. and super().pickup_allowed(com, stance_tip)

    def hand_ready(self, t):
        # The hand still leads by at least one control tick, and release also
        # requires the original two samples with the trailing cap unloaded.
        hand_wait = max(event.TICK, .036 - self.next_shift)
        return t - self.ms_enter >= hand_wait - 1e-9

    def advance(self, d, com, v, tips, shoes, caps):
        old_phase, old_enter = self.phase, self.ms_enter
        support_before = self.support_ticks
        old_plan = self.plan
        super().advance(d, com, v, tips, shoes, caps)
        if old_phase == "ms_load" and (self.phase == "ms_pickup" or self.phase in SWING):
            self.pickup_advance = event.TICK if support_before == 0 and self.next_shift >= event.TICK else 0.
        if self.plan is None or self.plan is old_plan:
            return
        requested = self.next_shift
        applied = 0.
        if old_phase == "ms_pickup":
            applied = self.pickup_advance + max(0., .036 - (d.time - old_enter))
        self.timing.append(dict(catch=len(self.steps)+1, release_s=float(d.time),
                                correction_requested_s=requested, correction_applied_s=applied))
        plan = self.plan
        ground = self.floor_z + self.ref.r
        pole = d.site(("left_palm", "right_palm")[self.sw]).xpos - tips[self.sw]
        dip = np.hypot(pole[0], pole[2]) - pole[2]
        self.clearance_height = float(np.clip(dip + HEIGHTS[0], HEIGHTS[0], HEIGHTS[-1]))
        dt_min, censored, scale = duration_bound(self.table, abs(plan.x_cmd - self.origin[0]), self.clearance_height)
        duration = max(plan.duration, dt_min + .020)
        self.next_shift = duration - plan.duration if plan.duration < dt_min else 0.
        if not self.steps:
            self.first_swing_timeout = max(1., float(d.time) - self.swing["t"] + duration + PRELOAD_S)
        stance = tips[1-self.sw]
        omega = np.sqrt(-self.m.opt.gravity[2]/max(com[2] - stance[2], .05))
        capture = float(stance[0] + (com[0] - stance[0] + v[0]/omega)*np.exp(omega*duration))
        # Keep the original stride and endpoint tangent. A longer contact
        # schedule does not make a farther capture point physically reachable.
        self.plan = replace(plan, duration=duration)
        self.attempt.update(solved_contact_s=plan.touchdown, duration_s=duration, t_min_s=dt_min,
                            commanded_contact_s=self.plan.touchdown, solved_duration_s=plan.duration,
                            next_correction_s=self.next_shift, t_min_censored=censored, t_min_scale=scale,
                            distance_m=abs(plan.x_cmd - self.origin[0]), apex_m=self.clearance_height,
                            initial_height_m=float(self.origin[2] - ground), retimed_capture_x=capture,
                            first_contact_s=None, achieved_duration_s=None, peak_clearance_m=None)

    def targets(self, t, com, v):
        share, pitch, angles, com_target = super().targets(t, com, v)
        ground = self.floor_z + self.ref.r
        self.cap_targets[:, 2] = np.maximum(self.cap_targets[:, 2], ground - PRELOAD)
        if self.plan is None or self.phase not in FLIGHT:
            return share, pitch, angles, com_target
        age = t - self.plan.start
        z, vz_target = vertical(age, self.plan.duration, self.attempt["initial_height_m"], self.clearance_height)
        d = self.ref.rig.d
        sw = self.sw
        actual_height = float(d.geom_xpos[self.ref.tip[sw], 2] - ground)
        mujoco.mj_jacGeom(self.m, d, self.jac, None, self.ref.tip[sw])
        actual_vz = float(self.jac[2] @ d.qvel)
        predicted = predicted_impact(actual_height, actual_vz, vz_target, event.TICK)
        if self.airborne and predicted is not None and predicted > MAX_CONTACT_VZ:
            if not self.rejects or self.rejects[-1]["t"] != t:
                self.rejects.append(dict(t=t, attempt=self.attempts, predicted_abs_vz=predicted))
            # Replace the rejected descent with a clearance hold and upward
            # velocity feedback rather than committing to a fast strike.
            z = max(z, actual_height, 0.)
            vz_target = max(vz_target, 0.)
        self.cap_targets[sw, 2] = ground + max(z, -PRELOAD)
        self.reference_velocity[1] = vz_target
        return share, pitch, angles, com_target

    def sample(self, d, t, qvel, phase, accepted=False):
        strike = super().sample(d, t, qvel, phase, accepted)
        strike.update(solved_contact_s=self.attempt["solved_contact_s"],
                      commanded_duration_s=self.plan.duration, achieved_duration_s=t - self.plan.start,
                      placement_error_m=strike["x_act"] - strike["x_cap"],
                      retimed_capture_error_m=strike["x_act"] - self.attempt["retimed_capture_x"],
                      live_capture_error_m=strike["x_act"] - strike["live_capture_x"],
                      target_lag_m=strike["x_cmd"] - strike["x_act"])
        return strike

    def observe_substep(self, d, dt):
        for shoe, peg in zip(self.ref.shoe, self.ref.peg):
            gap = mujoco.mj_geomDistance(self.m, d, int(shoe), int(peg), .1, None)
            self.max_peg_depth = max(self.max_peg_depth, -gap)
        self.max_floor_depth = max(self.max_floor_depth, float(self.floor_z + self.ref.r
                                                                - min(d.geom_xpos[self.ref.tip, 2])))
        if self.plan is not None:
            geom = self.ref.tip[self.sw]
            clearance = float(d.geom_xpos[geom, 2] - self.floor_z - self.ref.r)
            peak = self.attempt["peak_clearance_m"]
            self.attempt["peak_clearance_m"] = clearance if peak is None else max(peak, clearance)
            if clearance > 0.:
                self.airborne |= not any(c.efc_address >= 0 and geom in c.geom
                                         and self.ref.rig.floor in c.geom for c in d.contact)
        touches = len(self.touches)
        super().observe_substep(d, dt)
        if len(self.touches) > touches:
            strike = self.touches[-1]
            strike["first_contact"] = self.attempt["first_contact_s"] is None
            if strike["first_contact"]:
                self.attempt["first_contact_s"] = strike["t"]


def run_gate(ref, frozen, snapshot, table):
    rows, best = [], None
    for seed in event.SEEDS:
        ctrl = None

        def factory(*args):
            nonlocal ctrl
            ctrl = SoftLand(*args, table=table)
            return ctrl

        result, trace = ms.run(ref, frozen, seed, snapshot["params"], record=True, controller=factory)
        assert ctrl.swing is None or ctrl.swing["vx_rise"] > 0. and ctrl.swing["vx"] > 0.
        strikes = ctrl.touches
        firsts = []
        seen = set()
        for sample in strikes:
            attempt = sample["attempt"]
            sample["first_contact"] = attempt not in seen
            if sample["first_contact"]:
                firsts.append(sample)
                seen.add(attempt)
                plan = next(p for p in ctrl.plans if p["attempt"] == attempt)
                plan["first_contact_s"] = sample["t"]
                plan["achieved_duration_s"] = sample["achieved_duration_s"]
        vertical_pass = bool(firsts) and all(abs(s["tip_vz"]) <= .030 for s in firsts)
        placement_pass = bool(firsts) and all(abs(s["placement_error_m"]) <= .040 for s in firsts)
        lag_pass = bool(firsts) and all(abs(s["target_lag_m"]) < .060 for s in firsts)
        for plan in ctrl.plans:
            stop = plan["first_contact_s"] if plan["first_contact_s"] is not None else result["end_s"]
            plan["observed_swing_s"] = stop - (plan["commanded_contact_s"] - plan["duration_s"])
        row = dict(seed=seed, catches=result["n_steps"], first_lean=ctrl.swing, end_s=result["end_s"],
                   fell=result["fell"],
                   tilt_trip=result["tilt_fail"], vertical_pass=vertical_pass, placement_pass=placement_pass,
                   lag_pass=lag_pass, max_footrest_penetration_m=ctrl.max_peg_depth,
                   max_floor_penetration_m=ctrl.max_floor_depth,
                   plans=ctrl.plans, touchdown=strikes, corrections=ctrl.timing, rejected_commands=ctrl.rejects)
        rows.append(row)
        key = (row["catches"], bool(firsts), vertical_pass, placement_pass, row["end_s"])
        if best is None or key > best[0]:
            best = key, row, trace
        print(seed, row["catches"], [(round(s["tip_vz"], 3), round(s["placement_error_m"], 3),
                                      round(s["target_lag_m"], 3), round(s["commanded_duration_s"], 3),
                                      round(s["achieved_duration_s"], 3)) for s in firsts],
              len(ctrl.rejects), flush=True)
    totals = dict(vertical=sum(r["vertical_pass"] for r in rows),
                  placement=sum(r["placement_pass"] for r in rows),
                  two_catches=sum(r["catches"] >= 2 for r in rows),
                  lag=sum(r["lag_pass"] for r in rows),
                  footrest=sum(r["max_footrest_penetration_m"] <= PRELOAD + 1e-8 for r in rows),
                  tilt_trips=sum(r["tilt_trip"] for r in rows))
    passed = (totals["vertical"] >= 8 and totals["placement"] >= 6 and totals["two_catches"] >= 6
              and totals["lag"] == sum(bool(r["touchdown"]) for r in rows) and totals["footrest"] == len(rows))
    event.write_json(OUT/"gate.json", dict(source_round=snapshot["round"], passed=passed, totals=totals, seeds=rows))
    print(totals, flush=True)
    _, row, trace = best
    event.publish(ref, "soft-landing", trace, f"The bench-timed swing makes {row['catches']} catches "
                  f"on seed {row['seed']} before the run ends at {row['end_s']:.2f} seconds.")
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-bench", action="store_true")
    args = parser.parse_args()
    ref, frozen = fp.load_inputs()
    assert ref.model_path.name == "takeuma_v4.2.xml"
    snapshot = json.loads(SNAPSHOT.read_text())
    OUT.mkdir(exist_ok=True)
    event.OUT = OUT
    table_path = OUT/"t-min.json"
    if args.reuse_bench:
        rows = json.loads(table_path.read_text())["rows"]
    else:
        rows, release, sw, replay = make_table(ref, frozen, snapshot["params"])
        event.write_json(table_path, dict(rows=rows, release_qpos=release.tolist(), swing_side=sw,
                                          release_seed=11, release_catch=2, source_round=snapshot["round"]))
        with (OUT/"t-min.csv").open("w", newline="", encoding="utf-8") as report:
            fields = ["distance_m", "height_m", "kinematic_s", "time_to_arrive_s",
                      "observation_s", "overshoot_m", "t_min_s"]
            writer = csv.DictWriter(report, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        event.publish(ref, "bench", replay,
                      "With the torso held, the swing stilt is driven 30 cm forward over a 10 cm clearance arc.")
    run_gate(ref, frozen, snapshot, rows)


if __name__ == "__main__":
    main()
