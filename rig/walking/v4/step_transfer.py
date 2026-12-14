"""Part 3 transfer experiments on one frozen v4.1 model."""
from dataclasses import replace
import json

import mujoco
import numpy as np

from review_v4 import HERE, write_json
from step_part2 import open_inputs, point_jac, position_error
from step_ref import SEEDS, STEP, TICK, StepShape, make_reference, smooth

OUT = HERE/"step-part3"
PART2 = HERE/"step-part2"
WINDOW = .100


def cap_metrics(ref, d, qvel):
    m = ref.m
    centers = d.geom_xpos[ref.tip].copy()
    tips = centers - [0., 0., ref.r]
    vz = point_jac(m, d, ref.pole[1], centers[1])[2] @ qvel
    return tips, float(vz)


def floor_support(ref, d, tips, caps):
    com = d.subtree_com[ref.rider, :2].copy()
    # The loaded sphere-floor contacts form a line segment widened by the cap radius.
    a, b = tips[:, :2]
    segment = b-a
    nearest = a+np.clip((com-a)@segment/(segment@segment), 0., 1.)*segment
    distance = float(np.linalg.norm(com-nearest)) if min(caps) >= 20. else float(
        np.linalg.norm(com-tips[np.argmax(caps), :2]))
    cop = np.zeros(2)
    total = 0.
    wrench = np.zeros(6)
    for i, c in enumerate(d.contact):
        if ref.rig.floor in (c.geom1, c.geom2) and (c.geom1 in ref.tip or c.geom2 in ref.tip):
            mujoco.mj_contactForce(ref.m, d, i, wrench)
            load = max(0., float(wrench[0]))
            cop += load*c.pos[:2]
            total += load
    return com, cop/total if total else None, distance


class Transfer:
    def __init__(self, ref, table, latch, preload):
        self.ref, self.table = ref, table
        self.latch, self.preload = latch, preload
        self.right = np.array([i for i in range(ref.m.nu) if ref.m.actuator(i).name.startswith("right_")])
        self.qadr = ref.rig.qadr[self.right]
        self.transfer = int(np.flatnonzero(table["phase"] == "transfer")[0])
        self.dt = ref.m.opt.timestep
        self.air = False
        self.high = self.low = self.stable = 0.
        self.active = False
        self.latched_at = self.resumed_at = self.preload_at = None
        self.hold = None

    def observe(self, qpos, nominal, now, cap_z, caps, shoes, support_distance):
        if caps[1] < 5. and cap_z > .002:
            self.air = True
        if not self.air:
            return
        self.high = self.high+self.dt if caps[1] > 40. else 0.
        self.low = self.low+self.dt if caps[1] < 10. else 0.
        if self.high >= .003:
            if self.preload_at is None:
                self.preload_at = now
            if self.latch and not self.active and self.resumed_at is None:
                self.active = True
                self.latched_at = now
                self.hold = qpos.copy(), nominal.copy()
                self.stable = 0.
        if self.active and self.low >= .020-1e-10:
            self.active = False
            self.stable = 0.
        if self.active:
            ready = min(shoes[1], caps[1]) >= .5*self.ref.weight and support_distance <= self.ref.r
            self.stable = self.stable+self.dt if ready else 0.
            if self.stable >= .050-1e-10:
                self.resumed_at = now
                self.active = False

    def command(self, data, nominal, now):
        ref = self.ref
        ctrl = nominal.copy()
        if self.active:
            q, held_control = self.hold
            elapsed = now-self.latched_at
            # Freeze the planner on contact. Release the swing torques immediately
            # and start transfer from the measured pose with a zero-rate ramp.
            blend = smooth(float(np.clip(elapsed/.084, 0., 1.)))
            move_to = self.table["q"][min(self.transfer+12, len(self.table["q"])-1)]
            motion = position_error(ref.m, q, move_to)
            # Keep the cap's requested vertical rate at zero in the ramp. Add
            # downward normal force independently through the stance Jacobian.
            mujoco.mj_jacGeom(ref.m, data, self.cap_jac, None, ref.tip[1])
            normal = self.cap_jac[2]
            right_dofs = ref.act_dof[self.right]
            right_normal = normal[right_dofs]
            motion[right_dofs] -= right_normal*(normal @ motion)/max(right_normal @ right_normal, 1e-9)
            ctrl[:] = held_control+blend*motion[ref.act_dof]
            ctrl[self.right] = q[self.qadr]+blend*motion[right_dofs]
            ctrl += self.press(ref, data, 110.*blend)
        elif self.resumed_at is not None:
            i = min(self.transfer+12+int((now-self.resumed_at)/TICK), len(self.table["u"])-1)
            ctrl = self.table["u"][i].copy()
        if self.preload and self.preload_at is not None:
            blend = smooth(float(np.clip((now-self.preload_at)/.084, 0., 1.)))
            ctrl += self.press(ref, data, 145.*blend)
        return np.clip(ctrl, ref.rig.lo, ref.rig.hi)

    def press(self, ref, data, load):
        mujoco.mj_jacGeom(ref.m, data, self.cap_jac, None, ref.tip[1])
        raw = -load*self.cap_jac[2, ref.act_dof[self.right]]
        torque = np.zeros(ref.m.nu)
        torque[self.right] = np.clip(raw, -.18*ref.flim[self.right], .18*ref.flim[self.right])
        return torque/ref.kp


def run(ref, table, seed, latch=False, preload=False, collect=True, teacher=None, sample=None,
        initial_vx=0., physics_control=None, goal_x=STEP):
    m = ref.m
    d = mujoco.MjData(m)
    ref.rig.d = d
    ctrl = Transfer(ref, table, latch, preload)
    ctrl.cap_jac = np.empty((3, m.nv))
    d.qpos[:], d.ctrl[:] = ref.q0, ref.u0
    rng = np.random.default_rng(seed)
    mujoco.mj_integratePos(m, d.qpos, rng.normal(0., .0003, m.nv), 1.)
    d.qvel[:] = rng.normal(0., .004, m.nv)
    d.qvel[0] += initial_vx
    mujoco.mj_forward(m, d)
    right = ctrl.right
    dt = m.opt.timestep
    traces, contact_window = [], []
    contact = None
    air = False
    goal = ref.tip0[1, :2]+[goal_x, 0.]
    initial = None
    slip = 0.
    done = False
    for j, nominal in enumerate(table["u"][:-1]):
        if teacher is not None:
            nominal = teacher.command(d, j, nominal)
        for _ in range(round(TICK/dt)):
            q, v, t = d.qpos.copy(), d.qvel.copy(), float(d.time)
            d.ctrl[:] = ctrl.command(d, nominal, t)
            if physics_control is not None:
                d.ctrl[:] = physics_control(ref, d, table, j, contact)
            state = None
            if contact is None and air:
                state = np.empty(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
                mujoco.mj_getState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
            mujoco.mj_step(m, d)
            shoes, caps, shoe_cop = ref.rig.loads()
            tips, vz = cap_metrics(ref, d, v)
            com, cop, support_distance = floor_support(ref, d, tips, caps)
            ctrl.observe(q, nominal, t, tips[1,2], caps, shoes, support_distance)
            air |= caps[1] < 5. and tips[1,2] > .002
            if contact is None and air and caps[1] > 20.:
                contact = (t, tips[1].copy(), vz, j)
                initial = (state, j)
            if contact is not None:
                if caps[1] > 20.:
                    slip += dt*np.linalg.norm((point_jac(m, d, ref.pole[1], tips[1]) @ v)[:2])
                if t-contact[0] <= WINDOW+1e-9:
                    contact_window.append((t-contact[0], tips[1,2], caps[1]))
            # Retain pre-impact samples and the 150 ms post-impact window, including commands every physics tick.
            if collect and air and (contact is None or t-contact[0] <= .150+1e-9):
                requested = ref.kp[right]*(d.ctrl[right]-q[ctrl.qadr])+m.actuator_biasprm[right,2]*v[ref.act_dof[right]]
                traces.append(dict(t=t, fn_N=float(caps[1]), left_fn_N=float(caps[0]), cap_m=tips[1].tolist(),
                                   vz_m_s=vz, shoe_N=float(shoes[1]), support_caps_xy_m=tips[:,:2].tolist(),
                                   com_xy_m=com.tolist(), floor_cop_xy_m=cop.tolist() if cop is not None else None,
                                   shoe_cop_mm=(1000*shoe_cop).tolist(), com_support_distance_mm=1000*support_distance,
                                   reference_phase=str(table["phase"][j]), controller_latched=ctrl.active,
                                   right_target_rad=d.ctrl[right].tolist(), right_actual_rad=q[ctrl.qadr].tolist(),
                                   right_requested_Nm=requested.tolist(), right_actual_Nm=d.actuator_force[right].tolist()))
            done = bool(d.xmat[ref.rider,8] < np.cos(np.deg2rad(30.)) or d.subtree_com[ref.rider,2] < 1.)
            if done:
                break
        if done:
            if sample is not None:
                mujoco.mj_forward(m, d)
                sample(ref, d, j, contact)
            break
        mujoco.mj_forward(m, d)
        if sample is not None:
            sample(ref, d, j, contact)
    window = np.asarray(contact_window).reshape(-1,3)
    complete_window = bool(len(window) and window[-1,0] >= WINDOW-1e-8 and
                           (not done or d.time-contact[0] >= WINDOW+dt-1e-8))
    relift = float(1000*max(0., window[:,1].max()-contact[1][2])) if len(window) else None
    result = dict(seed=seed, fell=done, touchdown_s=contact[0] if contact else None,
                  touchdown_vz=contact[2] if contact else None, touchdown_phase=str(table["phase"][contact[3]])
                  if contact else None, touchdown_error_mm=float(1000*np.linalg.norm(contact[1][:2]-goal))
                  if contact else None, survived_100ms=complete_window, relift_100ms_mm=relift,
                  retained_100ms=bool(complete_window and relift < 10.),
                  mean_cap_100ms_N=float(window[:,2].mean()) if len(window) else None,
                  loaded_100ms_ms=float(dt*1000*np.count_nonzero((window[:,2] >= 20.) & (window[:,0] < WINDOW-1e-9))),
                  end_cap_N=float(caps[1]), end_s=float(d.time), slip_mm=float(slip*1000),
                  latched_at=ctrl.latched_at, rejoined_at=ctrl.resumed_at)
    return result, traces, initial


def panel(ref, table, name, **options):
    cases, trace, initial = [], [], []
    for seed in SEEDS:
        result, samples, state = run(ref, table, seed, **options)
        cases.append(result)
        trace.append(samples)
        initial.append(state)
    contacted = sum(x["touchdown_s"] is not None for x in cases)
    survived = sum(x["survived_100ms"] for x in cases)
    retained = sum(x["retained_100ms"] for x in cases)
    relift = max((x["relift_100ms_mm"] for x in cases if x["relift_100ms_mm"] is not None), default=None)
    summary = dict(contacted=contacted, survived_100ms=survived, retained_100ms=retained, max_relift_mm=relift,
                   falls=sum(x["fell"] for x in cases), slow_hits=sum(x["touchdown_vz"] is not None
                   and abs(x["touchdown_vz"]) < .1 for x in cases), gate=bool(
                       contacted == 12 and survived >= 8 and retained >= 8 and relift < 10.))
    right_names = [ref.m.actuator(i).name for i in range(ref.m.nu) if ref.m.actuator(i).name.startswith("right_")]
    write_json(OUT/f"{name}.json", dict(summary=summary, cases=cases, right_actuators=right_names, traces=trace))
    print(name, summary, flush=True)
    return summary, initial


def main():
    OUT.mkdir(exist_ok=True)
    ref, _, _, _ = open_inputs()
    shapes = json.loads((PART2/"repair.json").read_text())["screened"]
    base = StepShape(**shapes["touch_press"]["shape"])
    base_table = dict(np.load(PART2/"touchdown-lead-reference.npz"))
    summaries = {"baseline": panel(ref, base_table, "baseline")[0]}
    summaries["latched"], _ = panel(ref, base_table, "latched", latch=True)
    soft = replace(base, phase_ends=(60, 70, 120, 155, 215))
    soft_table = make_reference(ref, soft)
    summaries["soft"], _ = panel(ref, soft_table, "soft")
    preload = replace(base, swing_pre_shift=.28, transfer_y=-.25)
    preload_table = make_reference(ref, preload)
    summaries["preload"], _ = panel(ref, preload_table, "preload", preload=True)
    summaries["preload_latched"], _ = panel(ref, preload_table, "preload_latched", preload=True, latch=True)
    inputs = {name: (table, options) for name, table, options in (
        ("baseline", base_table, {}), ("latched", base_table, {"latch": True}),
        ("soft", soft_table, {}), ("preload", preload_table, {"preload": True}),
        ("preload_latched", preload_table, {"preload": True, "latch": True}))}
    passing = [name for name, summary in summaries.items() if summary["gate"]]
    if passing:
        # Rank the qualified bases by worst re-lift, then by whole-run falls.
        selected = min(passing, key=lambda name: (summaries[name]["max_relift_mm"], summaries[name]["falls"]))
        table, options = inputs[selected]
        np.savez_compressed(OUT/"teacher-reference.npz", **table)
    else:
        selected, options = None, {}
    write_json(OUT/"summary.json", dict(selected=selected, controller_options=options, variants=summaries))


if __name__ == "__main__":
    main()
