"""Diagnose v4.1 phase feedback and compare repaired feeds and stance-only PD."""
import argparse
import hashlib
import json
from dataclasses import asdict

import mink
import mujoco
import numpy as np

from review_v4 import HERE, MODEL, write_json
from step_baseline import COSTS, cost_table, pairs, rollout
from step_ref import SEEDS, STEP, TICK, StepShape, make_reference
from v4_ref import Ref

OUT = HERE / "step-part2"
PART1 = HERE / "step-part1"
LEG = ("hip", "knee", "ankle")


def position_error(model, q_ref, q):
    error = np.empty(model.nv)
    mujoco.mj_differentiatePos(model, error, 1., q_ref, q)
    return error


def contact_set(model, data):
    return {f"{model.geom(a).name or a}/{model.geom(b).name or b}": n for (a, b), n in pairs(data).items()}


def point_jac(model, data, body, pos):
    jac = np.empty((3, model.nv))
    mujoco.mj_jac(model, data, jac, None, pos, body)
    return jac


def simulate(ref, table, seed, gains=None, feedback=None):
    m = ref.m
    data, desired = mujoco.MjData(m), mujoco.MjData(m)
    ref.rig.d = data
    data.qpos[:], data.ctrl[:] = ref.q0, ref.u0
    if seed is not None:
        rng = np.random.default_rng(seed)
        mujoco.mj_integratePos(m, data.qpos, rng.normal(0., .0003, m.nv), 1.)
        data.qvel[:] = rng.normal(0., .004, m.nv)
    mujoco.mj_forward(m, data)
    rows = []
    slip_m = 0.
    first = None
    pole_radius = ref.r
    swing_seen = False
    flight = []
    dt = m.opt.timestep
    substeps = round(TICK/dt)
    for j in range(len(table["t"])-1):
        command = table["u"][j]
        if gains is not None:
            state_error = np.r_[position_error(m, table["q"][j], data.qpos), data.qvel-table["v"][j]]
            command = command-np.clip(gains[j] @ state_error, -.30, .30)
        if feedback is not None:
            desired.qpos[:], desired.qvel[:] = table["q"][j], table["v"][j]
            mujoco.mj_forward(m, desired)
            command = command+feedback(ref, data, desired, command)
        data.ctrl[:] = np.clip(command, ref.rig.lo, ref.rig.hi)
        for _ in range(substeps):
            mujoco.mj_step(m, data)
            # Contact data and transform correspond to the sample used by this physics step.
            shoes, caps, _ = ref.rig.loads()
            tip = data.geom_xpos[ref.tip[1]].copy()
            tip[2] -= pole_radius
            if table["phase"][j] in ("unload", "swing", "touchdown") and tip[2] > .002 and caps[1] < 5.:
                swing_seen = True
                if first is None and table["phase"][j] == "swing":
                    flight.append((float(shoes[1]), float(tip[2]), float(caps[0])))
            if swing_seen and first is None and caps[1] >= 20.:
                first = (float(data.time), tip[:2].copy(), float(shoes[1]))
            if first is not None and caps[1] >= 20.:
                vel = point_jac(m, data, ref.pole[1], tip) @ data.qvel
                slip_m += float(np.linalg.norm(vel[:2])*dt)
        mujoco.mj_forward(m, data)
        shoes, caps, _ = ref.rig.loads()
        tip = data.geom_xpos[ref.tip[1]].copy()
        tip[2] -= pole_radius
        limit = np.abs(data.actuator_force)/ref.flim
        pitch = float(np.arccos(np.clip(data.xmat[ref.rider,8], -1., 1.)))
        rows.append(dict(t=float(data.time), phase=str(table["phase"][j]), planned_mode=str(table["mode"][j]),
                         contacts=contact_set(m, data), nefc=int(data.nefc), shoe=shoes.tolist(), cap=caps.tolist(),
                         tip=tip.tolist(), left_tip=data.geom_xpos[ref.tip[0]].tolist(),
                         palm=data.site("right_palm").xpos.tolist(), torso_tilt_deg=float(np.rad2deg(pitch)),
                         control=data.ctrl.tolist(), force=data.actuator_force.tolist(),
                         force_ratio=limit.tolist(), q=data.qpos.tolist(), v=data.qvel.tolist()))
        fall = pitch > np.deg2rad(30.) or data.subtree_com[ref.rider, 2] < 1.
        if fall:
            break
    goal = ref.tip0[1, :2] + [STEP, 0.]
    touch_mm = float(1000*np.linalg.norm(first[1]-goal)) if first else None
    drift_mm = float(1000*max(np.linalg.norm(np.array(r["tip"][:2])-first[1])
                              for r in rows if r["t"] >= first[0]-1e-8)) if first else None
    flight = np.array(flight).reshape(-1, 3)
    shoe_min = float(flight[:,0].min()) if len(flight) else None
    band = int(np.count_nonzero(flight[:,1] >= .005))
    landed = (not fall and len(rows) == len(table["t"])-1
              and all(min(r["cap"]) >= 20. for r in rows[-8:]))
    full = bool(landed and touch_mm is not None and touch_mm <= 30. and slip_m <= .020
                and drift_mm <= 20. and caps[1] >= 150. and shoe_min is not None and shoe_min >= 60.
                and band*dt >= .060)
    result = dict(seed=seed, fall=bool(fall), standing=bool(landed), full=full, end_s=rows[-1]["t"],
                  touchdown_mm=touch_mm, touchdown_s=first[0] if first else None, post_touch_drift_mm=drift_mm,
                  post_touch_slip_mm=1000*slip_m if first else None,
                  end_right_cap_N=float(caps[1]), swing_shoe_min_N=shoe_min, band_ms=float(1000*band*dt),
                  peak_clearance_mm=float(1000*max(r["tip"][2] for r in rows)),
                  signed_touch_shortfall_mm=float(1000*(goal[0]-first[1][0])) if first else None)
    return result, rows


def diagnose(ref, table, gain_table, part1):
    old, trace = simulate(ref, table, 0, gain_table)
    flight_leg = [i for i in range(ref.m.nu) if ref.m.actuator(i).name.startswith("right_")
                  and any(part in ref.m.actuator(i).name for part in LEG)]
    leg_dofs = ref.act_dof[flight_leg]
    ablated = gain_table.copy()
    ablated[:, flight_leg, :] = 0.
    ablated[:, :, np.r_[leg_dofs, ref.m.nv+leg_dofs]] = 0.
    muted, _ = simulate(ref, table, 0, ablated)
    # Running momentum weight is a scoring term. Neither gain design nor replay consumes it.
    original_run = rollout(ref, table, gain_table, seed=0)
    scale, weight = COSTS["angular_momentum"]
    before = cost_table(original_run[2])["angular_momentum"]["mean_cost"]
    COSTS["angular_momentum"] = (scale, weight/100.)
    try:
        repeated = rollout(ref, table, gain_table, seed=0)
        after = cost_table(repeated[2])["angular_momentum"]["mean_cost"]
    finally:
        COSTS["angular_momentum"] = (scale, weight)
    assert original_run == repeated and np.isclose(before/100., after)
    anchor_records = {}
    for name, entry in part1["gain_anchors"].items():
        index = entry["knot"]
        model = ref.m if name.endswith("/double") else ref.m_single
        data = mujoco.MjData(model)
        data.qpos[:], data.ctrl[:] = table["q"][index], table["u"][index]
        mujoco.mj_forward(model, data)
        nearby = trace[max(0, index-1)] if index <= len(trace) else None
        anchor_records[name] = dict(knot=index, linearized=contact_set(model, data), nefc=int(data.nefc),
                                    actual=nearby["contacts"] if nearby else None,
                                    actual_nefc=nearby["nefc"] if nearby else None)
    write_json(OUT/"diagnosis.json", dict(anchors=anchor_records, original=old, swing_leg_muted=muted,
                                         momentum_weight=dict(old=50, ablated=.5,
                                                              seed_cost_before=before, seed_cost_after=after,
                                                              trace_equal=True),
                                         trace=trace))
    print("diagnosis", old, muted, flush=True)


def baseline_measurement(ref, table):
    result, rows = simulate(ref, table, 0)
    i = next(i for i, row in enumerate(rows) if row["t"] >= result["touchdown_s"]-1e-8)
    high = int(np.argmax([np.linalg.norm(np.array(row["tip"][:2])-rows[i]["tip"][:2]) for row in rows[i:]]))+i
    data = mujoco.MjData(ref.m)
    index = min(i+1, len(table["q"])-1)
    data.qpos[:] = table["q"][index]
    mujoco.mj_forward(ref.m, data)
    tip_error = np.array(rows[i]["tip"][:2])-data.geom_xpos[ref.tip[1], :2]
    hand_error = np.array(rows[i]["palm"][:2])-data.site("right_palm").xpos[:2]
    right = [a for a in range(ref.m.nu) if ref.m.actuator(a).name.startswith("right_")]
    ratios = np.array([r["force_ratio"] for r in rows if r["phase"] == "swing"])
    return dict(result=result, touchdown_tip_error_mm=(1000*tip_error).tolist(),
                touchdown_hand_error_mm=(1000*hand_error).tolist(),
                touchdown_pole_relative_error_mm=(1000*(tip_error-hand_error)).tolist(),
                joint_error_at_touchdown_deg={ref.m.actuator(a).name: float(np.rad2deg(
                    rows[i]["q"][ref.rig.qadr[a]]-table["q"][index, ref.rig.qadr[a]])) for a in right},
                swing_saturation_fraction={ref.m.actuator(a).name: float(np.mean(ratios[:, a] >= .999))
                                           for a in range(ref.m.nu)},
                right_cap_at_farthest_post_touch_N=rows[high]["cap"][1], trace=rows)


def rank(cases):
    return (sum(x["full"] for x in cases), -sum(x["fall"] for x in cases),
            sum(x["swing_shoe_min_N"] is not None and x["swing_shoe_min_N"] >= 60. for x in cases),
            -float(np.median([x["touchdown_mm"] if x["touchdown_mm"] is not None else 500. for x in cases])),
            -float(np.median([x["post_touch_drift_mm"] if x["post_touch_drift_mm"] is not None else 500.
                              for x in cases])),
            float(np.median([x["end_right_cap_N"] for x in cases])))


def repair(ref, baseline):
    evidence = baseline_measurement(ref, baseline)
    write_json(OUT/"touchdown-diagnosis.json", evidence)
    print("touchdown diagnosis", {k:v for k,v in evidence.items() if k != "trace"}, flush=True)
    # Screen on two fixed starts. The target stays 150 mm for evaluation when
    # a longer or wider reference is used to compensate for tracking error.
    candidates = {
        "baseline": StepShape(),
        "torque_cap": StepShape(torque_cap=True),
        "velocity": StepShape(velocity_feedforward=1., torque_cap=True),
        "press": StepShape(press=.004, transfer_x=.15, transfer_y=-.45, transfer_shoe=340.),
        "lead": StepShape(reach_x=.195, reach_y=-.050),
        "lead_press": StepShape(reach_x=.195, reach_y=-.050, press=.004, transfer_x=.15,
                                transfer_y=-.45, transfer_shoe=340.),
        "lead_press_velocity": StepShape(reach_x=.195, reach_y=-.050, press=.004, transfer_x=.15,
                                         transfer_y=-.45, transfer_shoe=340., velocity_feedforward=.75,
                                         torque_cap=True),
        "press_more": StepShape(press=.008, transfer_x=.17, transfer_y=-.7, transfer_shoe=365.),
        "long_lead": StepShape(reach_x=.215, reach_y=-.060, press=.005, transfer_x=.15, transfer_y=-.45,
                               transfer_shoe=340., phase_ends=(60, 70, 135, 143, 213)),
        "touch_press": StepShape(reach_x=.195, reach_y=-.050, touchdown_press=.010, press=.010,
                                 touchdown_shoe=180., transfer_shoe=325., transfer_x=.13,
                                 phase_ends=(60, 70, 120, 137, 197)),
        "touch_press_deep": StepShape(reach_x=.195, reach_y=-.050, touchdown_press=.020, press=.020,
                                      touchdown_shoe=220., transfer_shoe=350., transfer_x=.13,
                                      phase_ends=(60, 70, 120, 143, 203)),
        "touch_press_small_lead": StepShape(reach_x=.182, reach_y=-.046, touchdown_press=.012, press=.012,
                                            touchdown_shoe=190., transfer_shoe=320., transfer_x=.13,
                                            phase_ends=(60, 70, 120, 139, 199)),
        "gentle_lead": StepShape(reach_x=.183, reach_y=-.049),
        "force_lead": StepShape(reach_x=.195, reach_y=-.050, touchdown_shoe=200., transfer_shoe=330.,
                                phase_ends=(60, 70, 120, 136, 196)),
    }
    screened, tables = {}, {}
    for name, shape in candidates.items():
        try:
            tables[name] = baseline if name == "baseline" else make_reference(ref, shape)
            cases = [simulate(ref, tables[name], seed)[0] for seed in (101, 102)]
            screened[name] = dict(shape=asdict(shape), cases=cases, rank=rank(cases))
            print(name, screened[name]["rank"], flush=True)
        except (ValueError, RuntimeError, mink.NoSolutionFound) as error:
            screened[name] = dict(shape=asdict(shape), error=str(error))
            print(name, error, flush=True)
    valid = [name for name, case in screened.items() if "rank" in case]
    shortlist = list(dict.fromkeys(["baseline", *sorted(valid, key=lambda name: screened[name]["rank"], reverse=True)[:3],
                                    *([name for name in ("touch_press",) if name in valid])]))
    panel = {name: [simulate(ref, tables[name], seed)[0] for seed in SEEDS] for name in shortlist}
    chosen = max(panel, key=lambda name: rank(panel[name]))
    closest = min(panel, key=lambda name: median_touch(panel[name]))
    print("repair panel", {name: rank(cases) for name, cases in panel.items()}, "selected", chosen, flush=True)
    np.savez_compressed(OUT/"repaired-reference.npz", **tables[chosen])
    if closest != chosen:
        np.savez_compressed(OUT/"touchdown-lead-reference.npz", **tables[closest])
    write_json(OUT/"repair.json", dict(selected=chosen, closest_touchdown=closest, screened=screened, panel=panel))


def median_touch(cases):
    return float(np.median([c["touchdown_mm"] if c["touchdown_mm"] is not None else 500. for c in cases]))


class StancePD:
    """Small task forces mapped through the tangent space of the left stance."""
    def __init__(self, ref):
        m = ref.m
        self.act = np.array([i for i in range(m.nu) if m.actuator(i).name.startswith("left_")])
        self.dofs = ref.act_dof[self.act]
        self.fixed = np.eye(m.nv)[np.setdiff1d(ref.act_dof, self.dofs)]
        self.support_pair = {ref.rig.floor, ref.tip[0]}

    def __call__(self, ref, data, target, nominal):
        m = ref.m
        correction = np.zeros(m.nu)
        if not any({c.geom1, c.geom2} == self.support_pair for c in data.contact):
            return correction
        left_shoe = data.geom_xpos[ref.shoe[0]]
        cap = point_jac(m, data, ref.pole[0], data.geom_xpos[ref.tip[0]])
        shoe = point_jac(m, data, ref.foot[0], left_shoe) - point_jac(m, data, ref.pole[0], left_shoe)
        foot_rot, pad_rot = np.empty_like(cap), np.empty_like(cap)
        mujoco.mj_jacBody(m, data, None, foot_rot, ref.foot[0])
        mujoco.mj_jacBody(m, data, None, pad_rot, ref.pole[0])
        constraints = np.vstack((cap, shoe, foot_rot-pad_rot, self.fixed))
        _, singular, vectors = np.linalg.svd(constraints, full_matrices=True)
        tangent = vectors[np.count_nonzero(singular > 1e-7):].T

        com, com_ref, attitude, attitude_ref = (np.empty_like(cap) for _ in range(4))
        mujoco.mj_jacSubtreeCom(m, data, com, ref.rider)
        mujoco.mj_jacSubtreeCom(m, target, com_ref, ref.rider)
        mujoco.mj_jacBody(m, data, None, attitude, ref.rider)
        mujoco.mj_jacBody(m, target, None, attitude_ref, ref.rider)
        position = target.subtree_com[ref.rider]-data.subtree_com[ref.rider]
        com_rate = com_ref @ target.qvel-com @ data.qvel
        orientation = target.xmat[ref.rider].reshape(3, 3) @ position_error(m, target.qpos, data.qpos)[3:6]
        omega = attitude_ref @ target.qvel-attitude @ data.qvel
        task_wrench = np.r_[[100., 100., 140.]*position+[20., 20., 25.]*com_rate,
                            -np.array([25., 25., 2.])*orientation+[4., 4., .6]*omega]
        act_tangent = tangent[self.dofs]
        jacobian = np.vstack((com, attitude)) @ tangent @ np.linalg.pinv(act_tangent, rcond=.04)
        delta = jacobian.T @ task_wrench
        nominal_tau = (ref.kp[self.act]*(nominal[self.act]-data.qpos[ref.rig.qadr[self.act]])
                       + m.actuator_biasprm[self.act, 2]*data.qvel[self.dofs])
        cap_tau = ref.flim[self.act]
        low = np.maximum(-6., np.minimum(0., -cap_tau-nominal_tau))
        high = np.minimum(6., np.maximum(0., cap_tau-nominal_tau))
        correction[self.act] = np.clip(delta, low, high)/ref.kp[self.act]
        return correction


def compare(ref, baseline):
    prior = json.loads((OUT/"repair.json").read_text())
    tests = {"baseline": baseline, prior["selected"]: dict(np.load(OUT/"repaired-reference.npz"))}
    closest = prior["closest_touchdown"]
    if closest not in tests:
        tests[closest] = dict(np.load(OUT/"touchdown-lead-reference.npz"))
    pd = StancePD(ref)
    runs = {}
    for name, table in tests.items():
        for label, feedback in (("open", None), ("stance_pd", pd)):
            cases = [simulate(ref, table, seed, feedback=feedback)[0] for seed in SEEDS]
            nominal, rows = simulate(ref, table, None, feedback=feedback)
            run = f"{name}/{label}"
            runs[run] = dict(rank=rank(cases), cases=cases, nominal=nominal, trace=rows)
            print(run, runs[run]["rank"], flush=True)
    best = max(runs, key=lambda name: runs[name]["rank"])
    name, control = best.split("/")
    np.savez_compressed(OUT/"selected-base-reference.npz", **tests[name])
    write_json(OUT/"base-comparison.json", dict(selected=best, passes_teacher_gate=runs[best]["rank"][0] >= 10,
                                                controller=control, runs=runs))
    print("base selected", best, "teacher gate", runs[best]["rank"][0], "/12", flush=True)


def open_inputs():
    OUT.mkdir(exist_ok=True)
    mount = json.loads((HERE/"mount-v4.1.json").read_text())
    assert mount["model_sha256"] == hashlib.sha256(MODEL.read_bytes()).hexdigest()
    ref = Ref((mount["qpos"], mount["ctrl"]))
    baseline = dict(np.load(PART1/"step-reference.npz"))
    gain = np.load(PART1/"phase-lqr.npz")["gains"]
    part1 = json.loads((PART1/"baseline.json").read_text())
    return ref, baseline, gain, part1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("diagnose", "repair", "compare"))
    args = parser.parse_args()
    if args.stage == "diagnose":
        diagnose(*open_inputs())
    elif args.stage == "repair":
        ref, baseline, _, _ = open_inputs()
        repair(ref, baseline)
    else:
        ref, baseline, _, _ = open_inputs()
        compare(ref, baseline)
