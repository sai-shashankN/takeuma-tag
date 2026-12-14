"""Fixed-contact phase feedback and the swing-cost baseline for step_ref.py."""
import csv
from collections import Counter

import mink
import mujoco
import numpy as np

from review_v4 import write_json
from step_ref import ENDS, SEEDS
from v4_lift import TICK, lqr_gain

# Error scales are physical units. Score is weight * (error / scale)^2.
COSTS = {
    "pelvis_position": (.02, 100), "pelvis_rotation": (.05, 100), "pelvis_height": (.02, 50),
    "support_drift": (.005, 500), "support_speed": (.02, 200), "support_slip": (.02, 500),
    "swing_clearance": (.010, 300), "swing_lateral": (.010, 200), "swing_apex": (.010, 200),
    "landing_xy": (.010, 500), "landing_vz": (.10, 300), "landing_vxy": (.05, 300),
    "com_support": (.02, 200), "yaw": (.02, 500), "tilt": (.02, 300),
    "joint_speed": (1., 10), "control_offset": (.10, 20), "control_rate": (.05, 20),
    "joint_limit": (1., 500), "extra_contacts": (1., 500), "angular_momentum": (.05, 50),
    "shoe_load": (20., 500), "shoe_slip": (.02, 500),
}
TERMINAL = ("landing_xy", "landing_vz", "landing_vxy")
TERMINAL_STATE = ("pelvis_position", "pelvis_rotation", *TERMINAL)


def pairs(data):
    return Counter(tuple(sorted((int(c.geom1), int(c.geom2)))) for c in data.contact)


def key(a, b):
    return tuple(sorted((a, b)))


def phase_gains(f, table):
    choices, anchors = {}, {}
    left, right = [key(i, f.rig.floor) for i in f.tip]
    seats = [key(pad, shoe) for pad, shoe in zip(f.peg, f.shoe)]
    for phase, mode in dict.fromkeys(zip(table["phase"], table["mode"])):
        both = mode == "double"
        model = f.m if both else f.m_single
        candidates = np.flatnonzero((table["phase"] == phase) & (table["mode"] == mode))
        midpoint = candidates.mean()
        data = mujoco.MjData(model)
        wanted = {left, *seats, *([right] if both else [])}
        for i in sorted(candidates, key=lambda x: abs(x-midpoint)):
            knot = {name: table[name][i] for name in ("q", "u")}
            data.qpos[:], data.ctrl[:] = knot["q"], knot["u"]
            mujoco.mj_forward(model, data)
            nominal = pairs(data)
            if set(nominal) != wanted:
                continue

            def same_contacts(dq):
                mujoco.mj_resetData(model, data)
                data.qpos[:], data.ctrl[:] = knot["q"], knot["u"]
                mujoco.mj_integratePos(model, data.qpos, dq, 1.)
                mujoco.mj_forward(model, data)
                return pairs(data) == nominal

            if not all(same_contacts(dq) for dq in np.r_[np.eye(model.nv), -np.eye(model.nv)]*1e-6):
                continue
            try:
                gain = lqr_gain(f, knot, right_contact=both)
            except np.linalg.LinAlgError:
                continue
            if np.isfinite(gain).all():
                choices[phase, mode] = gain
                anchors[phase, mode] = int(i)
                break
    for phase, mode in dict.fromkeys(zip(table["phase"], table["mode"])):
        if (phase, mode) not in choices:
            candidates = [k for k in anchors if k[1] == mode]
            if not candidates:
                raise RuntimeError(f"no fixed-contact linearization for {mode}")
            target = np.flatnonzero((table["phase"] == phase) & (table["mode"] == mode)).mean()
            closest = min(candidates, key=lambda k: abs(anchors[k]-target))
            choices[phase, mode], anchors[phase, mode] = choices[closest], anchors[closest]
    return np.stack([choices[p, m] for p, m in zip(table["phase"], table["mode"])]), {
        f"{p}/{m}": {"knot": i, "phase": str(table["phase"][i]), "time_s": float(table["t"][i])}
        for (p, m), i in anchors.items()
    }


def snapshot(f, d):
    m = f.m
    f.rig.d = d
    shoes, caps, _ = f.rig.loads()
    centers = d.geom_xpos[f.tip].copy()
    points = centers - [0., 0., f.r]
    tip_vel, support_material, slip = [], None, 0.
    jac = np.empty((3, m.nv))

    def velocity(body, point):
        mujoco.mj_jac(m, d, jac, None, point, body)
        return jac @ d.qvel

    for i in range(2):
        tip_vel.append(velocity(f.pole[i], centers[i]))
    support_material = velocity(f.pole[0], points[0])
    pad_normal = d.geom_xmat[f.peg[1]].reshape(3, 3)[:, 2]
    for c in d.contact:
        if {int(c.geom1), int(c.geom2)} == {f.peg[1], f.shoe[1]}:
            relative = velocity(f.foot[1], c.pos) - velocity(f.pole[1], c.pos)
            slip = max(slip, float(np.linalg.norm(relative - pad_normal*(pad_normal @ relative))))
    d_ang = np.zeros(3)
    mujoco.mj_subtreeVel(m, d)
    d_ang[:] = d.subtree_angmom[f.rider]
    return points, np.array(tip_vel), support_material, shoes, caps, slip, d_ang


def errors(f, d, nominal, table, i, previous_ctrl, state, terminal):
    pos, vel, support_material, shoes, caps, slip, momentum = state
    norm = np.linalg.norm
    q = table["q"][i]
    delta = np.empty(f.m.nv)
    mujoco.mj_differentiatePos(f.m, delta, 1., q, d.qpos)
    rotation = mink.SO3(d.qpos[3:7])
    desired = mink.SO3(q[3:7])
    roll, pitch, yaw = rotation.as_rpy_radians()
    yaw_ref = desired.compute_yaw_radians()
    floor = f.rig.floor
    extra = pairs(d)
    permitted = {key(floor, f.tip[0]), *(key(a, b) for a, b in zip(f.peg, f.shoe))}
    if terminal:
        permitted.add(key(floor, f.tip[1]))
    mid = (ENDS[1]+ENDS[2])//2
    margin = f.m.jnt_range[f.m.actuator_trnid[:, 0]]
    normalized = (d.qpos[f.rig.qadr]-margin.mean(axis=1))/(.5*np.diff(margin, axis=1)[:, 0])
    mujoco.mj_subtreeVel(f.m, nominal)
    row = dict(pelvis_position=norm(delta[:3]), pelvis_rotation=norm(delta[3:6]),
               pelvis_height=max(0., abs(delta[2])-.02),
               support_drift=norm(pos[0]-table["cap_target"][i, 0]+[0., 0., f.r]),
               support_speed=norm(vel[0]), support_slip=norm(support_material[:2]) if caps[0] > 5. else 0.,
               swing_clearance=max(0., .03 - (pos[1, 2]-(table["cap_target"][i, 1, 2]-f.r))),
               swing_lateral=abs(pos[1, 1]-table["cap_target"][i, 1, 1]),
               swing_apex=max(0., table["cap_target"][mid, 1, 2]-f.r-pos[1, 2]) if i < mid else 0.,
               com_support=norm(d.subtree_com[f.rider, :2]-pos[0, :2]),
               yaw=abs(np.arctan2(np.sin(yaw-yaw_ref), np.cos(yaw-yaw_ref))), tilt=norm([roll, pitch]),
               joint_speed=norm(d.qvel[6:]), control_offset=norm(d.ctrl-table["u"][i-1]),
               control_rate=norm(d.ctrl-previous_ctrl),
               joint_limit=norm(np.logaddexp(0., 20.*(np.abs(normalized)-.95))/20.),
               extra_contacts=sum(n for pair, n in extra.items() if pair not in permitted),
               angular_momentum=norm(momentum-nominal.subtree_angmom[f.rider]),
               shoe_load=max(0., 60.-shoes[1]), shoe_slip=slip)
    if terminal:
        row.update(landing_xy=norm(pos[1, :2]-table["cap_target"][ENDS[3], 1, :2]),
                   landing_vz=abs(vel[1, 2]+.2), landing_vxy=norm(vel[1, :2]))
    return row


def rollout(f, table, gains, seed=None):
    m = f.m
    d, nominal = mujoco.MjData(m), mujoco.MjData(m)
    d.qpos[:], d.ctrl[:] = f.q0, f.u0
    if seed is not None:
        rng = np.random.default_rng(seed)
        mujoco.mj_integratePos(m, d.qpos, rng.normal(0., .0003, m.nv), 1.)
        d.qvel[:] = rng.normal(0., .004, m.nv)
    error = np.empty(m.nv)
    rows, swing_costs = [], []
    last_ctrl = d.ctrl.copy()
    fell = False
    substeps = round(TICK/m.opt.timestep)
    for i in range(1, len(table["t"])):
        j = i-1
        mujoco.mj_forward(m, d)
        correction = 0.
        if gains is not None:
            mujoco.mj_differentiatePos(m, error, 1., table["q"][j], d.qpos)
            correction = np.clip(gains[j] @ np.r_[error, d.qvel-table["v"][j]], -.30, .30)
        d.ctrl[:] = np.clip(table["u"][j]-correction, f.rig.lo, f.rig.hi)
        mujoco.mj_step(m, d, nstep=substeps)
        mujoco.mj_forward(m, d)
        state = snapshot(f, d)
        points, vel, _, shoes, caps, slip, _ = state
        fell = bool(d.xmat[f.rider, 8] < np.cos(np.deg2rad(30.)) or d.subtree_com[f.rider, 2] < 1.)
        rows.append([float(d.time), str(table["phase"][j]), *points.ravel(), *shoes, *caps, slip])
        terminal = i == ENDS[3]
        if ENDS[1] <= i <= ENDS[3]:
            nominal.qpos[:], nominal.qvel[:] = table["q"][i], table["v"][i]
            mujoco.mj_forward(m, nominal)
            row = errors(f, d, nominal, table, i, last_ctrl, state, terminal)
            if i >= ENDS[2] and not terminal:
                for name in ("swing_clearance", "swing_apex", "swing_lateral"):
                    row.pop(name)
            swing_costs.append(row)
        last_ctrl[:] = d.ctrl
        if fell:
            break
    xyz = np.array([r[2:8] for r in rows]).reshape(-1, 2, 3)
    loads = np.array([r[8:12] for r in rows])
    swing = slice(ENDS[1]-1, ENDS[2]-1)
    landing = float(np.linalg.norm(xyz[-1, 1, :2]-table["cap_target"][-1, 1, :2]))
    air = (xyz[swing, 1, 2] > .005) & (loads[swing, 3] < 5.)
    seated = loads[swing, 1] >= 60.
    support = loads[swing, 2] >= 20.
    landing_contact = i == len(table["t"])-1 and bool(np.all(loads[-8:, 2:] >= 20.))
    first_air = np.flatnonzero((xyz[:, 1, 2] > .005) & (loads[:, 3] < 5.))
    touchdown = np.flatnonzero(loads[first_air[0]+1:, 3] >= 20.)+first_air[0]+1 if len(first_air) else []
    landed = float(np.linalg.norm(xyz[touchdown[0], 1, :2]-table["cap_target"][-1, 1, :2])) if len(touchdown) else None
    summary = dict(seed=seed, fell=fell, time_s=float(d.time), terminal_reached=bool(i >= ENDS[3]),
                   first_touchdown_error_mm=1000.*landed if landed is not None else None,
                   landing_error_mm=1000.*landing, flight_seated_ticks=int(np.count_nonzero(air & seated & support)),
                   flight_ticks=int(np.count_nonzero(air)), swing_ticks=len(air),
                   peak_swing_clearance_mm=float(1000.*max(xyz[swing, 1, 2])) if len(air) else None,
                   support_drift_mm=float(1000.*np.linalg.norm(xyz[:, 0, :2]-f.tip0[0, :2], axis=1).max()),
                   min_swing_shoe_N=float(min(loads[swing, 1])) if len(air) else None,
                   success=bool(not fell and landing_contact and landing <= .030 and len(air)
                                and np.any(air) and np.all(seated[air]) and np.all(support) and np.count_nonzero(air) >= 5))
    return summary, rows, swing_costs


def cost_table(samples):
    report = {}
    for name, (scale, weight) in COSTS.items():
        ratios = np.array([row[name]/scale for row in samples if name in row])
        report[name] = dict(scale=scale, weight=weight, samples=len(ratios),
                            peak_scale=float(np.max(ratios)) if ratios.size else None,
                            mean_cost=float(weight*np.mean(ratios**2)) if ratios.size else None)
    terminal = [row for row in samples if all(k in row for k in TERMINAL)]
    state_costs = [5.*sum(COSTS[k][1]*(row[k]/COSTS[k][0])**2 for k in TERMINAL_STATE) for row in terminal]
    report["terminal_full_state"] = dict(samples=len(terminal), mean_cost=float(np.mean(state_costs))
                                         if state_costs else None, multiplier=5., terms=TERMINAL_STATE)
    return report


def render(f, table, out):
    from PIL import Image, ImageDraw

    d = mujoco.MjData(f.m)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:], camera.distance, camera.azimuth, camera.elevation = [.08, 0., .87], 3.1, -125., -9.
    frames = []
    stills = {int((a+b-1)//2): str(table["phase"][a]) for a, b in zip(np.r_[0, ENDS[:-1]], ENDS)}
    with mujoco.Renderer(f.m, width=560, height=560) as renderer:
        for i in sorted(set(range(0, len(table["t"]), 3)) | set(stills)):
            d.qpos[:] = table["q"][i]
            mujoco.mj_forward(f.m, d)
            renderer.update_scene(d, camera=camera)
            image = Image.fromarray(renderer.render())
            ImageDraw.Draw(image).text((12, 10), f"v4.1 reference    {table['phase'][i]}    {table['t'][i]:.2f} s")
            if i in stills:
                image.save(out/f"ref-{stills[i]}.png")
            if i % 3 == 0:
                frames.append(image)
    frames[0].save(out/"step-reference.gif", save_all=True, append_images=frames[1:], duration=36, loop=0)


def evaluate(f, table, out):
    gains, anchors = phase_gains(f, table)
    np.savez_compressed(out/"phase-lqr.npz", gains=gains, t=table["t"], phase=table["phase"],
                        mode=table["mode"], model_sha256=table["model_sha256"])
    results = {}
    for name, controller in (("open_loop", None), ("phase_lqr", gains)):
        nominal, trace, costs = rollout(f, table, controller)
        with (out/f"{name}-trace.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("time_s", "phase", "left_x", "left_y", "left_z", "right_x", "right_y", "right_z",
                             "left_shoe_N", "right_shoe_N", "left_cap_N", "right_cap_N", "right_shoe_slip_m_s"))
            writer.writerows(trace)
        cases, samples = [], []
        for seed in SEEDS:
            case, _, swing_samples = rollout(f, table, controller, seed)
            cases.append(case)
            samples += swing_samples
        results[name] = dict(nominal=nominal, cases=cases, costs=cost_table(costs), seed_costs=cost_table(samples),
                             full=sum(c["success"] for c in cases), falls=sum(c["fell"] for c in cases))
        print(name, results[name]["full"], "/12, falls", results[name]["falls"], "nominal", nominal, flush=True)
    write_json(out/"baseline.json", dict(model_sha256=table["model_sha256"].item(), gain_anchors=anchors,
                                       position_noise_std=.0003, velocity_noise_std=.004, **results))
    render(f, table, out)
