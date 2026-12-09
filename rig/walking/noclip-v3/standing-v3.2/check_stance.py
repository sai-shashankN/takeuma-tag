"""Audit the equilibrium linearization and the standing controller's actual contacts."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import mujoco
import numpy as np


RIG = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RIG))

import grip
from continuous_train import read
from standing_lqr import HOLD, STRESS, LqrStanding, linearize
from standing_reset import HELD_OUT, Standing
from weight_transfer import ScheduledShift


def difference(a, b):
    return {"relative_frobenius": float(np.linalg.norm(a - b) / np.linalg.norm(a)),
            "max_absolute": float(np.abs(a - b).max())}


def audit(eq):
    grip.configure(eq["twist_grip"])
    rig = Standing()
    m, d = rig.model, rig.data
    q, u = (np.asarray(eq[key]) for key in ("qpos", "ctrl"))

    def signature(dq, dv, du):
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.ctrl[:] = q, dv, u + du
        mujoco.mj_integratePos(m, d.qpos, dq, 1.)
        mujoco.mj_forward(m, d)
        return Counter((c.geom1, c.geom2, c.dim) for c in d.contact)

    n = 2 * m.nv + m.nu
    qv, ctrl = np.zeros(2 * m.nv), np.zeros(m.nu)
    base = signature(qv[:m.nv], qv[m.nv:], ctrl)
    changes = {}
    matrices = []
    for eps in (1e-6, 5e-7):
        changes[str(eps)] = []
        for column, direction in enumerate(np.eye(n)):
            for sign in (-1., 1.):
                perturbed = direction * (eps * sign)
                result = signature(perturbed[:m.nv], perturbed[m.nv:2 * m.nv], perturbed[2 * m.nv:])
                if result != base:
                    changes[str(eps)].append([column, sign])
        matrices.append(linearize(rig, q, u, epsilon=eps))
    (a, b), (a_half, b_half) = matrices
    return {"base_contacts": [{"geoms": [m.geom(a).name, m.geom(b).name], "dim": int(dim), "count": count}
                              for (a, b, dim), count in base.items()],
            "perturbed_contact_changes": changes, "A_halved": difference(a, a_half),
            "B_halved": difference(b, b_half)}


def leg_contacts(rig):
    m, d = rig.model, rig.data
    shafts = set(np.flatnonzero(m.geom_contype == 32))
    blocks = set(rig.pads)
    leg_bodies = {m.body(f"{side}_{part}").id for side in ("left", "right") for part in ("thigh", "shin", "foot")}
    for c in d.contact:
        for stilt, person in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            body = m.geom_bodyid[person]
            if body not in leg_bodies or stilt not in shafts | blocks:
                continue
            if person in rig.shoes and stilt in blocks:
                continue
            yield ("shaft" if stilt in shafts else "block"), m.body(body).name


def trace(rig, start_kick, late_kick=None, seconds=10., track_share=False):
    m, d = rig.model, rig.data
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:2] = rig.initial, start_kick
    mujoco.mj_forward(m, d)
    events, shares, peak, fell, applied = {}, [], 0., False, late_kick is None
    backward = late_kick is None and start_kick in ((-.016, 0.), (-.03, 0.))
    samples = []
    if backward:
        shafts = np.flatnonzero(m.geom_contype == 32)
        thighs = [int(m.body(f"{side}_thigh").geomadr[0]) for side in ("left", "right")]
        knees_and_thighs = [(int(shaft), thigh) for shaft in shafts for thigh in thighs]
        hand_constraints = [m.equality(f"{side}_grasp").id for side in ("left", "right")]
        hand_force = np.zeros(m.nv)
        pole_z = [int(m.joint(f"{side}_pole_base").dofadr[0]) + 2 for side in ("left", "right")]
        down = np.array([0., 0., -1.])
    late_tick = round(8. / (HOLD * m.opt.timestep)) * HOLD
    for step in range(round(seconds / m.opt.timestep)):
        if step == late_tick and late_kick is not None:
            d.qvel[:2] += late_kick
            applied = True
        if step % HOLD == 0:
            rig.targets()
        mujoco.mj_step(m, d)
        for kind, side in set(leg_contacts(rig)):
            name = f"{kind}-{side}"
            event = events.setdefault(name, {"first_s": round(float(d.time), 6), "physics_ticks": 0})
            event["physics_ticks"] += 1
        if step % HOLD:
            continue
        feet, tips, grounded = rig.loads()
        if backward:
            hand_rows = ((d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
                         & np.isin(d.efc_id, hand_constraints))
            mujoco.mj_mulJacTVec(m, d, hand_force, np.where(hand_rows, d.efc_force, 0.))
            support = []
            for geom in rig.tips:
                shape = d.geom_xmat[geom].reshape(3, 3) @ np.diag(m.geom_size[geom])
                extreme = shape @ shape.T @ down
                support.append(d.geom_xpos[geom] + extreme / np.sqrt(extreme @ down))
            com_x = d.subtree_com[0, 0] - np.mean(support, axis=0)[0]
            clearance = min(mujoco.mj_geomDistance(m, d, shaft, thigh, 1., None)
                            for shaft, thigh in knees_and_thighs)
            samples.append((float(d.time), sum(feet), -sum(hand_force[pole_z]), 1000. * com_x, 1000. * clearance))
        lean = float(np.degrees(np.arccos(np.clip(d.xmat[rig.body, 8], -1., 1.))))
        peak = max(peak, lean)
        if track_share and sum(tips) > 1.:
            shares.append((float(d.time), tips[0] / sum(tips)))
        fell = grounded or lean > 38. or d.qpos[2] < rig.initial[2] - .26 or not np.isfinite(d.qpos).all()
        if fell:
            break
    result = {"kick_m_s": late_kick if late_kick is not None else start_kick,
              "kick_time_s": late_tick * m.opt.timestep if late_kick is not None else 0.,
              "kick_applied": applied,
              "end_s": round(float(d.time), 3), "fell": bool(fell),
              "peak_lean_deg": peak, "leg_contacts": events}
    if track_share:
        result["hold_left_share"] = float(np.mean([s for t, s in shares if 7.2 <= t <= 9.])) if d.time >= 9. else None
        result["last_1s_left_share"] = float(np.mean([s for t, s in shares if t >= seconds - 1.])) if not fell else None
    if samples:
        values = np.asarray(samples)
        last = values[values[:, 0] >= values[-1, 0] - 1.]
        shoe, hand, com = map(float, last[:, 1:4].mean(axis=0))
        result["backward_metrics"] = {"last_1s_shoe_N": shoe, "last_1s_shoe_fraction": shoe / rig.weight,
                                     "last_1s_hand_support_N": hand, "last_1s_com_x_from_caps_mm": com,
                                     "min_thigh_clearance_mm": float(values[:, 4].min())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--equilibrium", type=Path)
    source.add_argument("--controller", type=Path)
    parser.add_argument("--schedule", type=Path)
    parser.add_argument("--angle", type=float, default=.125)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output path")
    if args.equilibrium:
        result = audit(read(args.equilibrium))
    else:
        design = read(args.controller)
        if args.schedule:
            rig = ScheduledShift(design, args.angle, read(args.schedule)["knots"])
            result = trace(rig, (0., 0.), seconds=13., track_share=True)
        else:
            rig = LqrStanding(design)
            result = {"verify_cases": [trace(rig, kick) for kick in (*HELD_OUT, *STRESS)],
                      "late_kicks": [trace(rig, (0., 0.), kick, seconds=14.)
                                     for kick in ((-.03, 0.), (.03, 0.), (0., -.03), (0., .03))]}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
