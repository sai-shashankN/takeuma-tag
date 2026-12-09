"""Solve static double support on the v3 rig using its own contact and grip forces."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np


RIG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RIG))

import grip
from one_stilt import Problem as DampedEquilibrium
from standing_reset import MIRROR, MODEL, POSE, SIDES, Standing


GRIP = {"stiffness": 20., "damping": 1., "cap": 8.,
        "tilt_stiffness": 60., "tilt_damping": 4., "tilt_cap": 15.}


def shaft_pairs(rig):
    model = rig.model
    shafts = np.flatnonzero(model.geom_contype == 32)
    if len(shafts) != 2:
        raise ValueError("Expected two collidable shafts on the v3 model")
    pairs = []
    for side, shaft in zip(SIDES, shafts):
        for part in ("shin", "thigh", "shoe"):
            geom = (model.geom(f"{side}_shoe").id if part == "shoe" else
                    int(model.body(f"{side}_{part}").geomadr[0]))
            pairs.append((side, part, int(shaft), int(geom)))
    return tuple(pairs)


class StaticStance(DampedEquilibrium):
    def __init__(self, rig, seed, inverse=False, feet_fraction=None, pressure_band=False):
        super().__init__(rig, 0.)
        self.d = rig.data
        self.seed = seed
        self.pairs = shaft_pairs(rig)
        self.segment = np.zeros(6)
        self.joint_lo, self.joint_hi = self.m.jnt_range[self.m.actuator_trnid[:, 0]].T
        self.force = np.zeros(self.m.nv)
        self.pose_error = np.zeros(self.m.nv)
        self.wrench = np.zeros(6)
        self.inverse = inverse
        self.feet_fraction = feet_fraction
        self.pressure_band = pressure_band

    def inspect(self, q, u, inverse=False):
        m, d, rig = self.m, self.d, self.rig
        d.qpos[:], d.qvel[:], d.ctrl[:], d.qacc_warmstart[:] = q, 0., u, 0.
        mujoco.mj_forward(m, d)
        if inverse:
            actuator_force = d.qfrc_actuator.copy()
            d.qacc[:] = 0.
            mujoco.mj_inverse(m, d)
            self.force[:] = d.qfrc_inverse - actuator_force
        else:
            mujoco.mj_mulM(m, d, self.force, d.qacc)
        feet, tips, grounded = rig.loads()
        down = np.array([0., 0., -1.])
        support = []
        for tip in rig.tips:
            shape = d.geom_xmat[tip].reshape(3, 3) @ np.diag(m.geom_size[tip])
            extreme = shape @ shape.T @ down
            support.append(d.geom_xpos[tip] + extreme / np.sqrt(extreme @ down))
        midpoint = np.mean(support, axis=0)[:2]
        gaps = [mujoco.mj_geomDistance(m, d, shaft, geom, 1., self.segment)
                for _, _, shaft, geom in self.pairs]
        return np.asarray(feet), np.asarray(tips), d.subtree_com[0, :2] - midpoint, np.asarray(gaps), grounded

    def pressure_centres(self):
        m, d, rig = self.m, self.d, self.rig
        centres = []
        for pad, shoe, pole in zip(rig.pads, rig.shoes, rig.poles):
            basis = d.geom_xmat[pad].reshape(3, 3)
            normal = basis[:, 2]
            top = d.geom_xpos[pad] + m.geom_size[pad, 2] * normal
            grip_point = d.qpos[pole:pole + 3]
            axis = d.xmat[m.geom_bodyid[pad]].reshape(3, 3)[:, 2]
            pole_at_top = grip_point + axis * ((top - grip_point) @ normal / (axis @ normal))
            force_sum, moment = 0., 0.
            for i, c in enumerate(d.contact):
                a, b = c.geom1, c.geom2
                if (a, b) not in ((pad, shoe), (shoe, pad)):
                    continue
                mujoco.mj_contactForce(m, d, i, self.wrench)
                direction = self.wrench[:3] @ c.frame.reshape(3, 3)
                force = max(0., float(direction @ normal) * (1. if a == pad else -1.))
                rearward = (pole_at_top - c.pos) @ basis[:, 0]
                force_sum += force
                moment += force * rearward
            centres.append(moment / max(force_sum, 1.))
        return np.asarray(centres)

    def residual(self, q, u):
        feet, tips, com, gaps, _ = self.inspect(q, u, self.inverse)
        mujoco.mj_differentiatePos(self.m, self.pose_error, 1., self.seed, q)
        joints = q[self.rig.joints]
        limits = np.r_[np.maximum(self.lo - u, 0.) + np.maximum(u - self.hi, 0.),
                       np.maximum(self.joint_lo - joints, 0.) + np.maximum(joints - self.joint_hi, 0.)]
        feet_error = (np.maximum(150. - feet, 0.) if self.feet_fraction is None else
                      feet - self.feet_fraction * self.rig.weight / 2.)
        pressure = self.pressure_centres()
        pressure_goal = np.clip(pressure, .1205, .1395) if self.pressure_band else .130
        return np.r_[self.force,
                     (tips[0] - tips[1]) / 5., com / .003,
                     (pressure - pressure_goal) / .001,
                     feet_error / 5., np.maximum(250. - tips, 0.) / 5.,
                     np.maximum(.003 - gaps, 0.) / .001,
                     500. * limits, .2 * self.pose_error]

    def describe(self, q, u):
        feet, tips, com, gaps, grounded = self.inspect(q, u)
        d, m = self.d, self.m
        shafts = {pair[2] for pair in self.pairs}
        contacts = [{"body": m.body(m.geom_bodyid[opponent]).name, "distance_mm": 1000. * float(c.dist)}
                    for c in d.contact for a, opponent in ((c.geom1, c.geom2), (c.geom2, c.geom1)) if a in shafts]
        knee_gaps = {}
        for side, part, shaft, _ in self.pairs:
            if part != "shin":
                continue
            offset = d.xanchor[m.joint(f"{side}_knee").id] - d.geom_xpos[shaft]
            axis = d.geom_xmat[shaft].reshape(3, 3)[:, 2]
            closest = axis * np.clip(offset @ axis, -m.geom_size[shaft, 1], m.geom_size[shaft, 1])
            knee_gaps[side] = 1000. * float(np.linalg.norm(offset - closest) - m.geom_size[shaft, 0])
        return {
            "shoes_N": feet.tolist(), "tips_N": tips.tolist(),
            "left_tip_share": float(tips[0] / max(tips.sum(), 1.)),
            "shoe_cop_behind_shaft_mm": (1000. * self.pressure_centres()).tolist(),
            "whole_rig_com_from_midpoint_mm": (1000. * com).tolist(),
            "shaft_clearance_mm": {f"{side}_{part}": 1000. * gap
                                   for (side, part, _, _), gap in zip(self.pairs, gaps)},
            "shaft_contacts": contacts, "rider_floor_contact": grounded,
            "shaft_to_knee_joint_center_mm": knee_gaps,
            "max_generalized_force_residual": float(np.abs(self.force).max()),
            "max_accel": float(np.abs(d.qacc).max()), "max_velocity": float(np.abs(d.qvel).max()),
            "pitch_deg": float(np.degrees(np.arctan2(d.xmat[self.rig.body, 2], d.xmat[self.rig.body, 8]))),
            "control_margin_rad": float(np.minimum(u - self.lo, self.hi - u).min()),
            "grasp_error_mm": (1000. * np.linalg.norm(d.site_xpos[self.rig.palms] -
                                d.site_xpos[[m.site(f"{side}_grip").id for side in SIDES]], axis=1)).tolist(),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--seed", type=Path, help="warm start from a previous v3 force-balance fit")
    parser.add_argument("--inverse", action="store_true", help="balance actuator forces against zero-acceleration inverse dynamics")
    parser.add_argument("--feet-fraction", type=float, help="target total shoe load as a fraction of rider weight")
    parser.add_argument("--pressure-band", action="store_true", help="allow any pressure centre within the requested band")
    parser.add_argument("--load-steps", type=int, default=1,
                        help="approach the target through intermediate foot loads from a balanced seed")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new equilibrium output path")
    if args.load_steps < 1 or (args.load_steps > 1 and (not args.seed or args.feet_fraction is None)):
        parser.error("Load continuation needs a seed and a target foot load")
    grip.configure(GRIP)
    rig = Standing()
    q = rig.initial.copy()
    q[[2, *(address + 2 for address in rig.poles)]] -= .005 if args.inverse else .00053
    q[2] -= .0012 if args.inverse else .004
    u = np.r_[POSE, MIRROR * POSE]
    if args.seed:
        saved = json.loads(args.seed.read_text(encoding="utf-8"))
        if saved["model_sha256"] != hashlib.sha256(MODEL.read_bytes()).hexdigest():
            parser.error("Warm start must use the current approved model")
        q, u = np.asarray(saved["qpos"]), np.asarray(saved["ctrl"])
    problem = StaticStance(rig, q.copy(), args.inverse, args.feet_fraction, args.pressure_band)
    continuation = []
    if args.load_steps > 1:
        initial_load = sum(problem.describe(q, u)["shoes_N"]) / rig.weight
        targets = np.linspace(initial_load, args.feet_fraction, args.load_steps + 1)[1:]
        best = None
        for target in targets:
            problem.feet_fraction = target
            cost, q, u = problem.solve(q, u, iterations=args.iterations, log=lambda *args, **kwargs: None)
            stage = problem.describe(q, u)
            imbalance = stage["max_generalized_force_residual"]
            actual_load = sum(stage["shoes_N"]) / rig.weight
            continuation.append({"target": float(target), "actual": actual_load, "imbalance": imbalance})
            print(f"target {target:.4f}, actual {actual_load:.4f}, max imbalance {imbalance:.3g}", flush=True)
            if imbalance < .01 and abs(actual_load - target) < .001 and not stage["shaft_contacts"]:
                best = cost, q.copy(), u.copy()
            else:
                break
        if best is not None:
            cost, q, u = best
    else:
        cost, q, u = problem.solve(q, u, iterations=args.iterations)
    info = problem.describe(q, u)
    payload = {"source": "v3 static double support", "inverse_fit": args.inverse, "feet_fraction_target": args.feet_fraction,
               "model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
               "twist_grip": GRIP, "cost": cost, "qpos": q.tolist(), "ctrl": u.tolist(), "summary": info}
    if continuation:
        payload["load_continuation"] = continuation
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
