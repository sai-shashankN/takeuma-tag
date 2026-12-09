"""Solve and check static double-support weight-transfer knots on the approved rig."""

import argparse
from itertools import product
from pathlib import Path
import sys
import json

import mujoco
import numpy as np


HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2])]

import grip
from contact_geometry import cap_floor_clearance, cap_floor_point
from continuous_train import read
from solve_equilibrium import GRIP, StaticStance
from standing_reset import Standing


class StaticShift(StaticStance):
    def __init__(self, rig, seat_margin=0.):
        super().__init__(rig, rig.initial)
        m = self.m
        self.dofs = m.jnt_dofadr[m.actuator_trnid[:, 0]]
        self.authority = m.actuator_gainprm[:, 0] * m.actuator_gear[:, 0]
        self.free_force = np.setdiff1d(np.arange(m.nv), self.dofs)
        self.allowed = {frozenset(pair) for pair in zip(rig.shoes, rig.pads)}
        self.allowed |= {frozenset((rig.floor, t)) for t in rig.tips}
        self.seat_margin = seat_margin
        self.total = m.body_subtreemass[0] * abs(m.opt.gravity[2])
        self.grasp_ids = [m.site(f"{side}_grip").id for side in ("left", "right")]

    def unwanted(self):
        return [c for c in self.d.contact if frozenset((c.geom1, c.geom2)) not in self.allowed]

    def seating(self):
        """Keep the four corners of the sole/board overlap in compression."""
        m, d = self.m, self.d
        penalties = []
        for shoe, pad in zip(self.rig.shoes, self.rig.pads):
            block = d.geom_xmat[pad].reshape(3, 3)
            foot = d.geom_xmat[shoe].reshape(3, 3)
            bottom = d.geom_xpos[shoe] - foot[:, 2] * m.geom_size[shoe, 2]
            centre = block.T @ (bottom - d.geom_xpos[pad])
            orientation = block.T @ foot
            half = m.geom_size[shoe]
            corners = np.asarray([centre + orientation[:, :2] @ (half[:2] * sign)
                                  for sign in map(np.asarray, product((-1, 1), repeat=2))])
            low = np.maximum(corners[:, :2].min(axis=0), -m.geom_size[pad, :2])
            high = np.minimum(corners[:, :2].max(axis=0), m.geom_size[pad, :2])
            normal = orientation[:, 2]
            for x, y in product(*zip(low, high)):
                height = centre[2] - (np.array([x, y]) - centre[:2]) @ normal[:2] / normal[2]
                penalties.append(max(0., self.seat_margin + height - m.geom_size[pad, 2]) / .00015)
        return penalties

    def residual_for(self, q, u, target):
        feet, tips, _, gaps, _ = self.inspect(q, u, inverse=True)
        requested = u + self.force[self.dofs] / self.authority
        pressure = self.pressure_centres()[0]
        joint = q[self.rig.joints]
        limits = np.r_[np.maximum(self.lo - requested, 0.) + np.maximum(requested - self.hi, 0.),
                       np.maximum(self.joint_lo - joint, 0.) + np.maximum(joint - self.joint_hi, 0.)]
        grasp = self.d.site_xpos[self.rig.palms] - self.d.site_xpos[self.grasp_ids]
        return np.r_[self.force[self.free_force],
                     (tips - self.total * np.array([target, 1. - target])),
                     np.maximum(20. - feet, 0.), (pressure - np.clip(pressure, .115, .145)) / .001,
                     np.maximum(.002 - gaps, 0.) / .0003, 1000. * limits,
                     (np.maximum(np.linalg.norm(grasp, axis=1) - .0015, 0.) / .0002),
                     self.seating() if self.seat_margin else []], requested

    def fit(self, q, u, target, count, radius=.025):
        m = self.m
        # Keep the world x/y frame anchored at the left pole translation.
        translation = int(m.joint("left_pole_base").dofadr[0])
        basis = np.delete(np.eye(m.nv), [translation, translation + 1], axis=1)
        columns = (basis * 1e-6).T
        eye = np.eye(basis.shape[1])

        def moved(pose, dq):
            result = pose.copy()
            mujoco.mj_integratePos(m, result, dq, 1.)
            return result

        damping = .01
        for _ in range(count):
            r, requested = self.residual_for(q, u, target)
            cost = float(r @ r)
            if np.abs(r).max() < 3e-5:
                return q, requested
            jac = np.column_stack([(self.residual_for(moved(q, col), u, target)[0] -
                                    self.residual_for(moved(q, -col), u, target)[0]) / 2e-6
                                   for col in columns])
            normal, grad = jac.T @ jac, jac.T @ r
            for _ in range(13):
                step = np.linalg.solve(normal + damping * eye, -grad)
                step *= min(1., radius / max(np.abs(step).max(), 1e-12))
                candidate = moved(q, basis @ step)
                proposal, _ = self.residual_for(candidate, u, target)
                if proposal @ proposal < cost and not self.unwanted():
                    q = candidate
                    damping = max(1e-6, damping / 3.)
                    break
                damping *= 8.
            else:
                break
        return q, self.residual_for(q, u, target)[1]

    def inspect_knot(self, q, u, target):
        info = self.describe(q, u)
        m, d = self.m, self.d
        hand_force = np.zeros(m.nv)
        hand_loads = []
        for side in ("left", "right"):
            eq = m.equality(f"{side}_grasp").id
            row = (d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == eq)
            mujoco.mj_mulJacTVec(m, d, hand_force, np.where(row, d.efc_force, 0.))
            dof = m.joint(f"{side}_pole_base").dofadr[0]
            hand_loads.append(float(-hand_force[dof + 2]))
        centre = d.subtree_com[0] - cap_floor_point(m, d, self.rig.tips[0], self.rig.floor)
        info.update(share=target, hand_support_N=hand_loads,
                    com_from_left_cap_mm=(centre[:2] * 1000.).tolist(),
                    extra_contacts=[(m.geom(c.geom1).name, m.geom(c.geom2).name) for c in self.unwanted()],
                    joint_margin_rad=float(np.minimum(q[self.rig.joints] - self.joint_lo,
                                                     self.joint_hi - q[self.rig.joints]).min()))
        passed = (info["max_generalized_force_residual"] <= 1e-4 and min(info["shoes_N"]) >= 1.
                  and .115 <= info["shoe_cop_behind_shaft_mm"][0] / 1000. <= .145
                  and abs(info["left_tip_share"] - target) < .0005 and not info["extra_contacts"]
                  and info["joint_margin_rad"] >= 0. and info["control_margin_rad"] >= 0.
                  and max(info["grasp_error_mm"]) <= 1.5)
        return {"passed": passed, "qpos": q.tolist(), "ctrl": u.tolist(), **info}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--equilibrium", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--radius", type=float, default=.025)
    parser.add_argument("--seat-margin", type=float, default=0.)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output path")
    seed = read(args.equilibrium)
    grip.configure(GRIP)
    rig = Standing()
    m, d = rig.model, rig.data
    d.qpos[:] = rig.initial
    mujoco.mj_kinematics(m, d)
    mount = [cap_floor_clearance(m, d, i, rig.floor) for i in rig.tips]
    print(f"Mount signed cap clearance L/R (m): {mount[0]:.3e}, {mount[1]:.3e}", flush=True)
    solver = StaticShift(rig, args.seat_margin)
    q, u = (np.asarray(seed[key]) for key in ("qpos", "ctrl"))
    knots = [solver.inspect_knot(q, u, .5)]
    if args.resume:
        knots = read(args.resume)["knots"]
        q, u = (np.asarray(knots[-1][key]) for key in ("qpos", "ctrl"))
    failure = None
    for percent in range(round(knots[-1]["share"] * 100) + 5, 101, 5):
        for share in np.linspace(knots[-1]["share"], percent / 100., args.substeps + 1)[1:]:
            q, u = solver.fit(q, u, share, 130, radius=args.radius)
        row = solver.inspect_knot(q, u, percent / 100.)
        print(percent, row["passed"], row["left_tip_share"], row["max_generalized_force_residual"],
              row["shoes_N"], row["shoe_cop_behind_shaft_mm"], row["extra_contacts"], flush=True)
        if not row["passed"]:
            failure = row
            break
        knots.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump({"knots": knots, "first_failure": failure, "mount_clearance_m": mount}, stream, indent=2)


if __name__ == "__main__":
    main()
