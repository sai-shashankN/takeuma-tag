"""Solve for a true single-support equilibrium: standing on the left stilt with the right pole held up
(decision 13).

The single-support gains of single_support.py stabilized only the state they were designed at, and in replay
they chased the double-support schedule reference (extrapolated past the last knot), which is not an
equilibrium on one stilt. Here the stance itself is solved first, as the standing LQR v3 was built at a
settled equilibrium:

  variables  pose (all 34 tangent directions, so arms, legs, rider and both poles may adjust) and the 16
             position-actuator commands;
  residual   forward-dynamics accelerations at zero velocity (MuJoCo's own contact, grip and friction model,
             so static friction counts), plus penalties for right-tip clearance < 5 mm, either shoe < 30 N,
             any right-tip contact, and commands outside their ranges;
  method     damped Gauss-Newton with finite-difference Jacobians, from recorded single-support frames.

Then (step 2 of the decision) an LQR is designed at the solved pose and commands and the stance is held for
1 s from nominal and from two small opposing lateral pushes.

    python rig/one_stilt.py solve
    python rig/one_stilt.py hold
"""

import argparse
import math
from pathlib import Path

import mujoco
import numpy as np

from continuous_train import read, write
from pole_lift import FOLDER
from single_support import Tape, cost, dare
from standing_lqr import HOLD
from tvlqr_lift import tick_dynamics

OUT = FOLDER / "one-stilt.json"


class Problem:
    def __init__(self, rig, rest_z):
        self.rig, self.m = rig, rig.model
        self.d = mujoco.MjData(self.m)
        self.rest_z = rest_z
        self.lo, self.hi = self.m.actuator_ctrlrange.T

    def evaluate(self, q, u):
        m, d, rig = self.m, self.d, self.rig
        d.qpos[:], d.qvel[:], d.ctrl[:] = q, 0., u
        mujoco.mj_forward(m, d)
        feet, tips, _ = rig.loads()  # uses rig.data: copy the state there
        return d

    def loads(self):
        rig, d = self.rig, self.d
        rd = rig.data
        rd.qpos[:], rd.qvel[:], rd.ctrl[:] = d.qpos, d.qvel, d.ctrl
        mujoco.mj_forward(rig.model, rd)
        return rig.loads()

    def residual(self, q, u):
        m, d = self.m, self.d
        d.qpos[:], d.qvel[:], d.ctrl[:] = q, 0., u
        mujoco.mj_forward(m, d)
        feet, tips, _ = self.loads()
        clear = float(d.geom_xpos[self.rig.tips[1], 2]) - self.rest_z
        force = np.zeros(m.nv)
        mujoco.mj_mulM(m, d, force, d.qacc)
        # Unbalanced generalized force (N or N m), not acceleration: a pole's twist has almost no inertia, so a
        # negligible torque showed up as rad/s^2 that dominated an acceleration residual.
        r = [force / 2.]
        r.append([30. * max(0., .005 - clear) / .005])       # right tip >= 5 mm above its resting height
        r.append([max(0., 30. - f) / 10. for f in feet])     # both shoes loaded
        r.append([tips[1] / 10.])                            # no right-tip load
        r.append(10. * (np.maximum(0., u - self.hi) + np.maximum(0., self.lo - u)))
        return np.concatenate([np.ravel(x) for x in r])

    def pack(self, q, u, dx):
        q2 = q.copy()
        mujoco.mj_integratePos(self.m, q2, dx[:self.m.nv], 1.)
        return q2, u + dx[self.m.nv:]

    def solve(self, q, u, iterations=60, damping=1e-2, log=print):
        n = self.m.nv + self.m.nu
        best = None
        for it in range(iterations):
            r0 = self.residual(q, u)
            cost0 = float(r0 @ r0)
            if best is None or cost0 < best[0]:
                best = (cost0, q.copy(), u.copy())
            jac = np.zeros((r0.size, n))
            for i in range(n):
                dx = np.zeros(n)
                dx[i] = 1e-6 if i < self.m.nv else 1e-5
                q2, u2 = self.pack(q, u, dx)
                jac[:, i] = (self.residual(q2, u2) - r0) / dx[i]
            lam, improved = damping, False
            for _ in range(12):
                step = -np.linalg.solve(jac.T @ jac + lam * np.eye(n), jac.T @ r0)
                q2, u2 = self.pack(q, u, step)
                r2 = self.residual(q2, u2)
                if r2 @ r2 < cost0:
                    q, u, improved = q2, u2, True
                    damping = max(lam / 3, 1e-6)
                    break
                lam *= 10
            if it % 5 == 0 or not improved:
                d = self.d
                self.residual(q, u)
                log(f"  iter {it}: cost {cost0:.4g}, max |qacc| {np.abs(d.qacc).max():.3g}, damping {lam:.1e}", flush=True)
            if not improved or cost0 < 1e-10:
                break
        return best


def describe(problem, q, u):
    d = problem.d
    r = problem.residual(q, u)
    feet, tips, _ = problem.loads()
    m, rig = problem.m, problem.rig
    mujoco.mj_subtreeVel(m, d)
    com = d.subtree_com[0]
    left = d.geom_xpos[rig.tips[0]]
    return {"cost": round(float(r @ r), 6), "max_qacc": round(float(np.abs(d.qacc).max()), 4),
            "free_qacc_max": round(float(np.abs(d.qacc[[*range(6), *range(22, 34)]]).max()), 4),
            "max_force_imbalance": round(float(np.abs(r[:m.nv]).max() * 2.), 3),
            "right_tip_clear_mm": round(1000 * (float(d.geom_xpos[rig.tips[1], 2]) - problem.rest_z), 2),
            "shoes_N": [round(f, 1) for f in feet], "tips_N": [round(f, 1) for f in tips],
            "com_minus_left_tip_mm": [round(1000 * float(com[i] - left[i]), 1) for i in (0, 1)],
            "rider_lean_deg": round(math.degrees(math.acos(min(1., d.xmat[rig.body, 8]))), 2),
            "ctrl_margin_min": round(float(np.min(np.minimum(u - problem.lo, problem.hi - u))), 4)}


def setup(args):
    design, meta = read(args.controller), read(args.schedule)
    rig = Tape(design, meta["knots"], clearance=0., push=args.push, push_rise=.25, wait=.8)
    return design, meta, rig


def solve(args):
    design, meta, rig = setup(args)
    rig.run(None, 9.2)
    rest = min(r["right_z"] for r in rig.tape if r["time"] < 8.)
    problem = Problem(rig, rest)
    results = []
    for at in args.start:
        r0 = min(rig.tape, key=lambda r: abs(r["time"] - at))
        if args.resume:
            saved = read(args.output)
            r0 = dict(r0, qpos=np.asarray(saved["qpos"]), ctrl=np.asarray(saved["ctrl"]))
        print(f"start from the recorded frame at {r0['time']:.3f} s: {describe(problem, r0['qpos'], r0['ctrl'])}", flush=True)
        cost0, q, u = problem.solve(r0["qpos"].copy(), r0["ctrl"].copy(), args.iterations)
        info = describe(problem, q, u)
        print(f"solved from {r0['time']:.3f} s: {info}", flush=True)
        results.append((cost0, r0["time"], q, u, info))
    cost0, at, q, u, info = min(results, key=lambda x: x[0])
    write(args.output, {"controller": str(args.controller).replace("\\", "/"), "push": args.push, "start_s": at,
                        "rest_z": rest, "summary": info, "qpos": q.tolist(), "ctrl": u.tolist()})
    print(f"saved {args.output}")


def hold(args):
    design, meta, rig = setup(args)
    sol = read(args.output)
    m = rig.model
    q0, u0 = np.asarray(sol["qpos"]), np.asarray(sol["ctrl"])
    scratch = mujoco.MjData(m)
    a, b = tick_dynamics(m, scratch, q0, np.zeros(m.nv), u0, np.zeros(m.nv), 0.)
    print(f"open-loop max |eig| at the stance {np.abs(np.linalg.eigvals(a)).max():.4f}")
    k, its = dare(a, b, cost(rig, q0, design, args.yaw, args.sway), np.eye(m.nu) * design["effort_weight"])
    print(f"LQR: {its} Riccati iterations, max |K| {np.abs(k).max():.1f}, closed-loop max |eig| "
          f"{np.abs(np.linalg.eigvals(a - b @ k)).max():.4f}")
    problem = Problem(rig, sol["rest_z"])
    d = mujoco.MjData(m)
    dq = np.zeros(m.nv)
    outcomes = []
    for push in (0., args.kick, -args.kick):
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.ctrl[:] = q0, u0
        d.qvel[1] = push  # lateral rider velocity
        mujoco.mj_forward(m, d)
        lean0, worst, touched, shoe_min = None, 0., False, 1e9
        for tick in range(int(round(args.seconds / (HOLD * m.opt.timestep)))):
            mujoco.mj_differentiatePos(m, dq, 1., q0, d.qpos)
            d.ctrl[:] = np.clip(u0 + np.clip(-k @ np.r_[dq, d.qvel], -.3, .3), problem.lo, problem.hi)
            for _ in range(HOLD):
                mujoco.mj_step(m, d)
            rd = rig.data
            rd.qpos[:], rd.qvel[:] = d.qpos, d.qvel
            mujoco.mj_forward(m, rd)
            feet, tips, _ = rig.loads()
            lean = math.degrees(math.acos(min(1., d.xmat[rig.body, 8])))
            lean0 = lean if lean0 is None else lean0
            worst = max(worst, lean)
            touched |= tips[1] > 5.
            shoe_min = min(shoe_min, *feet)
        outcome = {"push_m_s": push, "lean_start_deg": round(lean0, 2), "lean_max_deg": round(worst, 2),
                   "lean_end_deg": round(lean, 2), "right_tip_touched": touched, "shoe_min_N": round(shoe_min, 1),
                   "ok": bool(worst < lean0 + 3. and not touched and shoe_min > 0.)}
        print(outcome, flush=True)
        outcomes.append(outcome)
    sol["hold"] = {"seconds": args.seconds, "yaw_rate_weight": args.yaw, "sway_weight": args.sway, "outcomes": outcomes}
    sol["gain"] = np.c_[k, np.zeros((m.nu, 2))].tolist()
    write(args.output, sol)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("solve", "hold"))
    parser.add_argument("--controller", type=Path, default=FOLDER.parent / "standing-lqr-grip3" / "lqr-controller.json")
    parser.add_argument("--schedule", type=Path, default=FOLDER.parent / "weight-transfer" / "schedule-left-grip3-fine.json")
    parser.add_argument("--push", type=float, default=.04)
    parser.add_argument("--start", type=float, nargs="+", default=[8.40, 8.50])
    parser.add_argument("--resume", action="store_true", help="start from the saved solution instead")
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--yaw", type=float, default=100.)
    parser.add_argument("--sway", type=float, default=1e4)
    parser.add_argument("--kick", type=float, default=.03)
    parser.add_argument("--seconds", type=float, default=1.)
    args = parser.parse_args()
    (solve if args.mode == "solve" else hold)(args)


if __name__ == "__main__":
    main()
