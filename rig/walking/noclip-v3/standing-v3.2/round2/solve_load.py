"""Find a symmetric equilibrium with the specified higher shoe load."""

import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np


HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[3])]

import grip
from solve_equilibrium import GRIP, StaticStance
from standing_reset import MIRROR, Standing


def symmetry(rig):
    m = rig.model
    identity = np.eye(m.nv)
    motion = [identity[2], identity[4]]
    ids = m.jnt_dofadr[m.actuator_trnid[:, 0]]
    for left, right, sign in zip(ids[:8], ids[8:], MIRROR):
        motion.append(identity[left] + sign * identity[right])
    left, right = (int(m.joint(f"{side}_pole_base").dofadr[0]) for side in ("left", "right"))
    for i, sign in enumerate((1., -1., 1., -1., 1., -1.)):
        motion.append(identity[left + i] + sign * identity[right + i])
    return np.asarray(motion).T


def fit(problem, q, u, target, basis, iterations):
    j = problem.m.actuator_trnid[:, 0]
    dofs = problem.m.jnt_dofadr[j]
    authority = problem.m.actuator_gainprm[:, 0] * problem.m.actuator_gear[:, 0]
    force_dofs = np.setdiff1d(np.arange(problem.m.nv), dofs)
    weight = problem.rig.weight

    def residual(pose):
        feet, tips, com, gaps, _ = problem.inspect(pose, u, inverse=True)
        requested = u + problem.force[dofs] / authority
        pressure = problem.pressure_centres()
        limits = np.maximum(problem.lo - requested, 0.) + np.maximum(requested - problem.hi, 0.)
        r = np.r_[problem.force[force_dofs], (feet - target * weight / 2.),
                  (tips[0] - tips[1]) / 5., com / .0005,
                  (pressure - np.clip(pressure, .1201, .1399)) / .0002,
                  np.maximum(.005 - gaps, 0.) / .0002, 2000. * limits]
        return r, requested

    def moved(pose, step):
        trial = pose.copy()
        mujoco.mj_integratePos(problem.m, trial, basis @ step, 1.)
        return trial

    damping = .01
    for _ in range(iterations):
        r, requested = residual(q)
        cost = r @ r
        if np.abs(r).max() < 3e-5:
            return cost, q, requested
        columns = np.eye(basis.shape[1]) * 1e-6
        jac = np.column_stack([(residual(moved(q, col))[0] - residual(moved(q, -col))[0]) / 2e-6
                               for col in columns])
        normal, gradient = jac.T @ jac, jac.T @ r
        for _ in range(15):
            step = np.linalg.solve(normal + damping * np.eye(len(gradient)), -gradient)
            step *= min(1., .02 / max(np.abs(step).max(), 1e-12))
            trial = moved(q, step)
            proposal, _ = residual(trial)
            if proposal @ proposal < cost:
                q = trial
                damping = max(damping / 3., 1e-6)
                break
            damping *= 8.
        else:
            break
    r, requested = residual(q)
    return float(r @ r), q, requested


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, default=HERE.parent / "equilibrium-load-continuation.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output path")
    seed = json.loads(args.seed.read_text(encoding="utf-8"))
    grip.configure(GRIP)
    rig = Standing()
    q, u = (np.asarray(seed[key]) for key in ("qpos", "ctrl"))
    problem = StaticStance(rig, q.copy())
    basis = symmetry(rig)
    start = sum(problem.describe(q, u)["shoes_N"]) / rig.weight
    history = []
    for target in np.linspace(start, .89, 21)[1:]:
        cost, q, u = fit(problem, q, u, target, basis, iterations=130)
        summary = problem.describe(q, u)
        history.append({"target": float(target), "cost": float(cost),
                        "load_fraction": sum(summary["shoes_N"]) / rig.weight,
                        "imbalance": summary["max_generalized_force_residual"]})
        print(history[-1], flush=True)
    payload = {**seed, "summary": summary, "qpos": q.tolist(), "ctrl": u.tolist(), "cost": float(cost),
               "load_fit_history": history, "source": "v3.2 symmetric higher-load inverse equilibrium"}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
