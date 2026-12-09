"""v3.3 standing equilibrium: symmetric, 88.5% of rider weight on the shoes, shoe CoP in --band behind the shaft
(default 95-125 mm: between ball ~86 mm and arch ~140 mm with the toe at the pole), CoM over the caps, soles seated FLAT on the blocks (no edge pivoting), and the shoe allowed
to sit at the toe brace (0.2-1 mm from its shaft) while legs keep >=5 mm. Based on round2/solve_load.py.
2026-12-08."""
import argparse, json, sys
from pathlib import Path
import mujoco, numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2]), str(HERE.parent / "standing-v3.2" / "round2")]
import grip
from solve_equilibrium import GRIP, StaticStance
from standing_reset import Standing
from solve_load import symmetry


def seat_tilt(problem):
    d, rig = problem.d, problem.rig
    out = []
    for shoe, pad in zip(rig.shoes, rig.pads):
        rel = d.geom_xmat[pad].reshape(3, 3).T @ d.geom_xmat[shoe].reshape(3, 3)
        out += [rel[2, 1], rel[2, 0]]   # roll and pitch of the sole relative to the block top
    return np.asarray(out)


def fit(problem, q, u, target, basis, iterations, min_gap, max_gap, band):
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
                  (pressure - np.clip(pressure, *band)) / .0002,
                  seat_tilt(problem) / .0002,
                  np.maximum(min_gap - gaps, 0.) / .0002, np.maximum(gaps - max_gap, 0.) / .0002, 2000. * limits]
        return r, requested

    def moved(pose, step):
        trial = pose.copy(); mujoco.mj_integratePos(problem.m, trial, basis @ step, 1.); return trial

    damping = .01
    for _ in range(iterations):
        r, requested = residual(q); cost = r @ r
        if np.abs(r).max() < 3e-5:
            return cost, q, requested
        cols = np.eye(basis.shape[1]) * 1e-6
        jac = np.column_stack([(residual(moved(q, c))[0] - residual(moved(q, -c))[0]) / 2e-6 for c in cols])
        normal, gradient = jac.T @ jac, jac.T @ r
        for _ in range(15):
            step = np.linalg.solve(normal + damping * np.eye(len(gradient)), -gradient)
            step *= min(1., .02 / max(np.abs(step).max(), 1e-12))
            trial = moved(q, step); prop, _ = residual(trial)
            if prop @ prop < cost:
                q = trial; damping = max(damping / 3., 1e-6); break
            damping *= 8.
        else:
            break
    r, requested = residual(q)
    return float(r @ r), q, requested


def rig_model_path():
    import standing_reset
    return standing_reset.MODEL


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--target", type=float, default=.885); p.add_argument("--band", type=float, nargs=2, default=(.095, .125)); p.add_argument("--iterations", type=int, default=130); p.add_argument("--grip", type=float, nargs=3, default=(200., 4., 15.)); p.add_argument("--steps", type=int, default=20)
    a = p.parse_args()
    if a.out.exists(): p.error("Use a fresh output path")
    seed = json.loads(a.seed.read_text(encoding="utf-8"))
    config = {**GRIP, "stiffness": a.grip[0], "damping": a.grip[1], "cap": a.grip[2]}
    grip.configure(config)
    rig = Standing()
    q, u = (np.asarray(seed[k]) for k in ("qpos", "ctrl"))
    problem = StaticStance(rig, q.copy())
    min_gap = np.array([.0002 if part == "shoe" else .005 for _, part, _, _ in problem.pairs])
    max_gap = np.array([.001 if part == "shoe" else 1e3 for _, part, _, _ in problem.pairs])   # toe stays at the brace
    basis = symmetry(rig)
    start = sum(problem.describe(q, u)["shoes_N"]) / rig.weight
    history = []
    for target in np.linspace(start, a.target, a.steps + 1)[1:]:
        cost, q, u = fit(problem, q, u, target, basis, a.iterations, min_gap, max_gap, a.band)
        s = problem.describe(q, u); problem.inspect(q, u)
        history.append({"target": float(target), "cost": float(cost), "load_fraction": sum(s["shoes_N"]) / rig.weight,
                        "imbalance": s["max_generalized_force_residual"],
                        "seat_tilt_deg": np.degrees(seat_tilt(problem)).round(3).tolist()})
        print(history[-1], flush=True)
    payload = {**seed, "summary": s, "qpos": q.tolist(), "ctrl": u.tolist(), "cost": float(cost),
               "load_fit_history": history, "source": "v3.3 symmetric flat-seat inverse equilibrium (solve_v33.py)",
               "twist_grip": config, "model_sha256": __import__("hashlib").sha256(Path(rig_model_path()).read_bytes()).hexdigest()}
    with a.out.open("x", encoding="utf-8") as f: json.dump(payload, f, indent=2)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
