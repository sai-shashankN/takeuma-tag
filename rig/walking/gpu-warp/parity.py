"""Open-loop action-replay parity: C MuJoCo (mj_step) vs MuJoCo Warp, Takeuma v4.1.

Every sequence starts from the v4.1 mount pose (plan-cache.pkl q0/u0, zero velocity), holds each control row for one
12 ms tick (six 2 ms physics steps) and logs, per tick: root position and tilt, both cap (pole-tip) positions and their
horizontal slip, cap normal forces and shoe-on-footrest normal forces. All sequences run as parallel Warp worlds.

The CPU side is the reference and is never modified: the v4.1 XML with the solver settings the step work uses
(iterations 60, ls_iterations 4). Solver overrides given on the command line apply to the Warp side only, unless
--cpu-same is passed.

    python parity.py                         # default run, writes parity-default.json
    python parity.py --iterations 10 --ls-iterations 4 --tag it10
"""

import argparse
import json
import pickle
import time
from pathlib import Path

import mujoco
import numpy as np
import warp as wp
import mujoco_warp as mjw

HERE = Path(__file__).resolve().parent
RIG = HERE.parents[1]
V4 = RIG / "walking" / "v4"
MODEL = RIG / "takeuma_v4.1.xml"
MODELS = {"v4.1": (RIG / "takeuma_v4.1.xml", None), "v4.2": (RIG / "takeuma_v4.2.xml", V4 / "mount-v4.2.json")}
SUBSTEPS = 6
SIDES = ("left", "right")
CPU_ITERATIONS, CPU_LS_ITERATIONS = 60, 4   # what the v4 step work runs with (review_v4.LS_ITERATIONS)

# divergence thresholds (first tick a channel exceeds its threshold is reported)
THRESH = {
    "shoe_N": 10.0,      # N, shoe-on-footrest normal force per side
    "cap_N": 20.0,       # N, cap normal force per side
    "root_mm": 5.0,      # mm, root position
    "tilt_deg": 0.5,     # deg, torso tilt from vertical
    "cap_mm": 2.0,       # mm, cap centre position per side
    "slip_mm": 1.0,      # mm, horizontal cap slip since tick 0 per side
    "strap_N": 10.0,     # N, weld (strap) force along the pad normal per side (v4.2 only)
}


# ------------------------------------------------------------------ measurements (same as ReviewRig.loads())
class Probe:
    def __init__(self, m):
        self.m = m
        self.floor = m.geom("floor").id
        self.tips, self.shoes, self.pads, self.shafts = (
            [m.geom(f"{side}_{suffix}").id for side in SIDES] for suffix in ("tip", "shoe", "peg", "shaft"))
        self.wrench = np.zeros(6)
        self.straps = [m.equality(f"{side}_strap").id for side in SIDES] if m.neq else []

    def strap(self, d):
        """Weld force on each foot projected on the pad normal (as step_event.strap_loads)."""
        out = np.zeros(2)
        for side, eq in enumerate(self.straps):
            rows = np.flatnonzero((d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == eq))
            if len(rows) != 6:
                raise RuntimeError(f"expected 6 weld rows, got {len(rows)}")
            out[side] = d.efc_force[rows[:3]] @ d.geom_xmat[self.pads[side]].reshape(3, 3)[:, 2]
        return out

    def loads(self, d):
        shoe, cap = np.zeros(2), np.zeros(2)
        n_shoe = np.zeros(2, int)
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom[0]), int(c.geom[1])   # get_data_into fills contact.geom, not geom1/geom2
            pair = {g1, g2}
            for side in range(2):
                if pair == {self.shoes[side], self.pads[side]}:
                    mujoco.mj_contactForce(self.m, d, i, self.wrench)
                    frame = d.geom_xmat[self.pads[side]].reshape(3, 3)
                    f = float(self.wrench[:3] @ c.frame.reshape(3, 3) @ frame[:, 2])
                    shoe[side] += max(0., f if g1 == self.pads[side] else -f)
                    n_shoe[side] += 1
                elif pair == {self.tips[side], self.floor}:
                    mujoco.mj_contactForce(self.m, d, i, self.wrench)
                    cap[side] += abs(self.wrench[:3] @ c.frame.reshape(3, 3)[:, 2])
        return shoe, cap, n_shoe

    def record(self, d):
        shoe, cap, n_shoe = self.loads(d)
        z = np.zeros(9)
        mujoco.mju_quat2Mat(z, d.qpos[3:7])
        tilt = np.degrees(np.arccos(np.clip(z[8], -1., 1.)))
        return dict(root=d.qpos[:3].copy(), tilt=tilt, caps=d.geom_xpos[self.tips].copy(), shoe=shoe, cap=cap,
                    strap=self.strap(d),
                    n_shoe=n_shoe, ncon=d.ncon, nefc=d.nefc)


# ------------------------------------------------------------------ control sequences
def spline_sequence(u0, lo, hi, ticks, seed, amp, knot_every=12):
    rng = np.random.default_rng(seed)
    nk = ticks // knot_every + 2
    knots = rng.normal(0., amp, (nk, len(u0)))
    knots[0] = 0.                                        # start exactly at u0
    tk = np.arange(nk) * knot_every
    t = np.arange(ticks)
    # Catmull-Rom style: cubic Hermite with finite-difference slopes
    out = np.empty((ticks, len(u0)))
    slope = np.gradient(knots, tk, axis=0)
    for j, tt in enumerate(t):
        k = min(int(tt // knot_every), nk - 2)
        h = tk[k + 1] - tk[k]
        s = (tt - tk[k]) / h
        h00, h10, h01, h11 = 2*s**3 - 3*s**2 + 1, s**3 - 2*s**2 + s, -2*s**3 + 3*s**2, s**3 - s**2
        out[j] = h00*knots[k] + h10*h*slope[k] + h01*knots[k+1] + h11*h*slope[k+1]
    return np.clip(u0 + out, lo, hi)


def sequences(m, u0, ticks, n_spline):
    lo, hi = m.actuator_ctrlrange.T
    seqs = {"hold_u0": np.tile(u0, (ticks, 1))}
    for s in range(n_spline):
        seqs[f"spline_s{s}_a0.03"] = spline_sequence(u0, lo, hi, ticks, seed=100 + s, amp=.03)
    seqs["spline_s9_a0.08"] = spline_sequence(u0, lo, hi, ticks, seed=109, amp=.08)
    # recorded v4.1 step controls, replayed as offsets from this model's mount controls
    for name, f in (("step_part1_ref", "step-part1/step-reference.npz"),
                    ("step_part3_teacher", "step-part3/teacher-reference.npz")):
        u = np.load(V4 / f)["u"]
        seqs[name] = np.clip(u0 + (u - u[0]), lo, hi)
    return seqs


# ------------------------------------------------------------------ runners
def load_model(xml, iterations, ls_iterations, solver=None, no_nativeccd=False):
    m = mujoco.MjModel.from_xml_path(str(xml))
    m.opt.iterations, m.opt.ls_iterations = iterations, ls_iterations
    if solver is not None:
        m.opt.solver = solver
    if no_nativeccd:   # Warp: box-box through the primitive collider (C MuJoCo always uses mjc_BoxBox for box-box)
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_NATIVECCD
    return m


def initial_data(m, q0, u0):
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:], d.ctrl[:], d.qacc_warmstart[:] = q0, 0., u0, 0.
    mujoco.mj_forward(m, d)
    return d


def run_cpu(m, q0, u0, seq, probe, perturb=0.):
    d = initial_data(m, q0, u0)
    if perturb:   # sensitivity floor: N(0, perturb) on every hinge angle, fixed seed
        d.qpos[7:] += np.random.default_rng(7).normal(0., perturb, m.nq - 7)
        mujoco.mj_forward(m, d)
    rec = []
    for u in seq:
        d.ctrl[:] = u
        for _ in range(SUBSTEPS):
            mujoco.mj_step(m, d)
        rec.append(probe.record(d))
    return rec


def run_warp(mjm, q0, u0, seqs, probe, nconmax, njmax):
    names = list(seqs)
    T = max(len(s) for s in seqs.values())
    U = np.stack([np.concatenate([s, np.tile(s[-1], (T - len(s), 1))]) for s in seqs.values()])  # (W,T,nu)
    W = len(names)
    d0 = initial_data(mjm, q0, u0)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, d0, nworld=W, nconmax=nconmax, njmax=njmax)
    host = mujoco.MjData(mjm)
    recs = {n: [] for n in names}
    overflow = 0
    for t in range(T):
        wp.copy(d.ctrl, wp.array(U[:, t].astype(np.float32), dtype=float))
        for _ in range(SUBSTEPS):
            mjw.step(m, d)
        wp.synchronize()
        nacon = int(d.nacon.numpy()[0])
        if nacon >= d.naconmax or (d.nefc.numpy() >= d.njmax).any():
            overflow += 1
        for w, n in enumerate(names):
            if t < len(seqs[n]):
                mjw.get_data_into(host, mjm, d, world_id=w)
                recs[n].append(probe.record(host))
    return recs, overflow


# ------------------------------------------------------------------ comparison
def compare(cpu, gpu):
    T = len(cpu)
    err = {k: np.zeros(T) for k in THRESH}
    c_shoe, g_shoe = np.zeros((T, 2)), np.zeros((T, 2))
    for t, (a, b) in enumerate(zip(cpu, gpu)):
        err["shoe_N"][t] = np.abs(a["shoe"] - b["shoe"]).max()
        err["cap_N"][t] = np.abs(a["cap"] - b["cap"]).max()
        err["root_mm"][t] = 1e3 * np.linalg.norm(a["root"] - b["root"])
        err["tilt_deg"][t] = abs(a["tilt"] - b["tilt"])
        err["cap_mm"][t] = 1e3 * np.linalg.norm(a["caps"] - b["caps"], axis=1).max()
        slip_a = a["caps"][:, :2] - cpu[0]["caps"][:, :2]
        slip_b = b["caps"][:, :2] - gpu[0]["caps"][:, :2]
        err["slip_mm"][t] = 1e3 * np.linalg.norm(slip_a - slip_b, axis=1).max()
        err["strap_N"][t] = np.abs(a["strap"] - b["strap"]).max()
        c_shoe[t], g_shoe[t] = a["shoe"], b["shoe"]
    out = {}
    for k, e in err.items():
        bad = np.nonzero(e > THRESH[k])[0]
        out[k] = dict(max=float(e.max()), tick_of_max=int(e.argmax()), mean=float(e.mean()),
                      first_exceed_tick=int(bad[0]) if len(bad) else None,
                      at_tick_100=float(e[min(100, T - 1)]))
    out["ticks"] = T
    out["first_divergence_tick"] = min([v["first_exceed_tick"] for v in out.values()
                                       if isinstance(v, dict) and v["first_exceed_tick"] is not None], default=None)
    out["shoe_N_cpu_mean"] = c_shoe.mean(0).tolist()
    out["shoe_N_gpu_mean"] = g_shoe.mean(0).tolist()
    out["shoe_contacts_cpu_t0"] = cpu[0]["n_shoe"].tolist()
    out["shoe_contacts_gpu_t0"] = gpu[0]["n_shoe"].tolist()
    out["ncon_cpu_t0"], out["ncon_gpu_t0"] = cpu[0]["ncon"], gpu[0]["ncon"]
    out["final_root_z_cpu"], out["final_root_z_gpu"] = float(cpu[-1]["root"][2]), float(gpu[-1]["root"][2])
    return out, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), default="v4.1", help="CPU reference model and its mount pose")
    ap.add_argument("--xml", default=None, help="model for the Warp side (default: the CPU model)")
    ap.add_argument("--iterations", type=int, default=CPU_ITERATIONS)
    ap.add_argument("--ls-iterations", type=int, default=CPU_LS_ITERATIONS)
    ap.add_argument("--solver", choices=["newton", "cg"], default="newton")
    ap.add_argument("--nconmax", type=int, default=64)
    ap.add_argument("--njmax", type=int, default=400)
    ap.add_argument("--ticks", type=int, default=150)
    ap.add_argument("--n-spline", type=int, default=3)
    ap.add_argument("--no-nativeccd", action="store_true",
                    help="Warp side: disable native CCD so box-box (shoe-on-footrest) uses the primitive collider")
    ap.add_argument("--cpu-same", action="store_true", help="apply the solver overrides to the CPU side too")
    ap.add_argument("--tag", default="default")
    ap.add_argument("--no-floor", action="store_true", help="skip the CPU-vs-CPU sensitivity floor")
    a = ap.parse_args()

    solver = {"newton": mujoco.mjtSolver.mjSOL_NEWTON, "cg": mujoco.mjtSolver.mjSOL_CG}[a.solver]
    cpu_xml, mount = MODELS[a.model]
    if mount is None:
        cache = pickle.load(open(V4 / "plan-cache.pkl", "rb"))
        q0, u0 = np.asarray(cache["q0"], float), np.asarray(cache["u0"], float)
    else:
        js = json.loads(mount.read_text())
        q0, u0 = np.asarray(js["qpos"], float), np.asarray(js["ctrl"], float)
    a.xml = a.xml or str(cpu_xml)

    if a.cpu_same:
        m_cpu = load_model(cpu_xml, a.iterations, a.ls_iterations, solver)
    else:
        m_cpu = load_model(cpu_xml, CPU_ITERATIONS, CPU_LS_ITERATIONS)
    m_gpu = load_model(a.xml, a.iterations, a.ls_iterations, solver, a.no_nativeccd)
    probe = Probe(m_cpu)
    seqs = sequences(m_cpu, u0, a.ticks, a.n_spline)

    t0 = time.time()
    cpu = {n: run_cpu(m_cpu, q0, u0, s, probe) for n, s in seqs.items()}
    floor = {} if a.no_floor else {n: run_cpu(m_cpu, q0, u0, s, probe, perturb=1e-6) for n, s in seqs.items()}
    t_cpu = time.time() - t0
    t0 = time.time()
    gpu, overflow = run_warp(m_gpu, q0, u0, seqs, Probe(m_gpu), a.nconmax, a.njmax)
    t_gpu = time.time() - t0

    report = dict(tag=a.tag, model=a.model, warp_xml=a.xml, iterations=a.iterations, ls_iterations=a.ls_iterations,
                  solver=a.solver, no_nativeccd=a.no_nativeccd, nconmax=a.nconmax, njmax=a.njmax, cpu_same=a.cpu_same,
                  cpu_iterations=int(m_cpu.opt.iterations), cpu_ls_iterations=int(m_cpu.opt.ls_iterations),
                  warp_overflow_ticks=overflow, wall_cpu_s=t_cpu, wall_warp_s=t_gpu,
                  versions=dict(mujoco=mujoco.__version__, warp=wp.__version__, mujoco_warp=mjw.__version__),
                  thresholds=THRESH, sequences={})
    traces = {}
    for n in seqs:
        r, err = compare(cpu[n], gpu[n])
        if floor:
            r["cpu_floor_1urad"], _ = compare(cpu[n], floor[n])
        report["sequences"][n] = r
        for k, e in err.items():
            traces[f"{n}/{k}"] = e
        traces[f"{n}/shoe_cpu"] = np.array([x["shoe"] for x in cpu[n]])
        traces[f"{n}/shoe_gpu"] = np.array([x["shoe"] for x in gpu[n]])
        traces[f"{n}/cap_cpu"] = np.array([x["cap"] for x in cpu[n]])
        traces[f"{n}/cap_gpu"] = np.array([x["cap"] for x in gpu[n]])
        traces[f"{n}/strap_cpu"] = np.array([x["strap"] for x in cpu[n]])
        traces[f"{n}/strap_gpu"] = np.array([x["strap"] for x in gpu[n]])

    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"parity-{a.tag}.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(HERE / "results" / f"parity-{a.tag}-traces.npz", **traces)

    # console table
    cols = ["shoe_N", "cap_N", "strap_N", "root_mm", "tilt_deg", "cap_mm", "slip_mm"]
    print(f"[{a.tag}] warp it={a.iterations} ls={a.ls_iterations} {a.solver} no_nativeccd={a.no_nativeccd}  overflow_ticks={overflow}  "
          f"cpu {t_cpu:.1f}s warp {t_gpu:.1f}s")
    print(f"{'sequence':22s} " + " ".join(f"{c:>17s}" for c in cols) + "  first_div  floor_first_div")
    for n, r in report["sequences"].items():
        cells = " ".join(f"{r[c]['max']:8.2f}@{str(r[c]['first_exceed_tick']):>7s}" for c in cols)
        fl = r.get("cpu_floor_1urad", {}).get("first_divergence_tick", "-")
        print(f"{n:22s} {cells}  {str(r['first_divergence_tick']):>9s}  {str(fl):>9s}")
    print("cells: max error @ first tick over threshold;", THRESH)


if __name__ == "__main__":
    main()
