"""Throughput: MuJoCo Warp (N parallel worlds, CUDA graph per 12 ms tick) vs CPU mujoco.rollout (threads).

Each world replays the step-part1 reference controls plus a small per-world spline perturbation from the v4.1 mount
pose, so worlds do different things. Rate = physics steps (2 ms) summed over all worlds per wall-clock second.

    python bench.py --worlds 256 1024 4096 8192 --cpu-threads 28
    python bench.py --worlds 4096 --iterations 6 --ls-iterations 2 --no-nativeccd --no-cpu
"""

import argparse
import json
import pickle
import time

import mujoco
import numpy as np
import warp as wp
import mujoco_warp as mjw
from mujoco import rollout

from parity import HERE, MODEL, V4, SUBSTEPS, CPU_ITERATIONS, CPU_LS_ITERATIONS, initial_data, load_model, \
    spline_sequence


def controls(m, u0, ticks, n, seed=0):
    ref = np.load(V4 / "step-part1" / "step-reference.npz")["u"]
    ref = np.concatenate([ref, np.tile(ref[-1], (max(0, ticks - len(ref)), 1))])[:ticks]
    lo, hi = m.actuator_ctrlrange.T
    rng = np.random.default_rng(seed)
    # per-world offsets: 8 distinct spline perturbations tiled over the worlds (cheap to build, still diverse)
    pert = np.stack([spline_sequence(np.zeros_like(u0), lo - hi, hi - lo, ticks, 1000 + k, .02) for k in range(8)])
    idx = rng.integers(0, 8, n)
    return np.clip(ref[None] + pert[idx], lo, hi)          # (n, ticks, nu)


def bench_warp(mjm, q0, u0, n, ticks, nconmax, njmax):
    U = controls(mjm, u0, ticks, n).astype(np.float32)
    d0 = initial_data(mjm, q0, u0)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, d0, nworld=n, nconmax=nconmax, njmax=njmax)
    U_dev = [wp.array(U[:, t], dtype=float) for t in range(ticks)]
    for _ in range(SUBSTEPS):          # compile + warm (advances the state; reset below)
        mjw.step(m, d)
    with wp.ScopedCapture() as cap:
        for _ in range(SUBSTEPS):
            mjw.step(m, d)
    graph = cap.graph
    d_reset = mjw.put_data(mjm, d0, nworld=n, nconmax=nconmax, njmax=njmax)
    for name in ("qpos", "qvel", "qacc_warmstart", "time", "act"):   # restore the mount state in place
        wp.copy(getattr(d, name), getattr(d_reset, name))
    del d_reset
    wp.synchronize()
    t0 = time.perf_counter()
    for t in range(ticks):
        wp.copy(d.ctrl, U_dev[t])
        wp.capture_launch(graph)
    wp.synchronize()
    dt = time.perf_counter() - t0
    nacon_max = int(d.nacon.numpy()[0])
    nefc_max = int(d.nefc.numpy().max())
    z = d.qpos.numpy()[:, 2]
    return dict(worlds=n, ticks=ticks, seconds=dt, steps_per_s=n * ticks * SUBSTEPS / dt,
                ticks_per_s=n * ticks / dt, nacon_last=nacon_max, naconmax=int(d.naconmax), nefc_max_last=nefc_max,
                njmax=int(d.njmax), nan_worlds=int(np.isnan(z).sum()), fallen_worlds=int((z < .9).sum()))


def bench_cpu(mjm, q0, u0, n, ticks, nthread):
    U = controls(mjm, u0, ticks, n)
    ctrl = np.repeat(U, SUBSTEPS, axis=1)                 # (n, ticks*6, nu)
    d0 = initial_data(mjm, q0, u0)
    spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    state0 = np.empty(mujoco.mj_stateSize(mjm, spec))
    mujoco.mj_getState(mjm, d0, state0, spec)
    datas = [mujoco.MjData(mjm) for _ in range(nthread)]
    with rollout.Rollout(nthread=nthread) as r:
        t0 = time.perf_counter()
        r.rollout(mjm, datas, np.tile(state0, (n, 1)), ctrl)
        dt = time.perf_counter() - t0
    return dict(worlds=n, ticks=ticks, threads=nthread, seconds=dt, steps_per_s=n * ticks * SUBSTEPS / dt,
                ticks_per_s=n * ticks / dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, nargs="+", default=[256, 1024, 4096, 8192])
    ap.add_argument("--ticks", type=int, default=150)
    ap.add_argument("--cpu-ticks", type=int, default=50)
    ap.add_argument("--cpu-threads", type=int, default=28)
    ap.add_argument("--no-cpu", action="store_true")
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--xml", default=str(MODEL))
    ap.add_argument("--iterations", type=int, default=CPU_ITERATIONS)
    ap.add_argument("--ls-iterations", type=int, default=CPU_LS_ITERATIONS)
    ap.add_argument("--solver", choices=["newton", "cg"], default="newton")
    ap.add_argument("--no-nativeccd", action="store_true")
    ap.add_argument("--nconmax", type=int, default=32)
    ap.add_argument("--njmax", type=int, default=128)
    ap.add_argument("--tag", default="bench")
    a = ap.parse_args()

    cache = pickle.load(open(V4 / "plan-cache.pkl", "rb"))
    q0, u0 = np.asarray(cache["q0"], float), np.asarray(cache["u0"], float)
    solver = {"newton": mujoco.mjtSolver.mjSOL_NEWTON, "cg": mujoco.mjtSolver.mjSOL_CG}[a.solver]
    out = dict(tag=a.tag, gpu=wp.get_cuda_device().name, iterations=a.iterations, ls_iterations=a.ls_iterations,
               solver=a.solver, no_nativeccd=a.no_nativeccd, nconmax=a.nconmax, njmax=a.njmax, warp=[], cpu=[])
    if not a.no_gpu:
        mg = load_model(a.xml, a.iterations, a.ls_iterations, solver, a.no_nativeccd)
        for n in a.worlds:
            r = bench_warp(mg, q0, u0, n, a.ticks, a.nconmax, a.njmax)
            out["warp"].append(r)
            print(f"warp  N={n:5d}  {r['steps_per_s']/1e6:7.2f} M steps/s  {r['ticks_per_s']/1e3:8.1f} k ticks/s  "
                  f"({r['seconds']:.2f}s, nan {r['nan_worlds']}, fallen {r['fallen_worlds']}, "
                  f"nacon {r['nacon_last']}/{r['naconmax']}, nefc {r['nefc_max_last']}/{r['njmax']})", flush=True)
    if not a.no_cpu:
        mc = load_model(MODEL, CPU_ITERATIONS, CPU_LS_ITERATIONS)
        for n in a.worlds:
            r = bench_cpu(mc, q0, u0, n, a.cpu_ticks, a.cpu_threads)
            out["cpu"].append(r)
            print(f"cpu   N={n:5d}  {r['steps_per_s']/1e6:7.2f} M steps/s  {r['ticks_per_s']/1e3:8.1f} k ticks/s  "
                  f"({r['seconds']:.2f}s, {a.cpu_threads} threads)", flush=True)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"bench-{a.tag}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
