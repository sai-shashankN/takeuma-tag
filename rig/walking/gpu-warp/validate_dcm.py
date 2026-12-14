"""Validate the batched DCM controller (dcm.DCMRollout) against its CPU twin (dcm.DCMController on CPU MuJoCo).

Same parameter sets x seeds on both; compares phase-entry ticks, gate flags and the score. CPU <= 8 workers.

    python validate_dcm.py [--seeds 12] [--workers 8]
"""
import argparse, json, os, time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PHASES = ("lean", "pull", "swing", "plant", "transfer", "roll")


def cpu_case(args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import dcm
    params, seed = args
    r, trace = dcm.cpu_simulate(params, seed, record=True)
    return r, [row["phase"] for row in trace[1:]]


def entries(phases):
    out = {}
    for i, p in enumerate(phases):
        out.setdefault(p, i)
    return {p: out.get(p) for p in PHASES[1:]}


def main():
    import gpu_step   # noqa: F401  (warp before the spec imports)
    import dcm
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--params", default=None, help="json file with {'params': {...}} to validate instead")
    a = ap.parse_args()
    names, bounds, initial = dcm.names_bounds_initial()
    sets = {"initial": initial}
    if a.params:
        p = json.loads(Path(a.params).read_text())["params"]
        sets = {"given": np.array([p[n] for n in names])}
    else:
        rng = np.random.default_rng(7)
        for k in range(2):
            sets[f"random{k}"] = bounds[:, 0] + rng.uniform(.25, .75, len(bounds)) * (bounds[:, 1] - bounds[:, 0])
    cases = [(n, p, s) for n, p in sets.items() for s in range(a.seeds)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        cpu = list(pool.map(cpu_case, [(p, s) for _, p, s in cases]))
    t_cpu = time.perf_counter() - t0
    roll = dcm.DCMRollout(len(cases))
    t0 = time.perf_counter()
    res = roll.run(np.array([p for _, p, _ in cases]), [s for *_, s in cases])
    t_gpu = time.perf_counter() - t0
    rows, errs = [], []
    keys = ("gate_strap", "gate_touchdown", "gate_place", "gate_ahead", "gate_vx", "gate_settle", "gate_full",
            "gate_upright", "passed", "rear_lift")
    agree = {k: 0 for k in keys}
    for i, ((name, p, s), (rc, ph)) in enumerate(zip(cases, cpu)):
        rg = dcm.gpu_row(res, i)
        rg.update(dcm.gate_flags(rg))
        rg["score"] = dcm.dcm_objective(rg)
        ec, eg = entries(ph), entries([PHASES[k] for k in res["phase"][i] if k >= 0])
        d = {k: None if ec[k] is None or eg[k] is None else eg[k] - ec[k] for k in ec}
        errs += [abs(x) for x in d.values() if x is not None]
        for k in keys:
            agree[k] += bool(rc[k]) == bool(rg[k])
        pick = ("score", "xi_td", "tip_td", "max_ahead", "vx_after", "settle", "end_pitch_deg", "end_knee_deg",
                "touchdown_error_mm", "end_s")
        rows.append(dict(set=name, seed=s, cpu_entries=ec, gpu_entries=eg, tick_diff=d,
                         cpu={k: rc[k] for k in pick + keys}, gpu={k: rg[k] for k in pick + keys}))
    errs = np.array(errs)
    summary = dict(worlds=len(cases), cpu_s=t_cpu, gpu_s=t_gpu, entries=int(len(errs)),
                   exact=float((errs == 0).mean()) if len(errs) else None,
                   within_1=float((errs <= 1).mean()) if len(errs) else None,
                   max_diff=int(errs.max()) if len(errs) else None,
                   agreement={k: f"{v}/{len(cases)}" for k, v in agree.items()})
    out = HERE / "results" / "dcm-validation.json"
    out.write_text(json.dumps(dict(summary=summary, cases=rows), indent=1, default=float) + "\n")
    print(json.dumps(summary, indent=1))
    for r in rows:
        print(r["set"], r["seed"], r["tick_diff"], "score cpu/gpu %.1f/%.1f" % (r["cpu"]["score"], r["gpu"]["score"]),
              "xi_td %.3f/%.3f tip_td %.3f/%.3f" % (r["cpu"]["xi_td"], r["gpu"]["xi_td"], r["cpu"]["tip_td"],
                                                     r["gpu"]["tip_td"]))


if __name__ == "__main__":
    main()
