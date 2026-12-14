"""Validate the batched GPU step (gpu_step.Rollout) against the CPU simulate() of the frozen spec, same params + seeds.

Compares per world: phase-entry ticks (pull/swing/plant/transfer/roll), outcome flags (swing, touchdown, fell, settled,
full, premature), end time and touchdown error. CPU runs in a small process pool (<= 8 workers).

    python validate_step.py [--workers 8] [--seeds 12]
"""

import argparse
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RIG = HERE.parents[1]
PHASE_NAMES = ("lean", "pull", "swing", "plant", "transfer", "roll")
_SPEC = None


def open_spec():
    """Import the frozen spec/step_event.py with v4 helpers on the path; returns (module, ref)."""
    global _SPEC
    if _SPEC is None:
        sys.path[:0] = [str(RIG / "walking" / "v4"), str(RIG)]
        for name, mod in (("step_ref", "step_ref"), ("step_event", "takeuma_step_event_snapshot")):
            spec = importlib.util.spec_from_file_location(mod, HERE / "spec" / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[mod] = module
            spec.loader.exec_module(module)
        module.HERE = HERE / "spec"
        module.STRAPPED_MODEL = RIG / "takeuma_v4.2.xml"
        _SPEC = (module, module.open_strapped())
    return _SPEC


def cpu_case(args):
    params, seed = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    S, ref = open_spec()
    t0 = time.perf_counter()
    result, trace = S.simulate(ref, np.asarray(params, float), int(seed), record=True)
    phases = [row["phase"] for row in trace[1:]]
    return result, phases, time.perf_counter() - t0


def entries(phases):
    """First tick index of each phase name (None if never entered)."""
    out = {}
    for i, p in enumerate(phases):
        out.setdefault(p, i)
    return {p: out.get(p) for p in PHASE_NAMES[1:]}


def param_sets():
    S, _ = open_spec()
    sets = {"initial": S.STRAPPED_INITIAL}
    v4 = RIG / "walking" / "v4" / "step-part7" / "validation.json"
    if v4.exists():
        p = json.loads(v4.read_text())["params"]
        sets["part7_best"] = np.array([p[n] for n in S.STRAPPED_NAMES])
    rng = np.random.default_rng(5)
    lo, hi = S.STRAPPED_BOUNDS.T
    for k in range(2):
        sets[f"random{k}"] = lo + rng.uniform(.25, .75, len(lo)) * (hi - lo)
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--precision", choices=("fp64", "fp32"), default="fp64")
    ap.add_argument("--out", type=Path, help="override the default precision-specific report path")
    ap.add_argument("--replay", action="store_true", help="publish the best GPU run with measured cap loads")
    a = ap.parse_args()
    sets = param_sets()
    cases = [(name, p, s) for name, p in sets.items() for s in range(a.seeds)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        cpu = list(pool.map(cpu_case, [(p, s) for _, p, s in cases]))
    t_cpu = time.perf_counter() - t0

    import torch
    from gpu_step import Rollout, PHASES, objective
    dtype = torch.float32 if a.precision == "fp32" else torch.float64
    roll = Rollout(len(cases), dtype=dtype)
    t0 = time.perf_counter()
    gpu = roll.run(np.array([p for _, p, _ in cases]), [s for *_, s in cases])
    t_gpu = time.perf_counter() - t0

    flags = ("full", "fell", "settled", "premature_liftoff", "rear_lift")
    rows, tick_err, agree = [], [], {f: 0 for f in flags + ("swing", "touchdown")}
    for i, ((name, p, s), (rc, ph_cpu, _)) in enumerate(zip(cases, cpu)):
        ph_gpu = [PHASES[k] for k in gpu["phase"][i] if k >= 0]
        ec, eg = entries(ph_cpu), entries(ph_gpu)
        d = {k: (None if ec[k] is None or eg[k] is None else eg[k] - ec[k]) for k in ec}
        tick_err += [abs(x) for x in d.values() if x is not None]
        same = {f: bool(rc[f]) == bool(gpu[f][i]) for f in flags}
        same["swing"] = (rc["swing"] is not None) == (not np.isnan(gpu["swing_t"][i]))
        same["touchdown"] = (rc["touchdown_s"] is not None) == (not np.isnan(gpu["touchdown_s"][i]))
        for f, ok in same.items():
            agree[f] += ok
        rows.append(dict(set=name, seed=s, cpu_entries=ec, gpu_entries=eg, tick_diff=d,
                         phase_ticks_match=sum(x == y for x, y in zip(ph_cpu, ph_gpu)),
                         ticks_cpu=len(ph_cpu), ticks_gpu=len(ph_gpu),
                         cpu=dict(full=rc["full"], fell=rc["fell"], settled=rc["settled"], end_s=rc["end_s"],
                                  touchdown_error_mm=rc["touchdown_error_mm"], slip_mm=rc["slip_mm"],
                                  min_tail_right_N=rc["min_tail_right_N"], ik_failures=rc["ik_failures"]),
                         gpu=dict(full=bool(gpu["full"][i]), fell=bool(gpu["fell"][i]),
                                  settled=bool(gpu["settled"][i]), end_s=float(gpu["end_s"][i]),
                                  touchdown_error_mm=float(gpu["touchdown_error_mm"][i]),
                                  slip_mm=float(gpu["slip_mm"][i]), min_tail_right_N=float(gpu["min_tail_right_N"][i]),
                                  ik_failures=int(gpu["ik_failures"][i])),
                         same=same))
    n = len(cases)
    tick_err = np.array(tick_err)
    summary = dict(precision=a.precision, worlds=n, cpu_wall_s=t_cpu, cpu_workers=a.workers, gpu_wall_s=t_gpu,
                   phase_entries_compared=int(len(tick_err)),
                   within_1_tick=float((tick_err <= 1).mean()) if len(tick_err) else None,
                   exact=float((tick_err == 0).mean()) if len(tick_err) else None,
                   max_tick_diff=int(tick_err.max()) if len(tick_err) else None,
                   flag_agreement={f: f"{v}/{n}" for f, v in agree.items()})
    (HERE / "results").mkdir(exist_ok=True)
    if a.replay:
        best_index = min(range(n), key=lambda i: objective(gpu, i))
        name, p, seed = cases[best_index]
        recorded = Rollout(1, dtype=dtype).run(np.array([p]), [seed], record_q=(0,))
        S, ref = open_spec()
        S.OUT = HERE / "results"
        trace = [dict(q=q, caps_N=caps) for q, caps in zip(recorded["q"][0], recorded["caps_N"][0], strict=True)]
        caption = f"The {a.precision.upper()} controller runs the {name.replace('_', ' ')} case with seed {seed}."
        if recorded["fell"][0]:
            caption = caption.rstrip(".") + " and falls."
        S.publish(ref, f"step-validation-{a.precision}-best", trace, caption)
        summary["replay"] = dict(set=name, seed=seed, fell=bool(recorded["fell"][0]))
    output = "step-validation.json" if a.precision == "fp64" else "step-validation-fp32.json"
    output_path = a.out or (HERE / "results" / output)
    output_path.write_text(json.dumps(dict(summary=summary, cases=rows), indent=1,
                                                                       default=float) + "\n")
    print(json.dumps(summary, indent=1))
    for r in rows:
        print(f"{r['set']:11s} s{r['seed']:2d} cpu {r['cpu_entries']} gpu {r['gpu_entries']} "
              f"cpu full/fell/settled {r['cpu']['full']:d}/{r['cpu']['fell']:d}/{r['cpu']['settled']:d} "
              f"gpu {r['gpu']['full']:d}/{r['gpu']['fell']:d}/{r['gpu']['settled']:d} "
              f"end {r['cpu']['end_s']:.3f}/{r['gpu']['end_s']:.3f}")


if __name__ == "__main__":
    main()
