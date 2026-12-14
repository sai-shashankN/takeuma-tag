"""Validate the batched multi-step walker (gpu_multistep.MultiStepRollout) against the CPU walker
(rig/walking/v4/step_multistep.run) on the same parameters and seeds.

Compares per seed: catch times (within +-1 tick), number of catches, touchdown x of every catch, fall / end time and
the search score inputs. CPU runs in a small process pool (<= 4 workers); its rows are cached next to the report so
repeated GPU checks do not re-run the CPU.

    python validate_multistep.py [--seeds 8] [--horizon 10] [--params ../v4/step-part20/best.json]
"""
import argparse
import hashlib
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V4 = HERE.parents[0] / "v4"
TICK = .012
FLOOR_EPS = (1e-6, 1e-5)


def cpu_case(args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    p, seed, eps = args
    import step_frozen_plant as fp
    import step_multistep as ms
    ref, frozen = fp.load_inputs()
    if eps:                       # CPU sensitivity floor: the same run from a mount pose nudged by eps rad on one joint
        ref.q0 = ref.q0.copy()
        ref.q0[7] += eps
    t0 = time.perf_counter()
    r, trace = ms.run(ref, frozen, int(seed), p, record=True)
    vx = np.array([row.get("com_vx", 0.) for row in trace if row["t"] > 1.0])
    r["over_speed"] = float(np.mean(np.maximum(0., vx - 0.6))) if len(vx) else 0.
    r["seconds"] = time.perf_counter() - t0
    compact = dict(t=np.array([row["t"] for row in trace]), phase=[row["phase"] for row in trace],
                   vx=np.array([row.get("com_vx", np.nan) for row in trace]), q=np.array([row["q"] for row in trace]),
                   caps=np.array([row["caps_N"] for row in trace]))
    return r, compact


def cpu_runs(p, seeds, workers, cache, eps=0.):
    controller_hash = hashlib.sha256((V4 / "step_multistep.py").read_bytes()).hexdigest()
    key = hashlib.sha256(json.dumps([p, list(map(int, seeds)), os.environ.get("TAKEUMA_STRAP_MODEL", "v4.2"), eps,
                                     controller_hash],
                                    sort_keys=True).encode()).hexdigest()[:16]
    if cache.exists():
        stored = pickle.loads(cache.read_bytes())
        if stored.get("key") == key:
            return stored["rows"], stored["traces"], stored["seconds"]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        out = list(pool.map(cpu_case, [(p, s, eps) for s in seeds]))
    seconds = time.perf_counter() - t0
    rows, traces = [r for r, _ in out], [c for _, c in out]
    cache.write_bytes(pickle.dumps(dict(key=key, rows=rows, traces=traces, seconds=seconds)))
    return rows, traces, seconds


def load_params(path, horizon):
    p = dict(json.loads(Path(path).read_text())["params"])
    p["horizon_s"] = float(horizon)
    return p


def compare(cpu, gpu):
    """Per-seed comparison of one CPU row and one GPU row (both step_multistep.run style dicts)."""
    sc, sg = cpu["steps"], gpu["steps"]
    n = min(len(sc), len(sg))
    dt_ticks = [round((b[0] - a[0]) / TICK) for a, b in zip(sc[:n], sg[:n])]
    dx_mm = [1000. * (b[2] - a[2]) for a, b in zip(sc[:n], sg[:n])]
    sides = all(a[1] == b[1] for a, b in zip(sc[:n], sg[:n]))
    # catches are compared until the first one outside +-1 tick (after that the runs are on different gaits)
    agree = 0
    for k in range(n):
        if abs(dt_ticks[k]) <= 1 and abs(dx_mm[k]) <= 5. and sc[k][1] == sg[k][1]:
            agree += 1
        else:
            break
    return dict(cpu_catches=len(sc), gpu_catches=len(sg), catches_equal=len(sc) == len(sg), sides_equal=sides,
                catch_tick_diff=dt_ticks, touchdown_x_diff_mm=[round(x, 2) for x in dx_mm],
                matched_prefix=agree,
                all_catches_match=bool(len(sc) == len(sg) and agree == n),
                cpu_fell=cpu["fell"], gpu_fell=gpu["fell"], fell_equal=cpu["fell"] == gpu["fell"],
                cpu_end_s=cpu["end_s"], gpu_end_s=gpu["end_s"],
                end_tick_diff=round((gpu["end_s"] - cpu["end_s"]) / TICK),
                cpu_peak_strap_N=cpu["peak_strap_N"], gpu_peak_strap_N=gpu["peak_strap_N"],
                cpu_slip_mm=cpu["slip_mm"], gpu_slip_mm=gpu["slip_mm"],
                cpu_scuffs=cpu["scuff_count"], gpu_scuffs=gpu["scuff_count"],
                cpu_score=cpu["score"], gpu_score=gpu["score"])


def summarize(rows):
    return dict(
        seeds=len(rows), catches_equal=sum(r["catches_equal"] for r in rows),
        all_catches_match=sum(r["all_catches_match"] for r in rows),
        fell_equal=sum(r["fell_equal"] for r in rows),
        end_within_1_tick=sum(abs(r["end_tick_diff"]) <= 1 for r in rows),
        max_abs_end_tick_diff=int(max(abs(r["end_tick_diff"]) for r in rows)),
        catches_compared=int(sum(min(r["cpu_catches"], r["gpu_catches"]) for r in rows)),
        catch_ticks_within_1=int(sum(sum(abs(x) <= 1 for x in r["catch_tick_diff"]) for r in rows)),
        touchdown_x_within_3mm=int(sum(sum(abs(x) <= 3. for x in r["touchdown_x_diff_mm"]) for r in rows)),
        max_abs_catch_tick_diff=int(max([max([abs(x) for x in r["catch_tick_diff"]], default=0) for r in rows])),
        max_abs_touchdown_x_diff_mm=float(max([max([abs(x) for x in r["touchdown_x_diff_mm"]], default=0.)
                                              for r in rows])),
        mean_score_reference=float(np.mean([r["cpu_score"] for r in rows])),
        mean_score_other=float(np.mean([r["gpu_score"] for r in rows])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--horizon", type=float, default=10.)
    ap.add_argument("--params", nargs="+", default=[str(V4 / "step-part20" / "best.json"),
                                                    str(V4 / "step-part21" / "best.json")])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--precision", choices=("fp32", "fp64"), default="fp32")
    ap.add_argument("--floor-eps", type=float, nargs="*", default=FLOOR_EPS,
                    help="compare CPU against itself with these mount angle nudges (rad), default 1e-6 and 1e-5")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    os.environ["TAKEUMA_STRAP_MODEL"] = "v4.2"         # the CPU walker's model (step_event), as the GPU default
    out = Path(a.out or HERE / "results" / "multistep-validation.json")
    import gpu_multistep as gm    # warp before the v4 imports
    import torch
    seeds = list(range(a.seeds))
    dtype = torch.float32 if a.precision == "fp32" else torch.float64
    report = dict(model="v4.2", precision=a.precision, horizon_s=a.horizon, seeds=seeds, sets=[])
    has_cuda = torch.cuda.is_available() and gm.wp.is_cuda_available()
    if not has_cuda:
        report.update(status="blocked", reason="CUDA device unavailable. CPU reference and sensitivity only.")
    for path in [x for x in a.params if Path(x).exists()]:
        p = load_params(path, a.horizon)
        cache = out.with_name(out.stem + f"-{Path(path).parent.name}.cpu-cache.pkl")
        cpu, traces, t_cpu = cpu_runs(p, seeds, min(a.workers, 4), cache)
        for r in cpu:
            r["score"] = gm.score(r)
        floors = {}
        for eps in a.floor_eps or FLOOR_EPS:
            pert, _, _ = cpu_runs(p, seeds, min(a.workers, 4), cache.with_name(cache.stem + f"-eps{eps:g}.pkl"), eps)
            for r in pert:
                r["score"] = gm.score(r)
            frows = [compare(rc, rp) for rc, rp in zip(cpu, pert)]
            floors[f"{eps:g}"] = dict(summary=summarize(frows),
                                      cases=[dict(seed=s, catch_tick_diff=f["catch_tick_diff"],
                                                  touchdown_x_diff_mm=f["touchdown_x_diff_mm"],
                                                  end_tick_diff=f["end_tick_diff"]) for s, f in zip(seeds, frows)])
            print(f"  cpu vs cpu nudged {eps:g} rad:", json.dumps(floors[f"{eps:g}"]["summary"]), flush=True)
        if not has_cuda:
            report["sets"].append(dict(params_file=str(path), params=p, summary=None, cpu_floor=floors,
                                       cpu_reference=[{k: r[k] for k in ("seed", "steps", "end_s", "fell", "scuff_count", "score")}
                                                      for r in cpu]))
            continue
        roll = gm.MultiStepRollout(len(seeds), dtype=dtype)
        t0 = time.perf_counter()
        res = roll.run(gm.params_matrix([p] * len(seeds)), seeds, record_q=range(len(seeds)))
        t_gpu = time.perf_counter() - t0
        del roll
        gpu = [gm.gpu_row(res, i, seed=s) for i, s in enumerate(seeds)]
        rows = []
        print(Path(path).parent.name, flush=True)
        for s, rc, rg, tr in zip(seeds, cpu, gpu, traces):
            c = compare(rc, rg)
            ph_g = [gm.PHASES[k] for k in res["phase"][s] if k >= 0]
            ph_c = tr["phase"][1:]
            first = next((i for i, (x, y) in enumerate(zip(ph_c, ph_g)) if x != y), None)
            qg = res["q"][s]
            k = min(len(qg), len(tr["q"]))
            dq = np.abs(qg[:k] - tr["q"][:k]).max(1)
            c.update(seed=s, first_phase_diff_tick=first, max_q_diff_at_1s=float(dq[min(k - 1, 83)]),
                     max_q_diff_at_1_5s=float(dq[min(k - 1, 125)]), cpu_steps=rc["steps"], gpu_steps=rg["steps"])
            rows.append(c)
            print(s, "catches cpu/gpu", c["cpu_catches"], c["gpu_catches"], "dt", c["catch_tick_diff"],
                  "dx", c["touchdown_x_diff_mm"], "fell", c["cpu_fell"], c["gpu_fell"],
                  "end", round(c["cpu_end_s"], 3), round(c["gpu_end_s"], 3), "phase diff @", first, flush=True)
        summary = summarize(rows)
        summary.update(cpu_seconds=t_cpu, gpu_seconds=t_gpu)
        print("  gpu vs cpu:", json.dumps(summary), flush=True)
        report["sets"].append(dict(params_file=str(path), params=p, summary=summary, cpu_floor=floors, cases=rows))
    out.write_text(json.dumps(report, indent=1, default=float) + "\n")
    if not has_cuda:
        raise SystemExit(report["reason"])


if __name__ == "__main__":
    main()
