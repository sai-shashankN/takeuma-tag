"""End-to-end batched step-controller throughput (controller + IK + physics), random parameters with DR.

    python bench_step.py --worlds 4096 --tag baseline
Reports wall time per batch, world-ticks/s (all worlds x ticks stepped, and active-only) and rollouts/s.
"""
import argparse, json, subprocess, threading, time
from pathlib import Path
import numpy as np
import torch

import gpu_step
from gpu_step import DomainRandomization, Rollout
from validate_step import open_spec

HERE = Path(__file__).resolve().parent


def gpu_sampler(stop, out):
    while not stop.is_set():
        try:
            s = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=5).stdout.strip().split(",")
            out.append((float(s[0]), float(s[1])))
        except Exception:
            pass
        time.sleep(1.)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, nargs="+", default=[4096])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--precision", choices=("fp64", "fp32"), default="fp64")
    a = ap.parse_args()
    dtype = torch.float32 if a.precision == "fp32" else torch.float64
    S, _ = open_spec()
    lo, hi = S.STRAPPED_BOUNDS.T
    rng = np.random.default_rng(1)
    rows = []
    for N in a.worlds:
        roll = Rollout(N, dr=DomainRandomization(), use_graphs=not a.no_graph, dtype=dtype)
        P = lo + rng.uniform(.3, .7, (N, len(lo))) * (hi - lo)
        seeds = np.arange(N) % 12
        roll.run(P[:N], seeds, dr_seed=0, record_phase=False)       # warm-up / graph capture
        for rep in range(a.repeats):
            stop, samples = threading.Event(), []
            th = threading.Thread(target=gpu_sampler, args=(stop, samples)); th.start()
            torch.cuda.synchronize(); t0 = time.perf_counter()
            r = roll.run(P, seeds, dr_seed=rep + 1, record_phase=True)
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
            stop.set(); th.join()
            ticks = roll.executed_ticks
            active = int((r["phase"] >= 0).sum())
            util = np.mean([s[0] for s in samples]) if samples else float("nan")
            power = np.mean([s[1] for s in samples]) if samples else float("nan")
            row = dict(tag=a.tag, precision=a.precision, worlds=N, seconds=dt, ticks=ticks, world_ticks_per_s=N * ticks / dt,
                       active_world_ticks_per_s=active / dt, rollouts_per_s=N / dt,
                       mean_end_s=float(np.mean(r["end_s"])), gpu_util_pct=util, power_W=power,
                       ik_passes_mean=float(np.mean(r["ik_passes_mean"])), ik_passes_max=int(np.max(r["ik_passes_max"])),
                       ik_failures=int(np.sum(r["ik_failures"])), peak_mem_GB=torch.cuda.max_memory_allocated() / 1e9)
            print(json.dumps(row), flush=True)
            rows.append(row)
        del roll; torch.cuda.empty_cache()
    out = HERE / "results" / f"bench-step-{a.tag}.json"
    out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
