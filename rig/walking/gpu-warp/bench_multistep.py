"""End-to-end throughput of the batched multi-step walker (controller + IK + physics), random parameters with DR.

Parameters are drawn uniformly from the middle 40 % of the multi-step search ranges (short start on), one seed per world.
    python bench_multistep.py --worlds 4096 8192 --horizon 4 10
"""
import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
import torch

import gpu_multistep as gm
from bench_step import gpu_sampler
from gpu_step import DomainRandomization

HERE = Path(__file__).resolve().parent


def random_params(n, horizon, rng):
    import step_search_multistep as S
    lo = np.array([S.SPACE[k][0] for k in S.NAMES])
    hi = np.array([S.SPACE[k][1] for k in S.NAMES])
    x = lo + rng.uniform(.3, .7, (n, len(lo))) * (hi - lo)
    return gm.params_matrix([dict(zip(S.NAMES, row), short_start=True, horizon_s=horizon) for row in x])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, nargs="+", default=[4096, 8192])
    ap.add_argument("--horizon", type=float, nargs="+", default=[4., 10.])
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--model", default="v4.2")
    ap.add_argument("--tag", default="multistep")
    a = ap.parse_args()
    rng = np.random.default_rng(1)
    rows = []
    for N in a.worlds:
        roll = gm.MultiStepRollout(N, dr=DomainRandomization(), model=a.model)
        for horizon in a.horizon:
            P = random_params(N, horizon, rng)
            seeds = np.arange(N) % 12
            roll.run(P, seeds, dr_seed=0, record_phase=False)               # warm-up / graph capture
            for rep in range(a.repeats):
                stop, samples = threading.Event(), []
                th = threading.Thread(target=gpu_sampler, args=(stop, samples))
                th.start()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                r = roll.run(P, seeds, dr_seed=rep + 1, record_phase=True)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                stop.set()
                th.join()
                ticks = roll.executed_ticks
                active = int((r["phase"] >= 0).sum())
                row = dict(tag=a.tag, model=a.model, precision="fp32", worlds=N, horizon_s=horizon, seconds=dt,
                           ticks=ticks, rollouts_per_s=N / dt, world_ticks_per_s=N * ticks / dt,
                           active_world_ticks_per_s=active / dt, simulated_s_per_s=float(np.sum(r["end_s"])) / dt,
                           mean_end_s=float(np.mean(r["end_s"])), mean_catches=float(np.mean(r["n_steps"])),
                           max_catches=int(np.max(r["n_steps"])), falls=int(np.sum(r["fell"])),
                           ik_failures=int(np.sum(r["ik_failures"])),
                           gpu_util_pct=float(np.mean([s[0] for s in samples])) if samples else None,
                           power_W=float(np.mean([s[1] for s in samples])) if samples else None,
                           peak_mem_GB=torch.cuda.max_memory_allocated() / 1e9)
                print(json.dumps(row), flush=True)
                rows.append(row)
        del roll
        torch.cuda.empty_cache()
    out = HERE / "results" / f"bench-{a.tag}.json"
    out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
