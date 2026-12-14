"""Batched GPU CEM search for the v4.2 state-triggered step, with domain randomization.

Same search rules as spec/step_event.search(strapped=True): normalized CEM over STRAPPED_BOUNDS from STRAPPED_INITIAL,
sigma .24, elite = best max(4, pop/5), mean = .25 mean + .75 elite mean, sigma = .3 sigma + .7 max(.025, elite std),
height ceiling by step length, score = .75 mean + .25 max of the per-seed objective, stop when stagnant >= 9 or
(stagnant >= 5 and sigma < .06). Differences: thousands of candidates per round, every rollout on its own randomized
model (friction +-20 %, body mass +-5 %, one horizontal push), and per-round best replayed on CPU MuJoCo (nominal model,
spec simulate) for the GIF / caption / qpos.

    python gpu_search.py --population 1024 --seeds 4 --rounds 25
    python gpu_search.py --cpu-baseline 256      # CPU spec simulate throughput on the same kind of workload
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from gpu_step import DomainRandomization, Rollout, objective
from validate_step import open_spec

HERE = Path(__file__).resolve().parent
OUT = HERE / "search-out"
GATE = "full = stands >= 1 s after the rear-pole lift, touchdown <= 30 mm from target, right cap >= 150 N, slip <= 20 mm"


def describe(r, i):
    if r["full"][i]:
        return "catches the step, lifts the trailing pole and holds on the right pole"
    if r["premature_liftoff"][i]:
        return "halts when the right pole rises before the measured lean gate"
    if r["no_lean"][i]:
        return "keeps the swing locked because the measured forward-lean gate never opens"
    if np.isnan(r["touchdown_s"][i]):
        return "starts the swing after the forward-lean gate and fails to plant the right pole"
    return "plants the right pole but does not finish the weight transfer"


def cpu_run(args):
    params, seed = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    S, ref = open_spec()
    return S.simulate(ref, np.asarray(params, float), int(seed))[0]


def cpu_baseline(n, workers):
    S, _ = open_spec()
    lo, hi = S.STRAPPED_BOUNDS.T
    rng = np.random.default_rng(1)
    jobs = [(lo + rng.uniform(.3, .7, len(lo)) * (hi - lo), s % 12) for s in range(n)]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        list(pool.map(cpu_run, jobs[:workers]))                 # warm the workers (imports, model load)
        t0 = time.perf_counter()
        res = list(pool.map(cpu_run, jobs))
        dt = time.perf_counter() - t0
    mean_end = float(np.mean([r["end_s"] for r in res]))
    return dict(rollouts=n, workers=workers, seconds=dt, rollouts_per_s=n / dt, mean_end_s=mean_end)


def replay_on_cpu(params, seeds, label, caption_extra):
    """Run the spec simulate on CPU (nominal model) for each seed, publish the best seed's GIF + caption + qpos."""
    S, ref = open_spec()
    S.OUT = OUT
    runs = [S.simulate(ref, np.asarray(params, float), int(s), record=True) for s in seeds]
    best, trace = min(runs, key=lambda run: S.objective(run[0]))
    caption = (f"The state-triggered step {S.describe(best)} (CPU MuJoCo replay, seed {best['seed']}). "
               + caption_extra)
    S.publish(ref, label, trace, caption)
    return [r for r, _ in runs], best["seed"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--population", type=int, default=1024)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=25)
    ap.add_argument("--chunk", type=int, default=4096, help="worlds per GPU batch")
    ap.add_argument("--hours", type=float, default=2.)
    ap.add_argument("--no-dr", action="store_true")
    ap.add_argument("--cpu-baseline", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.cpu_baseline:
        r = cpu_baseline(a.cpu_baseline, a.workers)
        print(r)
        (OUT / f"cpu-baseline-{a.workers}w.json").write_text(json.dumps(r, indent=1) + "\n")
        return

    S, _ = open_spec()
    names, bounds, initial = S.STRAPPED_NAMES, S.STRAPPED_BOUNDS, S.STRAPPED_INITIAL
    span = bounds[:, 1] - bounds[:, 0]
    rng = np.random.default_rng(640)
    mean = (initial - bounds[:, 0]) / span
    sigma = np.full(len(mean), S.INITIAL_SIGMA)
    dr = None if a.no_dr else DomainRandomization()
    chunk = min(a.chunk, a.population * a.seeds)
    roll = Rollout(chunk, dr=dr)
    best, stagnant, history, converged = None, 0, [], False
    seeds = np.arange(101, 101 + a.seeds)                      # as STRAPPED_SEARCH_SEEDS (101..)
    config = dict(population=a.population, seeds=seeds.tolist(), domain_randomization=None if dr is None else vars(dr),
                  bounds=dict(zip(names, bounds.tolist())), initial=dict(zip(names, initial.tolist())), gate=GATE)
    (OUT / "search-config.json").write_text(json.dumps(config, indent=1) + "\n")
    t_start = time.perf_counter()
    for generation in range(a.rounds):
        if time.perf_counter() - t_start >= 3600 * a.hours:
            break
        t0 = time.perf_counter()
        samples = np.clip(mean + rng.normal(size=(a.population, len(mean))) * sigma, 0., 1.)
        samples[0] = mean
        if best:
            samples[1] = (best[1] - bounds[:, 0]) / span
        params = bounds[:, 0] + samples * span
        ceiling = np.interp(params[:, S.STEP_INDEX], [.20, .40], [.028, .050])
        params[:, S.HEIGHT_INDEX] = np.minimum(params[:, S.HEIGHT_INDEX], ceiling)
        samples[:, S.HEIGHT_INDEX] = (params[:, S.HEIGHT_INDEX] - bounds[S.HEIGHT_INDEX, 0]) / span[S.HEIGHT_INDEX]
        # one world per (candidate, seed); pad the last chunk with copies of world 0
        world_p = np.repeat(params, a.seeds, axis=0)
        world_s = np.tile(seeds, a.population)
        total = len(world_p)
        results = {}
        for start in range(0, total, chunk):
            P = world_p[start:start + chunk]
            Sd = world_s[start:start + chunk]
            pad = chunk - len(P)
            if pad:
                P = np.vstack((P, np.repeat(P[:1], pad, 0)))
                Sd = np.concatenate((Sd, np.repeat(Sd[:1], pad)))
            r = roll.run(P, Sd, dr_seed=1000 * generation + start // chunk, record_phase=False)
            for k, v in r.items():
                if k in ("q", "phase"):
                    continue
                results.setdefault(k, []).append(v[:chunk - pad] if pad else v)
        res = {k: np.concatenate(v) for k, v in results.items()}
        values = np.array([objective(res, i) for i in range(total)]).reshape(a.population, a.seeds)
        scores = .75 * values.mean(1) + .25 * values.max(1)
        full = res["full"].reshape(a.population, a.seeds)
        order = np.argsort(scores)
        i = int(order[0])
        improved = best is None or scores[i] < best[0] - 1e-9
        if improved:
            stagnant = 0 if best is None or scores[i] < best[0] - .40 else stagnant + 1
            best = (float(scores[i]), params[i].copy(), {k: v.reshape(a.population, a.seeds)[i].tolist()
                                                          for k, v in res.items() if v.ndim == 1})
        else:
            stagnant += 1
        elite = samples[order[:max(4, a.population // 5)]]
        mean = .25 * mean + .75 * elite.mean(axis=0)
        sigma = .3 * sigma + .7 * np.maximum(.025, elite.std(axis=0))
        t_gpu = time.perf_counter() - t0
        any_full = int(full.any(1).sum())
        label = f"round-{generation + 1:03d}-best"
        extra = (f"GPU search round {generation + 1}: best score {best[0]:.2f}, "
                 f"{int(np.sum(best[2]['full']))}/{a.seeds} randomized seeds pass the gate; "
                 f"{any_full} of {a.population} candidates pass on at least one seed.")
        t1 = time.perf_counter()
        cpu_cases, cpu_seed = replay_on_cpu(best[1], seeds, label, extra)
        t_cpu = time.perf_counter() - t1
        row = dict(round=generation + 1, score=best[0], sigma=sigma.tolist(), stagnant=stagnant,
                   candidates=a.population, rollouts=total, gpu_s=t_gpu, cpu_render_s=t_cpu,
                   candidates_per_s=a.population / t_gpu, rollouts_per_s=total / t_gpu,
                   candidates_full_any_seed=any_full, best_full_seeds=int(np.sum(best[2]["full"])),
                   params=dict(zip(names, best[1].tolist())), gpu_best=best[2],
                   cpu_replay=dict(seed=cpu_seed, full=[c["full"] for c in cpu_cases],
                                   fell=[c["fell"] for c in cpu_cases],
                                   touchdown=[c["touchdown_s"] is not None for c in cpu_cases],
                                   touchdown_error_mm=[c["touchdown_error_mm"] for c in cpu_cases],
                                   min_tail_right_N=[c["min_tail_right_N"] for c in cpu_cases],
                                   slip_mm=[c["slip_mm"] for c in cpu_cases]))
        history.append(row)
        (OUT / "search.json").write_text(json.dumps(history, indent=1, default=float) + "\n")
        print(f"round {generation + 1} best {best[0]:.3f} full(gpu,dr) {row['best_full_seeds']}/{a.seeds} "
              f"cpu-nominal full {sum(row['cpu_replay']['full'])}/{a.seeds} touchdowns "
              f"{sum(row['cpu_replay']['touchdown'])} any-full cands {any_full}  sigma {sigma.max():.3f}  "
              f"{a.population / t_gpu:.1f} cand/s ({total / t_gpu:.0f} rollouts/s), render {t_cpu:.0f}s", flush=True)
        converged = stagnant >= 9 or (stagnant >= 5 and sigma.max() < .06)
        if converged:
            break
    summary = dict(rounds=len(history), stop="converged" if converged else "round/time cap",
                   params=dict(zip(names, best[1].tolist())), score=best[0],
                   mean_candidates_per_s=float(np.mean([h["candidates_per_s"] for h in history])),
                   mean_rollouts_per_s=float(np.mean([h["rollouts_per_s"] for h in history])))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
