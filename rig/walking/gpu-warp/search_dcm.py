"""Batched GPU CEM search for the capture-point / DCM-transfer step (dcm.py), with domain randomization.

CEM rules as spec step_event.search (sigma .24, elite = best max(4, pop/5), mean = .25 mean + .75 elite mean,
sigma = .3 sigma + .7 max(.025, elite std), score = .75 mean + .25 max over seeds, stop when stagnant >= 9 or
(stagnant >= 5 and sigma < .06)); per-seed score = dcm.dcm_objective (100 per failed hard gate + shaping).
Every rollout runs on its own randomized model (friction +-20 %, mass +-5 %, a push). Each round's best is replayed on
CPU MuJoCo with the CPU twin of the same controller (nominal model): GIF + .gif.txt caption + .qpos.npz.
At the end the best is gated on 12 seeds on CPU (nominal) and on the GPU (randomized).

    python search_dcm.py --population 2048 --seeds 4 --rounds 40
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import gpu_step  # noqa: F401  (warp first)
import dcm
from gpu_step import DomainRandomization

HERE = Path(__file__).resolve().parent
OUT = HERE / "search-dcm"


def gpu_eval(roll, params, seeds, dr_seed, chunk):
    """Run every (candidate, seed) world; returns list of per-world scalar dicts (candidate-major)."""
    world_p = np.repeat(params, len(seeds), axis=0)
    world_s = np.tile(seeds, len(params))
    rows = []
    for start in range(0, len(world_p), chunk):
        P, S = world_p[start:start + chunk], world_s[start:start + chunk]
        pad = chunk - len(P)
        if pad:
            P = np.vstack((P, np.repeat(P[:1], pad, 0)))
            S = np.concatenate((S, np.repeat(S[:1], pad)))
        r = roll.run(P, S, dr_seed=dr_seed + start // chunk, record_phase=False)
        for i in range(chunk - pad):
            row = dcm.gpu_row(r, i)
            row.update(dcm.gate_flags(row))
            row["score"] = dcm.dcm_objective(row)
            rows.append(row)
    return rows


def cpu_replay(params, seeds, label, extra):
    """CPU twin on each seed (nominal model); publish the best seed's GIF + caption + qpos."""
    H, ref = dcm.open_hooks()
    H.OUT = OUT
    runs = [dcm.cpu_simulate(params, int(s), record=True) for s in seeds]
    best, trace = min(runs, key=lambda run: run[0]["score"])
    caption = (f"The capture-point step {dcm.describe(best)} (CPU MuJoCo replay of the GPU search best, "
               f"seed {best['seed']}). " + extra)
    H.publish(ref, label, trace, caption)
    return [r for r, _ in runs], best["seed"]


def summarize_rows(rows):
    keys = ("passed", *[f"gate_{g}" for g in dcm.GATES])
    return {k: int(sum(bool(r[k]) for r in rows)) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--population", type=int, default=2048)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--hours", type=float, default=2.)
    ap.add_argument("--no-dr", action="store_true")
    ap.add_argument("--render-every", type=int, default=1)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    names, bounds, initial = dcm.names_bounds_initial()
    H, _ = dcm.open_hooks()
    span = bounds[:, 1] - bounds[:, 0]
    rng = np.random.default_rng(640)
    mean = (initial - bounds[:, 0]) / span
    sigma = np.full(len(mean), H.INITIAL_SIGMA)
    dr = None if a.no_dr else DomainRandomization()
    chunk = min(a.chunk, a.population * a.seeds)
    roll = dcm.DCMRollout(chunk, dr=dr)
    seeds = np.arange(101, 101 + a.seeds)
    step_i, height_i = names.index("step_m"), names.index("swing_m")
    config = dict(population=a.population, seeds=seeds.tolist(), chunk=chunk,
                  domain_randomization=None if dr is None else vars(dr),
                  names=names, bounds=dict(zip(names, bounds.tolist())), initial=dict(zip(names, initial.tolist())),
                  gates=list(dcm.GATES), score="100 x failed gates + shaping (dcm.dcm_objective)")
    (OUT / "search-config.json").write_text(json.dumps(config, indent=1) + "\n")
    best, stagnant, history, converged = None, 0, [], False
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
        ceiling = np.interp(params[:, step_i], [.20, .40], [.028, .050])
        params[:, height_i] = np.minimum(params[:, height_i], ceiling)
        samples[:, height_i] = (params[:, height_i] - bounds[height_i, 0]) / span[height_i]
        rows = gpu_eval(roll, params, seeds, 1000 * generation, chunk)
        values = np.array([r["score"] for r in rows]).reshape(a.population, a.seeds)
        scores = .75 * values.mean(1) + .25 * values.max(1)
        passed = np.array([r["passed"] for r in rows]).reshape(a.population, a.seeds)
        order = np.argsort(scores)
        i = int(order[0])
        if best is None or scores[i] < best[0] - 1e-9:
            stagnant = 0 if best is None or scores[i] < best[0] - .40 else stagnant + 1
            best = (float(scores[i]), params[i].copy(), rows[i * a.seeds:(i + 1) * a.seeds])
        else:
            stagnant += 1
        elite = samples[order[:max(4, a.population // 5)]]
        mean = .25 * mean + .75 * elite.mean(axis=0)
        sigma = .3 * sigma + .7 * np.maximum(.025, elite.std(axis=0))
        t_gpu = time.perf_counter() - t0
        gate_counts = summarize_rows(rows)
        best_gates = summarize_rows(best[2])
        any_pass = int(passed.any(1).sum())
        label = f"round-{generation + 1:03d}-best"
        extra = (f"GPU search round {generation + 1}: best score {best[0]:.1f}; on {a.seeds} randomized seeds it passes "
                 f"{best_gates['passed']}/{a.seeds}; {any_pass} of {a.population} candidates pass on at least one "
                 f"seed.")
        t1 = time.perf_counter()
        cpu_rows, cpu_seed = (cpu_replay(best[1], seeds, label, extra)
                              if generation % a.render_every == 0 else ([], None))
        t_cpu = time.perf_counter() - t1
        pick = ("score", "xi_td", "tip_td", "max_ahead", "vx_after", "settle", "end_pitch_deg", "end_knee_deg",
                "touchdown_error_mm", "slip_mm", "min_tail_right_N", "end_s", "fell", "rear_lift")
        row = dict(round=generation + 1, score=best[0], sigma_max=float(sigma.max()), stagnant=stagnant,
                   candidates=a.population, rollouts=len(rows), gpu_s=t_gpu, cpu_render_s=t_cpu,
                   candidates_per_s=a.population / t_gpu, rollouts_per_s=len(rows) / t_gpu,
                   candidates_passing_any_seed=any_pass, gate_pass_counts_all_rollouts=gate_counts,
                   best_gate_counts=best_gates, params=dict(zip(names, best[1].tolist())),
                   gpu_best=[{k: r[k] for k in pick} | {"peak_strap_N": float(np.max(r["peak_strap_tension_N"]))}
                             for r in best[2]],
                   cpu_replay=dict(seed=cpu_seed, rows=[{k: r[k] for k in pick + ("passed", "gates_failed")}
                                                         | {"peak_strap_N": float(np.max(r["peak_strap_tension_N"]))}
                                                         for r in cpu_rows]))
        history.append(row)
        (OUT / "search.json").write_text(json.dumps(history, indent=1, default=float) + "\n")
        print(f"round {generation + 1} best {best[0]:.1f} gates(best,dr) {best_gates} any-pass {any_pass} "
              f"all-rollout gates {gate_counts} sigma {sigma.max():.3f} {a.population / t_gpu:.1f} cand/s "
              f"({len(rows) / t_gpu:.0f} rollouts/s) render {t_cpu:.0f}s", flush=True)
        converged = stagnant >= 9 or (stagnant >= 5 and sigma.max() < .06)
        if converged:
            break
    # 12-seed gate of the best: CPU twin (nominal) and GPU (randomized)
    final = dict(rounds=len(history), stop="converged" if converged else "round/time cap",
                 params=dict(zip(names, best[1].tolist())), score=best[0],
                 mean_candidates_per_s=float(np.mean([h["candidates_per_s"] for h in history])),
                 mean_rollouts_per_s=float(np.mean([h["rollouts_per_s"] for h in history])))
    cpu12 = [dcm.cpu_simulate(best[1], s)[0] for s in range(12)]
    gpu12 = gpu_eval(roll, best[1][None], np.arange(12), 99999, chunk)
    final["gate12_cpu_nominal"] = summarize_rows(cpu12)
    final["gate12_gpu_randomized"] = summarize_rows(gpu12)
    final["end_pose_cpu"] = [{k: r[k] for k in ("seed", "end_pitch_deg", "end_knee_deg", "end_ahead_m", "end_vx",
                                                  "settle", "passed", "gates_failed")} for r in cpu12]
    (OUT / "summary.json").write_text(json.dumps(final, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in final.items() if k != "end_pose_cpu"}, indent=1, default=float))


if __name__ == "__main__":
    main()
