"""Batched GPU CEM over the multi-step walker (gpu_multistep), with domain randomization of friction and mass.

Same parameters, ranges and per-rollout score as rig/walking/v4/step_search_multistep.py (SPACE, score), same CEM
update (elite mean; sigma = max(0.7 sigma + 0.3 elite std, 2 % of the range); the mean is re-sampled as candidate 0),
short start on. Candidate score = mean score over its seeds; every rollout runs on its own randomized model
(friction +-20 %, body mass +-5 %; pushes off unless --push-N is given). After each round the best candidate is replayed
on CPU MuJoCo (nominal model, the CPU walker step_multistep.run, seed 0) and published as round-NNN-best.gif,
.gif.txt (one-line caption) and .qpos.npz in search-multistep/.

    python search_multistep_gpu.py --population 1024 --seeds 4 --rounds 5
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--population", type=int, default=1024)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--elite", type=int, default=None, help="default: a quarter of the population, as the CPU search (6 of 24)")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--horizon", type=float, default=10.)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--start", default=None, help="best.json to start the mean from (sigma 10 % of the range)")
    ap.add_argument("--push-N", type=float, default=0.)
    ap.add_argument("--no-dr", action="store_true")
    ap.add_argument("--out", default=str(HERE / "search-multistep"))
    a = ap.parse_args()
    os.environ["TAKEUMA_STRAP_MODEL"] = "v4.2"              # the CPU replay uses the same model as the GPU
    import gpu_multistep as gm                             # warp before the v4 imports
    from gpu_step import DomainRandomization
    import step_event as event
    import step_frozen_plant as fp
    import step_multistep as ms
    import step_search_multistep as S

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names, lo, hi = S.NAMES, S.LO, S.HI
    rng = np.random.default_rng(0)
    start = {n: ms.P.get(n, (S.SPACE[n][0] + S.SPACE[n][1]) / 2) for n in names}
    if a.start:
        start.update({k: v for k, v in json.loads(Path(a.start).read_text())["params"].items() if k in S.SPACE})
    mean = np.array([float(start[n]) for n in names])
    sigma = (.10 if a.start else .25) * (hi - lo)
    dr = None if a.no_dr else DomainRandomization(push_N=a.push_N)
    a.elite = a.elite or max(2, a.population // 4)
    n_worlds = a.population * a.seeds
    chunk = min(a.chunk, n_worlds)
    roll = gm.MultiStepRollout(chunk, dr=dr)
    to_params = lambda x: dict(zip(names, map(float, np.clip(x, lo, hi))), short_start=True, horizon_s=a.horizon)
    config = dict(population=a.population, seeds=a.seeds, elite=a.elite, horizon_s=a.horizon, model="v4.2",
                  domain_randomization=None if dr is None else vars(dr), space=S.SPACE, start=start,
                  score="step_search_multistep.score (mean over seeds)")
    (out / "search-config.json").write_text(json.dumps(config, indent=1, default=list) + "\n")
    ref, frozen = fp.load_inputs()
    event.OUT = out
    log = open(out / "search.log", "a")
    best = dict(score=-1e9)
    for rnd in range(1, a.rounds + 1):
        t0 = time.perf_counter()
        pop = np.clip(mean + sigma * rng.standard_normal((a.population, len(names))), lo, hi)
        if rnd > 1:
            pop[0] = mean
        P = gm.params_matrix([to_params(x) for x in pop])
        world_p = np.repeat(P, a.seeds, axis=0)
        world_s = np.tile(np.arange(a.seeds), a.population)
        rows = []
        for c0 in range(0, n_worlds, chunk):
            Pc, Sc = world_p[c0:c0 + chunk], world_s[c0:c0 + chunk]
            pad = chunk - len(Pc)
            if pad:
                Pc = np.vstack((Pc, np.repeat(Pc[:1], pad, 0)))
                Sc = np.concatenate((Sc, np.repeat(Sc[:1], pad)))
            res = roll.run(Pc, Sc, dr_seed=1000 * rnd + c0 // chunk, record_phase=False)
            rows += [gm.gpu_row(res, i, seed=int(Sc[i])) for i in range(chunk - pad)]
        t_gpu = time.perf_counter() - t0
        per = [rows[i * a.seeds:(i + 1) * a.seeds] for i in range(a.population)]
        scores = np.array([np.mean([r["score"] for r in rr]) for rr in per])
        order = np.argsort(-scores)
        elite = pop[order[:a.elite]]
        mean = elite.mean(0)
        sigma = np.maximum(.7 * sigma + .3 * elite.std(0), .02 * (hi - lo))
        top = per[order[0]]
        summary = dict(round=rnd, score=float(scores[order[0]]), mean_steps=float(np.mean([r["n_steps"] for r in top])),
                       max_steps=int(max(r["n_steps"] for r in top)), mean_end=float(np.mean([r["end_s"] for r in top])),
                       strap=float(np.median([r["peak_strap_N"] for r in top])),
                       up_at_end=int(sum(not r["fell"] for r in top)),
                       over_speed=float(np.mean([r["over_speed"] for r in top])),
                       all_max_steps=int(max(r["n_steps"] for r in rows)),
                       population_mean_score=float(scores.mean()), rollouts=len(rows),
                       gpu_secs=round(t_gpu, 1), rollouts_per_s=round(len(rows) / t_gpu, 1))
        best_x = pop[order[0]]
        if summary["score"] > best["score"]:
            best = dict(summary, params=to_params(best_x))
            (out / "best.json").write_text(json.dumps(best, indent=1) + "\n")
        # CPU replay of this round's best (nominal model, seed 0) -> GIF + caption + 3D replay
        t1 = time.perf_counter()
        r, trace = ms.run(ref, frozen, 0, to_params(best_x), record=True)
        speed = float(np.median([row.get("com_vx", 0.) for row in trace if row["t"] > 1.0] or [0.]))
        caption = (f"Round {rnd} of the randomized search: the best walker averages {summary['mean_steps']:.1f} catches "
                   f"and stays up {summary['mean_end']:.1f} of {a.horizon:.0f} s; this replay makes {r['n_steps']} catches, "
                   f"{'falls' if r['fell'] else 'is still up'} at {r['end_s']:.1f} s, median speed {speed:.2f} m/s, "
                   f"strap peak {r['peak_strap_N']:.0f} N.")
        event.publish(ref, f"round-{rnd:03d}-best", trace, caption)
        summary.update(cpu_replay=dict(n_steps=r["n_steps"], fell=r["fell"], end_s=r["end_s"], steps=r["steps"],
                                       peak_strap_N=r["peak_strap_N"]), replay_secs=round(time.perf_counter() - t1, 1))
        log.write(json.dumps(summary) + "\n")
        log.flush()
        print(json.dumps({k: v for k, v in summary.items() if k != "cpu_replay"}), "| replay", r["n_steps"],
              "catches, end", round(r["end_s"], 2), flush=True)
    log.write(json.dumps(dict(done=True, rounds=a.rounds, best=best.get("score"))) + "\n")


if __name__ == "__main__":
    main()
