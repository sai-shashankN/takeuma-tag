"""Long unattended CEM over the multi-step walker (short start), publishing a GIF of the best run whenever it improves.

    python step_search_multistep.py --hours 2.5 --workers 20
Score per rollout uses catches, walking time, distance, speed and touchdown reach.
Results: step-part20/ (search.log, best.json, GIF + caption + qpos of the best run so far).
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

import step_event as event

OUT = event.HERE / "step-part20"
SPACE = {  # name: (low, high)
    "margin": (0.0, 0.22), "swing_s": (0.18, 0.40), "arc_gain": (0.8, 2.0), "arc_clear": (0.01, 0.06),
    "hand_pull": (0.0, 150.0), "load_share": (0.30, 0.80), "knee_drop": (0.0, 0.08), "body_lean": (0.5, 1.5),
    "land_pitch": (-0.30, 0.0), "catch_gain": (0.0, 4.0), "rear_soft": (0.0, 1.0), "descent_s": (0.04, 0.12),
    "min_swing_frac": (0.4, 0.8),
    "v_ref": (0.30, 0.60), "v_gain": (0.0, 0.5), "lean_gain": (0.0, 3.0),
    "reach_lift_m": (0., .03), "reach_descent_s": (0., .06),
    "max_step": (0.30, 0.55),           # vault test: allow planting well ahead of the capture point
}
import os
HORIZON = float(os.environ.get("MS_HORIZON", "4.0"))     # workers are spawned processes: pass the horizon by environment
NAMES = list(SPACE)
LO = np.array([SPACE[n][0] for n in NAMES])
HI = np.array([SPACE[n][1] for n in NAMES])
_cache = {}


def to_params(x):
    p = {n: float(v) for n, v in zip(NAMES, np.clip(x, LO, HI))}
    p["short_start"] = True
    p["horizon_s"] = HORIZON
    return p


def job(args):
    x, seed = args
    import step_multistep as ms
    import step_frozen_plant as fp
    if "ref" not in _cache:
        _cache["ref"], _cache["frozen"] = fp.load_inputs()
    try:
        r, trace = ms.run(_cache["ref"], _cache["frozen"], seed, to_params(np.array(x)), record=True)
        vx = np.array([row.get("com_vx", 0.) for row in trace if row["t"] > 1.0])
        r["over_speed"] = float(np.mean(np.maximum(0., vx - 0.6))) if len(vx) else 0.
    except Exception as exc:  # a broken candidate scores as a fall at t=0
        return dict(seed=seed, n_steps=0, end_s=0.0, peak_strap_N=1e4, fell=True, error=repr(exc)[:200])
    return r


def score(r):
    """Reward catches, forward progress, reach and regular strides."""
    steps = r.get("steps") or []
    last_catch = steps[-1][0] if steps else 0.0
    distance = max(0.0, steps[-1][2]) if steps else 0.0
    forward, lateral = r.get("com_displacement_xy", (distance, 0.))
    walking_time = min(r["end_s"], last_catch + .8, max(0., forward) / .20)
    reach = r.get("protected_shortfalls", [])
    attempts = r.get("attempts", len(reach))
    missed = max(0, attempts - len(reach))
    reach_cost = 8. * (sum(min(.15, max(0., gap - .04)) for gap in reach) + .15 * missed) / max(attempts, 1)
    catch_com_x = r.get("catch_com_x", [])
    consistency, under_speed = 0., 0.
    if len(steps) >= 2 and len(catch_com_x) == len(steps):
        times, lengths = np.diff([step[0] for step in steps]), np.diff([step[2] for step in steps])
        speeds = np.diff(catch_com_x) / times
        under_speed = 10. * np.maximum(0., .15 - speeds).sum()
        kernel = np.exp(-.5 * ((np.diff(lengths) / .08)**2 + (np.diff(times) / .10)**2))
        speed_gate = np.clip((speeds[1:] - .15) / .10, 0., 1.)
        length_gate = np.clip((lengths[1:] - .15) / .10, 0., 1.)
        ramp = np.clip((len(steps) - 3) / 4., 0., 1.)
        consistency = ramp * min(5., .5 * (kernel * speed_gate * length_gate).sum())
    return (4.0 * min(r["n_steps"], 20) + 3.0 * walking_time + 10.0 * distance
            - 15.0 * r.get("over_speed", 0.) - reach_cost + consistency - under_speed - 2. * abs(lateral))


def publish(x, rnd, summary):
    import step_multistep as ms
    import step_frozen_plant as fp
    event.OUT = OUT
    ref, frozen = fp.load_inputs()
    r, trace = ms.run(ref, frozen, 0, to_params(x), record=True)
    r["speed"] = float(np.median([row.get("com_vx", 0.) for row in trace if row["t"] > 1.0]))
    caption = (f"Search round {rnd}: best walker so far makes {summary['mean_steps']:.1f} catches on average "
               f"(max {summary['max_steps']}) and stays up {summary['mean_end']:.1f} of {HORIZON:.0f} s; this replay: {r['n_steps']} catches, "
               f"{'falls' if r['fell'] else 'still up'} at {r['end_s']:.1f} s, median speed {r['speed']:.2f} m/s, strap peak {r['peak_strap_N']:.0f} N.")
    event.publish(ref, "search-best", trace, caption)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=2.5)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--population", type=int, default=24)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--elite", type=int, default=6)
    ap.add_argument("--horizon", type=float, default=4.0)
    ap.add_argument("--start", default=None, help="best.json to start the mean from")
    ap.add_argument("--out", default="step-part20")
    args = ap.parse_args()
    global HORIZON, OUT
    HORIZON = args.horizon
    os.environ["MS_HORIZON"] = str(args.horizon)
    OUT = event.HERE / args.out
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    import step_multistep as ms
    start = {n: ms.P.get(n, (SPACE[n][0] + SPACE[n][1]) / 2) for n in NAMES}
    if args.start:
        start.update({k: v for k, v in json.load(open(args.start))["params"].items() if k in SPACE})
    mean = np.array([float(start[n]) for n in NAMES])
    sigma = (0.10 if args.start else 0.25) * (HI - LO)
    best = dict(score=-1e9)
    t_end = time.time() + 3600 * args.hours
    log = open(OUT / "search.log", "a")
    rnd = 0
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as ex:
        while time.time() < t_end:
            rnd += 1
            t0 = time.time()
            pop = np.clip(mean + sigma * rng.standard_normal((args.population, len(NAMES))), LO, HI)
            pop[0] = mean if rnd > 1 else pop[0]
            jobs = [(x.tolist(), s) for x in pop for s in range(args.seeds)]
            res = list(ex.map(job, jobs))
            rows = [res[i * args.seeds:(i + 1) * args.seeds] for i in range(args.population)]
            scores = np.array([np.mean([score(r) for r in rr]) for rr in rows])
            order = np.argsort(-scores)
            elite = pop[order[:args.elite]]
            mean = elite.mean(0)
            sigma = np.maximum(0.7 * sigma + 0.3 * elite.std(0), 0.02 * (HI - LO))
            top = rows[order[0]]
            summary = dict(round=rnd, score=float(scores[order[0]]), mean_steps=float(np.mean([r["n_steps"] for r in top])),
                           max_steps=int(max(r["n_steps"] for r in top)), mean_end=float(np.mean([r["end_s"] for r in top])),
                           strap=float(np.median([r["peak_strap_N"] for r in top])),
                           up_at_end=int(sum(not r["fell"] for r in top)),
                           over_speed=float(np.mean([r.get("over_speed", 0.) for r in top])),
                           all_max_steps=int(max(r["n_steps"] for rr in rows for r in rr)), secs=round(time.time() - t0, 1))
            log.write(json.dumps(summary) + "\n")
            log.flush()
            if summary["score"] > best["score"]:
                best = dict(summary, params=to_params(pop[order[0]]))
                (OUT / "best.json").write_text(json.dumps(best, indent=1))
                try:
                    publish(pop[order[0]], rnd, summary)
                except Exception as exc:
                    log.write(json.dumps(dict(round=rnd, render_error=repr(exc)[:300])) + "\n")
                    log.flush()
    log.write(json.dumps(dict(done=True, rounds=rnd, best=best.get("score"))) + "\n")


if __name__ == "__main__":
    main()
