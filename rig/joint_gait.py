"""Search two consecutive swings from the same continuous simulation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import count
from pathlib import Path
import shutil

import numpy as np

from contact_swing import (CONTACT_CENTER, CONTACT_SPAN, PATH_CENTER, PATH_SPAN, RESEAT_CENTER, RESEAT_SPAN,
                           SUPPORT_CENTER, SUPPORT_SPAN)
from continuous_train import MIN_FREE_BYTES, exclusive, read, stage_checkpoint, write
from landing_planner import restore, snapshot
from repeat_gait import action_from_json, action_json, clip_shift, make_motions, prepare
from rolling_gait import load_policies, save_policy
from sequence_lab import lineage, options, swing_score, verify
from third_step import FREE_CENTER, FREE_SPAN


RIG = Path(__file__).resolve().parent
RECOVERY = RIG / "walking" / "recovery"
EIGHTH = "repeat-pair-six-verify-step-8.json"
START = "repeat-pair-six-verify-step-7.json"
PATH_BOUNDS = {len(center): (center, span) for center, span in (
    (PATH_CENTER, PATH_SPAN), (RESEAT_CENTER, RESEAT_SPAN), (SUPPORT_CENTER, SUPPORT_SPAN))}
WIDTH = len(FREE_CENTER) + len(CONTACT_CENTER) + len(SUPPORT_CENTER) + 1
WORKER = None


def mutate(action, delta):
    a = len(FREE_CENTER)
    b = a + len(CONTACT_CENTER)
    center, span = PATH_BOUNDS[len(action.path)]
    return replace(action,
                   values=clip_shift(action.values, FREE_CENTER, FREE_SPAN, delta[:a]),
                   contact=clip_shift(action.contact, CONTACT_CENTER, CONTACT_SPAN, delta[a:b]),
                   path=clip_shift(action.path, center, span, delta[b:b + len(center)]),
                   seconds=float(np.clip(action.seconds + .60 * np.tanh(delta[-1]), 1.40, 2.60)))


def seed_policy(path):
    return load_policies([path])[-1]


def prepare_worker(args, sources):
    global WORKER
    _, tuning, chain = prepare(args)
    WORKER = chain, snapshot(chain), sources, make_motions(chain, tuning, sources)


def evaluate(candidate):
    chain, begin, sources, motions = WORKER
    restore(chain, begin)
    rows = []
    for source, delta, motion in zip(sources, candidate, motions):
        action = mutate(source, delta)
        motion.contact, motion.tip_path = action.contact, action.path
        row = motion.walk(action.values, action.seconds)
        rows.append(row)
        if not row["strict"]:
            break
    last = rows[-1]
    score = swing_score(last, balanced=True, travel_weight=18, drift_weight=130)
    score -= (85 * max(0., .102 - last["advance_m"])
              + 12 * max(0., .27 - last["final_mounted_s"])
              + 240 * max(0., last["drift_m"] - .019)
              + 10 * max(0., .11 - last["single_support_s"]))
    if len(rows) == 2:
        score += .12 * swing_score(rows[0], balanced=False, travel_weight=8)
    return (sum(row["strict"] for row in rows), float(score)), rows


def archive(folder, start, generation, sources, incumbent, metrics):
    route = lineage(start)
    tag = f"joint-g{generation:06d}"
    for step, source, delta, row in zip((8, 9), sources, incumbent, metrics):
        path = folder / f"{tag}-step-{step}.json"
        if not path.exists():
            save_policy(folder, tag, route, step, mutate(source, delta), row)
        route.append((path, {}))
    return path


def fit(args, folder, log):
    args.start = folder / START
    state_path = folder / "state.json"
    rng = np.random.default_rng(args.seed)
    if state_path.exists():
        state = read(state_path)
        if state.get("verified"):
            print(f"Already verified {state['verified']}", file=log, flush=True)
            return
        rng.bit_generator.state = state["rng"]
    else:
        stage_checkpoint(folder, START)
        sources = [seed_policy(RECOVERY / EIGHTH), seed_policy(args.ninth_seed)]
        if [s.side for s in sources] != [0, 1] or any(
                s.contact is None or s.path is None or len(s.path) not in PATH_BOUNDS for s in sources):
            raise ValueError("Expected supported eighth and ninth swing seeds")
        zeros = np.zeros((2, WIDTH)).tolist()
        state = {"generation": 0, "sources": [action_json(s) for s in sources], "center": zeros,
                 "incumbent": zeros, "spread": np.full((2, WIDTH), .32).tolist(), "best": [-1, -1e9]}
    sources = [action_from_json(action) for action in state["sources"]]
    center, incumbent, spread = (np.asarray(state[key]) for key in ("center", "incumbent", "spread"))
    best = tuple(state["best"])
    stop = folder / "stop.request"
    stop.unlink(missing_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=prepare_worker, initargs=(args, sources)) as pool:
        for _ in range(args.generations) if args.generations else count():
            if stop.exists() or shutil.disk_usage(folder).free < MIN_FREE_BYTES:
                print("Training stopped at the last saved generation.", file=log, flush=True)
                return
            generation = state["generation"] + 1
            if generation % 28 == 1 and generation > 1:
                center = incumbent.copy()
                spread = np.maximum(spread, .38)
            samples = rng.normal(center, spread, (args.population - 2, 2, WIDTH))
            samples[::3, 0] = incumbent[0]
            samples[1::3, 1] = incumbent[1]
            candidates = np.asarray([incumbent, center, *np.clip(samples, -3., 3.)])
            ratings = list(pool.map(evaluate, candidates))
            order = sorted(range(len(ratings)), key=lambda i: ratings[i][0], reverse=True)
            rank, rows = ratings[order[0]]
            improved = rank > best
            if improved:
                incumbent, best = candidates[order[0]].copy(), rank
                state["metrics"] = rows
            if generation == 1 or generation % args.archive_every == 0 or (improved and best[0] == 2):
                path = archive(folder, args.start, generation, sources, incumbent, state["metrics"])
                state["snapshot"] = path.name
                if improved and best[0] == 2:
                    report = verify(args, path)
                    write(path.with_name(f"{path.stem}-live.json"), report)
                    if report["cases"][0]["passed"] and len(report["passes_by_step"]) == 9:
                        state["verified"] = path.name
            elite = candidates[order[:max(4, args.population // 5)]]
            center = .24 * center + .76 * elite.mean(axis=0)
            spread = np.maximum(.035, .74 * spread + .26 * elite.std(axis=0))
            state.update(generation=generation, center=center.tolist(), incumbent=incumbent.tolist(),
                         spread=spread.tolist(), best=list(best), rng=rng.bit_generator.state)
            write(state_path, state)
            last = state["metrics"][-1]
            print(f"Generation {generation}: {best[0]}/2 strict, score {best[1]:.3f}, "
                  f"swing {7 + len(state['metrics'])} advanced {last['advance_m'] * 1000:.0f} mm, "
                  f"both pegs loaded {last['final_mounted_s']:.2f} s", file=log, flush=True)
            if state.get("verified"):
                print(f"Verified nine nominal steps: {state['verified']}", file=log, flush=True)
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser, fixtures=False)
    parser.add_argument("--directory", type=Path, default=RIG / "walking" / "joint-training")
    parser.add_argument("--ninth-seed", type=Path, default=RECOVERY / "ninth-short-reach-seed-913019-g0050.json")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--population", type=int, default=22)
    parser.add_argument("--generations", type=int, default=0, help="zero runs until stopped or verified")
    parser.add_argument("--archive-every", type=int, default=8)
    args = parser.parse_args()
    if args.generations < 0 or args.population < 6 or min(args.workers, args.archive_every) < 1:
        parser.error("Invalid worker, generation, population, or archive setting")
    args.shove, args.variations, args.strength, args.grip = 0., 0, 0., 0.
    folder = args.directory.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with exclusive(folder / "trainer.lock"), (folder / "training.log").open("a", encoding="utf-8") as log:
        fit(args, folder, log)


if __name__ == "__main__":
    main()
