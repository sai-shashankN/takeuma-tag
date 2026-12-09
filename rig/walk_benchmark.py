"""Run paired, continuous tests of two-step placement and handoff readiness."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmark_balance import get_policy
from gait_feedback import FeedbackChain, FORMAT as FEEDBACK_FORMAT, SHAPE, fixtures, load_feedback
from ppo_balance import mean_action
from ppo_swing import FORMAT as PPO_FORMAT, unpack as load_ppo
from walk_curriculum import FEATURE_COUNT, FORMAT as ADAPT_FORMAT, NAMES, decode, load_tuning
from walk_handoff import BridgeChain, FORMAT as HANDOFF_FORMAT, capture_point, unpack


SUITES = {
    "screen": (617_819, 24, .022, .085, 4.0),
    "holdout": (731_297, 36, .024, .09, 4.5),
    "wide": (512_907, 40, .039, .145, 7.0),
}
RUNTIME = None


def read_actor(path):
    blank = np.zeros((len(NAMES), FEATURE_COUNT))
    if path is None:
        return "previous", partial(FeedbackChain, matrix=blank)
    config = json.loads(path.read_text(encoding="utf-8"))
    method = config.get("format")
    if method == ADAPT_FORMAT:
        return method, partial(FeedbackChain, matrix=decode(config))
    if method == FEEDBACK_FORMAT:
        _, weights, launch = load_feedback(path)
        return method, partial(FeedbackChain, matrix=launch, feedback=weights)
    if method == HANDOFF_FORMAT:
        _, bridge, feedback, launch = unpack(path)
        return method, partial(BridgeChain, matrix=launch, feedback=feedback, bridge=bridge)
    if method == PPO_FORMAT:
        _, actor, teacher, launch = load_ppo(path)
        return method, partial(FeedbackChain, matrix=launch,
                               actor=lambda obs: np.tanh(mean_action(actor, teacher, obs)))
    raise ValueError(f"Unsupported second-step checkpoint: {path.name}")


def metrics(row, sim):
    second = row["second_step"]
    if second is None:
        return {**row, "ready": False}
    error, velocity = capture_point(sim)
    distance = float(np.linalg.norm(error))
    ready = bool(second["passed"] and distance <= .045 and -.065 <= velocity[0] <= .21)
    return {**row, "ready": ready, "capture_distance_m": round(distance, 4),
            "com_velocity_m_s": velocity.round(4).tolist()}


def worker_start(baseline, first, tuning, paths):
    global RUNTIME
    RUNTIME = baseline, get_policy(first), tuning, [read_actor(path)[1] for path in paths]


def run_case(case):
    baseline, controller, tuning, variants = RUNTIME
    row = {"start": case.trial.case.__dict__, "grip_scale": case.trial.friction_scale, "push": case.push}
    outcomes = []
    for factory in variants:
        sim = factory(baseline, controller, case.trial, push=case.push)
        outcomes.append(metrics(sim.verify(tuning), sim))
    return row, outcomes


def summarize(rows):
    placed = [row["second_step"] for row in rows if row["passed"]]
    return {
        "trials": len(rows), "launched": sum(row["second_step"] is not None for row in rows),
        "placed": len(placed), "ready": sum(row["ready"] for row in rows),
        "falls_after_launch": sum(row["second_step"] is not None and row["second_step"]["fell"] for row in rows),
        "median_placed_drift_m": round(float(np.median([row["support_drift_m"] for row in placed])), 4) if placed else None,
        "median_placed_advance_m": round(float(np.median([row["second_tip_advance_m"] for row in placed])), 4) if placed else None,
    }


def benchmark(args):
    seed, count, strength, grip, push = SUITES[args.suite]
    paths = [None, *args.candidates]
    names = ["previous", *(path.stem for path in args.candidates)]
    cases = tuple(fixtures(seed, count, strength, grip, push))
    tuning = load_tuning(args.tuning)
    initializer = (args.baseline, args.first, tuning, paths)
    if args.workers == 1:
        worker_start(*initializer)
        results = list(map(run_case, cases))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_start,
                                 initargs=initializer) as pool:
            results = list(pool.map(run_case, cases))
    cases_out = [{**case, **dict(zip(names, outcomes))} for case, outcomes in results]
    summary = {name: summarize([row[name] for row in cases_out]) for name in names}
    fingerprints = {path.stem: hashlib.sha256(path.read_bytes()).hexdigest() for path in args.candidates}
    return {"suite": args.suite, "seed": seed, "velocity_m_s": strength, "grip_fraction": grip,
            "shove_limit_n": push, "total": count, "summary": summary,
            "checkpoint_hashes": fingerprints, "cases": cases_out}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path, nargs="+")
    parser.add_argument("--suite", choices=tuple(SUITES), default="holdout")
    parser.add_argument("--workers", type=int, default=4)
    rig = Path(__file__).resolve().parent
    parser.add_argument("--first", type=Path, default=rig / "plant-profile.json")
    parser.add_argument("--baseline", type=Path, default=rig / "step-policy.json")
    parser.add_argument("--tuning", type=Path, default=rig / "chained-tune.json")
    args = parser.parse_args()
    names = [path.stem for path in args.candidates]
    if len(set(names)) != len(names) or "previous" in names or args.workers < 1:
        parser.error("use unique candidate names and at least one worker")
    print(json.dumps(benchmark(args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
