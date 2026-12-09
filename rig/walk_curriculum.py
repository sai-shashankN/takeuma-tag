"""Fit the second stilt swing to the measured state of the first landing."""

import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import mujoco
import numpy as np

from balance_lab import starts
from benchmark_balance import get_policy
from chained_probe import Continuation
from recovery import write_checkpoint


FORMAT = "takeuma-adaptive-swing-v1"
FEATURE_COUNT = 8
NAMES = ("tempo", "roll_gain", "swing_gain", "fore", "lean", "knee", "elbow")
MAX_CORRECTION = np.array([.19, .40, .37, .17, .17, .26, .25])
SELECTION_SEED = 582_947
HOLDOUT_SEED = 620_873
WORKER = None


def load_tuning(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))["best"]


def nominal_settings(tuning):
    return np.array([tuning["tempo"], tuning["roll_gain"], tuning["swing_gain"],
                     *tuning["settling_offsets_rad"]])


def landing_features(chain):
    m, d = chain.model, chain.data
    robot = chain.robot
    mujoco.mj_subtreeVel(m, d)
    pressure_midpoint = d.geom_xpos[robot.tip_ids, :2].mean(axis=0)
    com_offset = d.subtree_com[robot.rider, :2] - pressure_midpoint
    vx, vy = d.subtree_linvel[robot.rider, :2]
    frame = d.xmat[robot.rider]
    pitch = np.arctan2(frame[2], frame[8])
    roll = np.arctan2(-frame[5], frame[8])
    stance = d.geom_xpos[robot.tip_ids[1], 0] - d.geom_xpos[robot.tip_ids[0], 0]
    return np.clip([1., com_offset[0] / .10, com_offset[1] / .08, vx / .09, vy / .10,
                    pitch / .20, roll / .20, (stance - .107) / .035], -3., 3.)


def adapt(settings, matrix, features):
    controls = settings + MAX_CORRECTION * np.tanh(matrix @ features)
    controls[:3] = np.maximum(controls[:3], [.55, .45, .50])
    return controls


def decode(record):
    matrix = np.array(record["weights"], dtype=float)
    if (record.get("format") != FORMAT or matrix.shape != (len(NAMES), FEATURE_COUNT)
            or not np.isfinite(matrix).all()):
        raise ValueError("Invalid adaptive swing checkpoint")
    return matrix


class AdaptiveChain(Continuation):
    def __init__(self, baseline, controller, trial, matrix):
        super().__init__(baseline, controller, trial)
        self.matrix = matrix

    def continue_step(self, tempo, roll_gain, swing_gain, fore, lean, knee, elbow, observer=None):
        source = np.array([tempo, roll_gain, swing_gain, fore, lean, knee, elbow])
        observed = landing_features(self)
        targets = adapt(source, self.matrix, observed)
        result = super().continue_step(*targets, observer=observer)
        result["launch_features"] = observed.tolist()
        result["adapted_settings"] = dict(zip(NAMES, targets.tolist()))
        return result


class ScenarioCache:
    def __init__(self, baseline, controller, tuning, chain_factory=Continuation):
        self.baseline = baseline
        self.controller = get_policy(controller)
        self.tuning = tuning
        self.chain_factory = chain_factory
        self.launch = tuning["start_s"]
        self.targets = nominal_settings(tuning)
        self.cases = OrderedDict()

    def reset_at_launch(self, trial):
        chain = self.cases.get(trial)
        if chain is None:
            chain = self.chain_factory(self.baseline, self.controller, trial)
            chain.record_first((self.launch,))
            if chain.env.final_loaded < .25 or not chain.env.metrics()["valid_prefix"]:
                chain.states.clear()
            self.cases[trial] = chain
            if len(self.cases) > 44:
                self.cases.popitem(last=False)
        else:
            self.cases.move_to_end(trial)
        if not chain.states:
            return None
        mujoco.mj_setState(chain.model, chain.data, chain.states[self.launch], chain.mode)
        mujoco.mj_forward(chain.model, chain.data)
        return chain

    def rollout(self, trial, matrix):
        chain = self.reset_at_launch(trial)
        if chain is None:
            return None
        targets = adapt(self.targets, matrix, landing_features(chain))
        return chain.continue_step(*targets)


def score(row):
    if row is None:
        return 0.0
    contact = min(.32, row["final_mounted_s"])
    slide = max(0., row["support_drift_m"] - .015)
    short = max(0., .10 - row["second_tip_advance_m"])
    return row["score"] + 2.8 * contact - 25 * slide - 12 * short


def measure(cache, trials, matrix):
    rows = [cache.rollout(trial, matrix) for trial in trials]
    values = [score(row) for row in rows]
    passes = sum(row is not None and row["passed"] for row in rows)
    return passes, .75 * float(np.mean(values)) + .25 * min(values)


def init_worker(baseline, controller, tuning):
    global WORKER
    WORKER = ScenarioCache(baseline, controller, tuning)


def collect(job):
    matrix, trials = job
    return measure(WORKER, trials, matrix)


def train(args, tuning):
    rng = np.random.default_rng(args.seed)
    validation = tuple(starts(SELECTION_SEED + args.seed, 17, args.strength, .06))
    training = tuple(starts(args.seed + 89_619, 27, args.strength, .07))
    local = ScenarioCache(args.baseline, args.first, tuning)
    columns = 1 if args.fixed else FEATURE_COUNT
    shape = (len(NAMES), columns)
    center = np.zeros(shape)
    if args.initial:
        previous = decode(json.loads(args.initial.read_text(encoding="utf-8")))
        center[:] = previous[:, :columns]
    zeros = np.zeros((len(NAMES), FEATURE_COUNT - columns))

    def expand(weights):
        return np.hstack((weights, zeros))

    spread = np.full(shape, args.spread)
    champion = center.copy()
    best = measure(local, validation, expand(champion))
    began = time.monotonic()

    def save(generation):
        write_checkpoint(args.output, {
            "format": FORMAT, "method": "CEM", "fixed": args.fixed, "generation": generation,
            "seed": args.seed, "first": args.first.name, "tuning": args.tuning.name,
            "strength_m_s": args.strength, "validation_passes": best[0],
            "validation_total": len(validation), "validation_score": round(best[1], 6),
            "weights": expand(champion).tolist(),
        })

    save(0)
    print(f"Initial selection {best[0]}/{len(validation)} | {best[1]:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(args.baseline, args.first, tuning)) as pool:
        for generation in range(1, args.generations + 1):
            chosen = rng.choice(len(training) - 1, args.batch - 1, replace=False) + 1
            trials = (training[0], *(training[i] for i in chosen))
            probes = np.clip(rng.normal(center, spread, (args.population - 2, *shape)), -4, 4)
            candidates = [champion, center, *probes]
            outcomes = list(pool.map(collect, ((expand(w), trials) for w in candidates)))
            indices = sorted(range(len(outcomes)), key=outcomes.__getitem__, reverse=True)
            elite = np.stack([candidates[i] for i in indices[:max(4, args.population // 6)]])
            center = .23 * center + .77 * elite.mean(axis=0)
            spread = np.maximum(.030, .72 * spread + .28 * elite.std(axis=0))
            for candidate in (candidates[indices[0]], center):
                result = measure(local, validation, expand(candidate))
                if result > best:
                    best, champion = result, candidate.copy()
                    save(generation)
            if generation == 1 or generation % 5 == 0 or generation == args.generations:
                print(f"Swing {generation}/{args.generations} | {best[0]}/{len(validation)} | "
                      f"score {best[1]:.3f} | {time.monotonic() - began:.1f} s", flush=True)


def evaluate(args, tuning):
    controller = get_policy(args.first)
    record = json.loads(args.output.read_text(encoding="utf-8"))
    matrix = decode(record)
    rows = []
    for trial in starts(args.seed, args.count - 1, args.strength, args.grip):
        prior = Continuation(args.baseline, controller, trial).verify(tuning)
        learned = AdaptiveChain(args.baseline, controller, trial, matrix).verify(tuning)
        rows.append({"start": trial.case.__dict__, "grip_scale": trial.friction_scale,
                     "previous": prior, "candidate": learned})
    return {
        "seed": args.seed, "strength_m_s": args.strength, "grip_fraction": args.grip,
        "cases": rows, "total": len(rows),
        "previous_passes": sum(row["previous"]["passed"] for row in rows),
        "candidate_passes": sum(row["candidate"]["passed"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    rig = Path(__file__).resolve().parent
    parser.add_argument("--first", type=Path, default=rig / "plant-profile.json")
    parser.add_argument("--baseline", type=Path, default=rig / "step-policy.json")
    parser.add_argument("--tuning", type=Path, default=rig / "chained-tune.json")
    parser.add_argument("--output", type=Path, default=rig / "adaptive-swing-experiment.json")
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--strength", type=float, default=.021)
    parser.add_argument("--grip", type=float, default=.08)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--generations", type=int, default=80)
    parser.add_argument("--population", type=int, default=30)
    parser.add_argument("--batch", type=int, default=5)
    parser.add_argument("--spread", type=float, default=.14)
    parser.add_argument("--fixed", action="store_true", help="fit shared settings instead of state-dependent ones")
    args = parser.parse_args()
    if args.seed is None:
        args.seed = 640_881 if args.mode == "train" else HOLDOUT_SEED
    if not all(np.isfinite(v) for v in (args.strength, args.grip, args.spread)):
        parser.error("configuration must be finite")
    if (args.strength < 0 or not 0 <= args.grip < 1 or args.spread <= 0
            or min(args.count, args.workers, args.generations) < 1
            or args.population < 6 or not 2 <= args.batch <= 28):
        parser.error("invalid training or evaluation settings")
    tuning = load_tuning(args.tuning)
    if args.mode == "train":
        train(args, tuning)
    else:
        print(json.dumps(evaluate(args, tuning), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
