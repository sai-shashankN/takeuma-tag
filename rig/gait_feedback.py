"""Train feedback during the second swing and its return to double support."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
import json
import os
from pathlib import Path
import time

import mujoco
import numpy as np

from balance_lab import Trial, starts
from benchmark_balance import get_policy
from probe import smoothstep
from recovery import write_checkpoint
from walk_curriculum import (AdaptiveChain, FEATURE_COUNT, NAMES, ScenarioCache, decode,
                             load_tuning, score)


FORMAT = "takeuma-swing-feedback-v1"
SIGNALS = 8
SAGITTAL_ROWS = 5
LATERAL_ROWS = 3
SHAPE = (SAGITTAL_ROWS + LATERAL_ROWS, SIGNALS)
WORKER = None


@dataclass(frozen=True)
class Fixture:
    trial: Trial
    push: tuple[float, int, float] | None = None


def fixtures(seed, count, strength, grip, shove):
    rng = np.random.default_rng(seed + 817)
    for index, trial in enumerate(starts(seed, count - 1, strength, grip)):
        push = None
        if index and shove > 0 and index % 2:
            push = (float(rng.choice([.94, 1.32, 1.66])), int(rng.integers(2)),
                    float(rng.uniform(.55 * shove, shove) * rng.choice([-1, 1])))
        yield Fixture(trial, push)


class FeedbackChain(AdaptiveChain):
    def __init__(self, baseline, controller, trial, matrix, feedback=None, push=None, actor=None):
        super().__init__(baseline, controller, trial, matrix)
        self.feedback = feedback if feedback is not None else np.zeros(SHAPE)
        self.push = push
        self.actor = actor

    def continue_step(self, tempo, roll_gain, swing_gain, fore, lean, knee, elbow, observer=None):
        self.begin_feedback()
        result = super().continue_step(tempo, roll_gain, swing_gain, fore, lean, knee, elbow, observer)
        self.data.xfrc_applied[self.robot.rider] = 0.0
        result["shove_impulse_n_s"] = round(self.impulse, 4)
        result["peak_motor_correction_rad"] = round(self.peak_action, 4)
        return result

    def begin_feedback(self):
        self.swing_start = float(self.data.time)
        self.tip_start = self.data.geom_xpos[self.robot.tip_ids].copy()
        self.feedback_tick = 0
        self.sample_ticks = round(.02 / self.dt)
        self.action = np.zeros(SHAPE[0])
        self.impulse = 0.0
        self.peak_action = 0.0
        self.apply_feedback = self.actor is not None or bool(np.any(self.feedback))

    def signals(self):
        robot, d = self.robot, self.data
        mujoco.mj_subtreeVel(self.model, d)
        com = d.subtree_com[robot.rider]
        velocity = d.subtree_linvel[robot.rider, :2]
        positions = d.geom_xpos[robot.tip_ids]
        offset = com[:2] + velocity * np.sqrt(max(.4, com[2]) / 9.81) - positions[:, :2].mean(axis=0)
        delta = positions - self.tip_start
        frame = d.xmat[robot.rider]
        pitch = np.arctan2(frame[2], frame[8])
        roll = np.arctan2(-frame[5], frame[8])
        wx, wy = d.qvel[3:5]
        tips, pegs, _ = robot.probe.contacts()
        x = [1., offset[0] / .12, velocity[0] / .35, pitch / .20, wy / 1.4,
             delta[1, 0] / .035, delta[0, 2] / .045, (delta[0, 0] - .16) / .085]
        y = [1., offset[1] / .13, velocity[1] / .40, roll / .20, wx / 1.4,
             delta[1, 1] / .035, (tips["right"] - tips["left"]) / 370,
             (pegs["right"] - pegs["left"]) / 240]
        return np.clip(x, -3, 3), np.clip(y, -3, 3)

    def observation(self):
        data, robot = self.data, self.robot
        x, y = self.signals()
        time_fraction = self.feedback_tick * self.dt / 2.25
        z = (data.xpos[robot.rider, 2] - .79) / .12
        swing = (data.geom_xpos[robot.tip_ids[0]] - self.tip_start[0]) / [.20, .10, .06]
        support = (data.geom_xpos[robot.tip_ids[1]] - self.tip_start[1]) / [.035, .035, .03]
        return np.clip(np.array([*x, *y, time_fraction, 1-time_fraction, z, *swing, *support,
                                 *self.action], dtype=np.float32), -4, 4)

    def controls(self, base, phase, roll_gain, swing_gain, settle):
        super().controls(base, phase, roll_gain, swing_gain, settle)
        robot, data = self.robot, self.data
        elapsed = self.feedback_tick * self.dt
        if self.push:
            when, axis, force = self.push
            active = round(when / self.dt) <= self.feedback_tick < round((when + .08) / self.dt)
            applied = force if active else 0.0
            data.xfrc_applied[robot.rider, axis] = applied
            self.impulse += applied * self.dt
        blend = smoothstep((elapsed - .98) / .44)
        if self.apply_feedback and blend:
            if self.feedback_tick % self.sample_ticks == 0:
                if self.actor is None:
                    x, y = self.signals()
                    sagittal = np.tanh(self.feedback[:SAGITTAL_ROWS] @ x)
                    lateral = np.tanh(self.feedback[SAGITTAL_ROWS:] @ y)
                    self.action = np.concatenate([sagittal, lateral])
                else:
                    self.action = self.actor(self.observation())
            pitch, knee, elbow, pole, support_elbow, roll, arm, sole = blend * self.action
            ids = robot.ids
            ctrl = data.ctrl
            offset = np.zeros_like(ctrl)
            offset[ids["hip_pitch"]] += .23 * pitch
            offset[ids["ankle_pitch"]] -= .23 * pitch
            offset[ids["knee"][0]] += .30 * knee
            offset[ids["ankle_pitch"][0]] -= .30 * knee
            for side, bend in enumerate((.28 * elbow, .19 * support_elbow)):
                offset[ids["elbow"][side]] += bend
                offset[ids["shoulder_pitch"][side]] -= .5 * bend
                offset[ids["wrist_pitch"][side]] -= .5 * bend
            offset[ids["wrist_pitch"]] += .25 * pole
            offset[ids["hip_roll"]] += .25 * roll
            offset[ids["ankle_roll"]] -= .25 * roll
            offset[ids["shoulder_roll"]] += .26 * arm
            offset[ids["wrist_roll"]] -= .26 * arm
            offset[ids["ankle_roll"][0]] += .26 * sole
            self.peak_action = max(self.peak_action, float(np.max(np.abs(offset))))
            np.clip(ctrl + offset, robot.low, robot.high, out=ctrl)
        self.feedback_tick += 1


def load_feedback(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    weights = np.asarray(config["feedback"], dtype=float)
    launch = np.asarray(config["launch"], dtype=float)
    if (config.get("format") != FORMAT or weights.shape != SHAPE
            or launch.shape != (len(NAMES), FEATURE_COUNT)
            or not (np.isfinite(weights).all() and np.isfinite(launch).all())):
        raise ValueError("Invalid feedback checkpoint")
    return config, weights, launch


class FeedbackCache(ScenarioCache):
    def __init__(self, baseline, first, tuning, launch):
        super().__init__(baseline, first, tuning, partial(FeedbackChain, matrix=launch))

    def rollout_feedback(self, fixture, feedback):
        chain = self.reset_at_launch(fixture.trial)
        if chain is None:
            return None
        chain.feedback = feedback
        chain.push = fixture.push
        return chain.continue_step(*self.targets)


def measure(cache, dataset, weights):
    rows = [cache.rollout_feedback(case, weights) for case in dataset]
    values = [score(row) for row in rows]
    return (sum(row is not None and row["passed"] for row in rows),
            .72 * float(np.mean(values)) + .28 * min(values))


def init_worker(baseline, first, tuning, launch):
    global WORKER
    WORKER = FeedbackCache(baseline, first, tuning, launch)


def fitness(job):
    weights, dataset = job
    return measure(WORKER, dataset, weights)


def search(args, tuning, launch, initial):
    rng = np.random.default_rng(args.seed)
    validation = tuple(fixtures(args.seed + 7691, 18, args.strength, args.grip, args.shove))
    training = tuple(fixtures(args.seed + 85739, 28, args.strength, args.grip, args.shove))
    cache = FeedbackCache(args.baseline, args.first, tuning, launch)
    center = initial.copy()
    winner = center.copy()
    spread = np.full(SHAPE, args.spread)
    best = measure(cache, validation, winner)
    start = time.perf_counter()

    def save(generation):
        write_checkpoint(args.output, {
            "format": FORMAT, "method": "CEM", "generation": generation, "seed": args.seed,
            "strength_m_s": args.strength, "grip_fraction": args.grip, "shove_limit_n": args.shove,
            "validation_passes": best[0], "validation_total": len(validation),
            "validation_score": round(best[1], 6), "first": args.first.name, "tuning": args.tuning.name,
            "launch": launch.tolist(), "feedback": winner.tolist(),
        })

    save(0)
    print(f"Feedback initial {best[0]}/{len(validation)} | {best[1]:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(args.baseline, args.first, tuning, launch)) as pool:
        for generation in range(1, args.generations + 1):
            indices = rng.choice(len(training) - 1, args.batch - 1, replace=False) + 1
            dataset = (training[0], *(training[i] for i in indices))
            random = np.clip(rng.normal(center, spread, (args.population - 2, *SHAPE)), -4, 4)
            samples = [winner, center, *random]
            outcomes = list(pool.map(fitness, ((w, dataset) for w in samples)))
            ranked = sorted(range(len(outcomes)), key=outcomes.__getitem__, reverse=True)
            elite = np.stack([samples[i] for i in ranked[:max(4, args.population // 6)]])
            center = .20 * center + .80 * elite.mean(axis=0)
            spread = np.maximum(.023, .72 * spread + .28 * elite.std(axis=0))
            for candidate in (samples[ranked[0]], center):
                evaluation = measure(cache, validation, candidate)
                if evaluation > best:
                    winner, best = candidate.copy(), evaluation
                    save(generation)
            if generation == 1 or generation % 5 == 0 or generation == args.generations:
                print(f"Feedback {generation}/{args.generations} | {best[0]}/{len(validation)} | "
                      f"{best[1]:.3f} | {time.perf_counter() - start:.1f} s", flush=True)


def evaluate(args, tuning, weights, launch):
    controller = get_policy(args.first)
    rows = []
    zero_launch, zero_feedback = np.zeros_like(launch), np.zeros_like(weights)
    for case in fixtures(args.seed, args.count, args.strength, args.grip, args.shove):
        row = {"start": case.trial.case.__dict__, "grip_scale": case.trial.friction_scale, "push": case.push}
        for name, adaptive, feedback in (("previous", zero_launch, zero_feedback),
                                         ("launch_only", launch, zero_feedback),
                                         ("feedback", launch, weights)):
            chain = FeedbackChain(args.baseline, controller, case.trial, adaptive, feedback, case.push)
            row[name] = chain.verify(tuning)
        rows.append(row)
    return {
        "seed": args.seed, "velocity_m_s": args.strength, "grip_fraction": args.grip, "shove_n": args.shove,
        "total": len(rows), "cases": rows,
        "summary": {key: sum(row[key]["passed"] for row in rows)
                    for key in ("previous", "launch_only", "feedback")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    rig = Path(__file__).resolve().parent
    parser.add_argument("--first", type=Path, default=rig / "plant-profile.json")
    parser.add_argument("--baseline", type=Path, default=rig / "step-policy.json")
    parser.add_argument("--tuning", type=Path, default=rig / "chained-tune.json")
    parser.add_argument("--launch", type=Path)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--output", type=Path, default=rig / "feedback-experiment.json")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--generations", type=int, default=85)
    parser.add_argument("--population", type=int, default=26)
    parser.add_argument("--batch", type=int, default=5)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--spread", type=float, default=.10)
    parser.add_argument("--strength", type=float, default=.025)
    parser.add_argument("--grip", type=float, default=.09)
    parser.add_argument("--shove", type=float, default=4)
    args = parser.parse_args()
    if args.seed is None:
        args.seed = 485_721 if args.mode == "train" else 641_932
    if (not all(np.isfinite(v) for v in (args.strength, args.grip, args.shove, args.spread))
            or min(args.workers, args.generations, args.count) < 1 or args.population < 6
            or not 2 <= args.batch <= 28 or args.spread <= 0 or not 0 <= args.grip < 1
            or min(args.strength, args.shove) < 0):
        parser.error("invalid simulation or search settings")
    tuning = load_tuning(args.tuning)
    if args.mode == "train":
        launch = np.zeros((len(NAMES), FEATURE_COUNT))
        initial = np.zeros(SHAPE)
        if args.initial:
            _, initial, launch = load_feedback(args.initial)
        if args.launch:
            launch = decode(json.loads(args.launch.read_text(encoding="utf-8")))
        search(args, tuning, launch, initial)
    else:
        _, weights, launch = load_feedback(args.output)
        print(json.dumps(evaluate(args, tuning, weights, launch), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
