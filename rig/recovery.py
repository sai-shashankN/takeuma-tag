"""Train joint corrections that catch the rider after the scripted stilt step."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time

import mujoco
import numpy as np

from probe import Probe, SIDES


TAKEOVER_SECONDS = 1.60
CONTROL_STEPS = 10
CHECKPOINT_VERSION = 2
SAGITTAL_ACTIONS = 5
LATERAL_ACTIONS = 4
FEATURES = 5
SAGITTAL_WEIGHTS = SAGITTAL_ACTIONS * FEATURES
SHARED_WEIGHTS = (SAGITTAL_ACTIONS + LATERAL_ACTIONS) * FEATURES
STEP_FEATURES = 3
STEP_WEIGHTS = 4 * STEP_FEATURES
ENGINE = None


@dataclass(frozen=True)
class Start:
    label: str
    velocity_x: float = 0.0
    velocity_y: float = 0.0
    timing_offset: float = 0.0
    motor_scale: float = 1.0


class Recovery:
    def __init__(self, scenario="step", takeover=None):
        self.probe = Probe(scenario)
        self.scenario = scenario
        default_takeover = TAKEOVER_SECONDS if scenario == "step" else 0.35
        self.takeover_seconds = default_takeover if takeover is None else takeover
        self.model = self.probe.model
        self.data = self.probe.data
        self.rider = self.probe.rider
        self.tip_ids = [self.probe.tips[side] for side in SIDES]
        self.dt = self.model.opt.timestep * CONTROL_STEPS
        self.state_type = mujoco.mjtState.mjSTATE_INTEGRATION
        self.initial = {}
        tags = self.probe.actuators
        self.ids = {
            joint: np.array([tags[f"{side}_{joint}"] for side in SIDES])
            for joint in ("hip_pitch", "knee", "ankle_pitch", "shoulder_pitch",
                          "elbow", "wrist_pitch", "hip_roll", "ankle_roll",
                          "shoulder_roll", "wrist_roll")
        }
        self.low, self.high = self.model.actuator_ctrlrange.T.copy()
        self.force_range = self.model.actuator_forcerange.copy()
        self.origin = self.data.geom_xpos[self.tip_ids, :2].copy()

    def reset(self):
        self.model.actuator_forcerange[:] = self.force_range
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def restore_start(self, case):
        d = self.data
        step = round((self.takeover_seconds + case.timing_offset) / self.model.opt.timestep)
        if step not in self.initial:
            self.reset()
            for _ in range(step):
                self.probe.step()
            state = np.empty(mujoco.mj_stateSize(self.model, self.state_type))
            mujoco.mj_getState(self.model, d, state, self.state_type)
            self.probe.command()
            self.initial[step] = state, d.ctrl.copy()
        state, self.base_targets = self.initial[step]
        mujoco.mj_setState(self.model, d, state, self.state_type)
        d.qvel[0] += case.velocity_x
        d.qvel[1] += case.velocity_y
        self.model.actuator_forcerange[:] = self.force_range * case.motor_scale
        mujoco.mj_forward(self.model, d)
        self.landing_tips = d.geom_xpos[self.tip_ids, :2].copy()

    def apply(self, weights):
        d, m = self.data, self.model
        mujoco.mj_subtreeVel(m, d)
        com = d.subtree_com[self.rider]
        vx, vy = d.subtree_linvel[self.rider, :2]
        dx, dy = com[:2] - d.geom_xpos[self.tip_ids, :2].mean(axis=0)
        frame = d.xmat[self.rider]
        pitch = np.arctan2(frame[2], frame[8])
        roll = np.arctan2(-frame[5], frame[8])
        wx, wy = d.qvel[3:5]
        sx = np.clip([1, dx / 0.10, vx / 0.5, pitch / 0.20, wy / 1.5], -3, 3)
        sy = np.clip([1, dy / 0.15, vy / 0.5, roll / 0.20, wx / 1.5], -3, 3)
        tilt, reach, pole, foot, flex = np.tanh(weights[:SAGITTAL_WEIGHTS].reshape(-1, FEATURES) @ sx)
        lean, arm, stilt, shoe = np.tanh(weights[SAGITTAL_WEIGHTS:SHARED_WEIGHTS].reshape(-1, FEATURES) @ sy)
        targets = d.ctrl
        targets[:] = self.base_targets
        targets[self.ids["hip_pitch"]] += 0.34 * tilt
        targets[self.ids["ankle_pitch"]] += 0.30 * foot - 0.34 * tilt
        targets[self.ids["shoulder_pitch"]] += 0.33 * reach - 0.14 * flex
        targets[self.ids["elbow"]] += 0.28 * flex
        targets[self.ids["wrist_pitch"]] += 0.45 * pole - 0.33 * reach - 0.14 * flex
        targets[self.ids["hip_roll"]] += 0.31 * lean
        targets[self.ids["ankle_roll"]] += 0.27 * shoe - 0.31 * lean
        targets[self.ids["shoulder_roll"]] += 0.29 * arm
        targets[self.ids["wrist_roll"]] += 0.37 * stilt - 0.29 * arm
        if len(weights) == SHARED_WEIGHTS + STEP_WEIGHTS:
            hip, knee, reach, elbow = np.tanh(
                weights[SHARED_WEIGHTS:].reshape(-1, STEP_FEATURES) @ sx[:STEP_FEATURES],
            )
            targets[self.ids["hip_pitch"][1]] += 0.22 * hip
            targets[self.ids["knee"][1]] += 0.42 * knee
            targets[self.ids["ankle_pitch"][1]] -= 0.22 * hip + 0.42 * knee
            targets[self.ids["shoulder_pitch"][1]] += 0.27 * reach
            targets[self.ids["elbow"][1]] += 0.28 * elbow
            targets[self.ids["wrist_pitch"][1]] -= 0.27 * reach + 0.28 * elbow
        np.clip(targets, self.low, self.high, out=targets)

    def rollout(self, weights, case, seconds):
        self.restore_start(case)
        d = self.data
        end = round((seconds - d.time) / self.dt)
        score = mounted = final_mounted = 0.0
        fell = False
        hip_minimum = float(d.xpos[self.rider, 2])
        for _ in range(end):
            if weights is None:
                for _ in range(CONTROL_STEPS):
                    self.probe.step()
            else:
                self.apply(weights)
                mujoco.mj_step(self.model, d, nstep=CONTROL_STEPS)
            tips, pegs, grounded = self.probe.contacts()
            height = float(d.xpos[self.rider, 2])
            hip_minimum = min(hip_minimum, height)
            fell = bool(grounded or height < 0.50 or d.xmat[self.rider, 8] < 0.65)
            if fell:
                break
            loaded = all(tips[side] > 10 and pegs[side] > 10 for side in SIDES)
            mounted += self.dt if loaded else 0.0
            final_mounted = final_mounted + self.dt if loaded else 0.0
            tip_xy = d.geom_xpos[self.tip_ids, :2]
            com_error = np.linalg.norm(d.subtree_com[self.rider, :2] - tip_xy.mean(axis=0))
            slide = np.linalg.norm(tip_xy - self.landing_tips, axis=1).mean()
            score += self.dt * (
                1.6 + 0.8 * loaded + 0.7 * d.xmat[self.rider, 8]
                - min(1.0, 4.0 * com_error) - min(1.3, 3.0 * slide)
                - min(0.7, 1.4 * abs(height - 0.79))
            )
        placement = d.geom_xpos[self.tip_ids, :2] - self.origin
        placed = placement[1, 0] >= 0.10 if self.scenario == "step" else np.max(
            np.linalg.norm(placement, axis=1),
        ) <= 0.06
        ready = not fell and final_mounted >= 0.25 and placed
        return {
            "score": round(float(score), 5),
            "fell": fell,
            "ready": bool(ready),
            "time_s": round(float(d.time), 3),
            "mounted_s": round(mounted, 3),
            "final_mounted_s": round(final_mounted, 3),
            "minimum_pelvis_m": round(hip_minimum, 4),
            "right_tip_forward_m": round(float(placement[1, 0]), 4),
            "left_tip_drift_m": round(float(np.linalg.norm(placement[0])), 4),
        }


def init_worker(scenario, takeover):
    global ENGINE
    ENGINE = Recovery(scenario, takeover)


def fitness(job):
    weights, starts, seconds = job
    scores = np.array([ENGINE.rollout(weights, case, seconds)["score"] for case in starts])
    return float(0.75 * scores.mean() + 0.25 * scores.min())


def scenarios(seed, n, strength):
    rng = np.random.default_rng(seed)
    return (Start("nominal"),) + tuple(
        Start(f"variation {i + 1}", *(rng.uniform(-strength, strength, size=2)),
              float(rng.choice([-0.04, 0.0, 0.04])), float(rng.uniform(0.88, 1.0)))
        for i in range(n)
    )


def write_checkpoint(path, payload):
    candidate = path.with_suffix(".tmp")
    candidate.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    candidate.replace(path)


def train(args):
    rng = np.random.default_rng(args.seed)
    width = SHARED_WEIGHTS + (STEP_WEIGHTS if args.independent_swing else 0)
    mean = np.zeros(width)
    if args.initial:
        initial = load(args.initial)[1]
        if len(initial) > width:
            raise ValueError("The initial checkpoint requires --independent-swing")
        mean[:len(initial)] = initial
    spread = np.full(width, args.spread)
    champion = mean.copy()
    validation = scenarios(args.seed + 41_729, args.validation_variations, args.strength * (0.07 / 0.065))
    engine = Recovery(args.scenario, args.takeover)
    path = args.checkpoint
    best = -np.inf
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(args.scenario, args.takeover)) as workers:
        for generation in range(args.generations):
            training = scenarios(args.seed + generation * 203, args.variations, args.strength)
            candidates = [champion, mean, *np.clip(
                rng.normal(mean, spread, (args.population - 2, width)), -5, 5,
            )]
            jobs = ((weights, training, args.seconds) for weights in candidates)
            scores = np.array(list(workers.map(fitness, jobs)))
            ranking = np.argsort(scores)[::-1]
            elite = np.asarray([candidates[i] for i in ranking[:max(4, args.population // 6)]])
            mean = 0.25 * mean + 0.75 * elite.mean(axis=0)
            spread = np.maximum(0.09, 0.75 * spread + 0.25 * elite.std(axis=0))
            for weights in (candidates[ranking[0]], mean):
                cases = [engine.rollout(weights, case, args.seconds) for case in validation]
                values = np.array([case["score"] for case in cases])
                rank = 0.75 * values.mean() + 0.25 * values.min()
                if rank <= best:
                    continue
                champion = weights.copy()
                best = rank
                write_checkpoint(path, {
                    "version": CHECKPOINT_VERSION,
                    "method": "cross-entropy method",
                    "scenario": args.scenario,
                    "takeover_s": engine.takeover_seconds,
                    "seed": args.seed,
                    "generation": generation + 1,
                    "training_horizon_s": args.seconds,
                    "training_velocity_range_m_s": args.strength,
                    "validation_score": round(float(best), 5),
                    "validation_ready": sum(case["ready"] for case in cases),
                    "validation_cases": len(validation),
                    "weights": champion.tolist(),
                })
            if generation == 0 or (generation + 1) % 3 == 0 or generation + 1 == args.generations:
                print(f"Generation {generation + 1}/{args.generations} | "
                      f"validation {best:.3f} | {time.perf_counter() - start:.1f} s", flush=True)


def load(path):
    checkpoint = json.loads(path.read_text(encoding="utf-8"))
    weights = np.asarray(checkpoint["weights"], dtype=np.float64)
    valid_shapes = ((SHARED_WEIGHTS,), (SHARED_WEIGHTS + STEP_WEIGHTS,))
    if checkpoint["version"] not in (1, CHECKPOINT_VERSION) or weights.shape not in valid_shapes or not np.isfinite(weights).all():
        raise ValueError("Invalid recovery checkpoint")
    return checkpoint, weights


def evaluate(args):
    checkpoint, weights = load(args.checkpoint)
    scenario = checkpoint.get("scenario", "step")
    engine = Recovery(scenario, checkpoint.get("takeover_s"))
    starts = scenarios(args.test_seed, 15, 0.085)
    report = []
    for case in starts:
        report.append({
            "start": case.__dict__,
            "scripted": engine.rollout(None, case, args.seconds),
            "learned": engine.rollout(weights, case, args.seconds),
        })
    print(json.dumps({
        "checkpoint_generation": checkpoint["generation"],
        "scenario": scenario,
        "held_out_seed": args.test_seed,
        "horizon_s": args.seconds,
        "scripted_ready": sum(row["scripted"]["ready"] for row in report),
        "learned_ready": sum(row["learned"]["ready"] for row in report),
        "cases": report,
    }, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--scenario", choices=("stance", "step"), default="step")
    parser.add_argument("--initial", type=Path, help="initialize CEM from an earlier checkpoint")
    parser.add_argument("--takeover", type=float, help="simulation time when learned corrections begin")
    parser.add_argument("--independent-swing", action="store_true",
                        help="allow separate corrections at the right hip, knee, shoulder, and elbow")
    parser.add_argument("--spread", type=float, default=0.70)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--generations", type=int, default=24)
    parser.add_argument("--population", type=int, default=32)
    parser.add_argument("--variations", type=int, default=2)
    parser.add_argument("--validation-variations", type=int, default=4)
    parser.add_argument("--strength", type=float, default=0.065, help="initial velocity variation in m/s")
    parser.add_argument("--test-seed", type=int, default=923_671)
    parser.add_argument("--seconds", type=float, default=5.0)
    args = parser.parse_args()
    if args.checkpoint is None:
        name = "recovery-experiment.json" if args.mode == "train" else "stance-policy.json"
        args.checkpoint = Path(__file__).with_name(name)
    if not np.isfinite(args.seconds) or args.seconds < 2.0:
        parser.error("--seconds must be finite and at least 2")
    if (
        min(args.workers, args.generations) < 1 or args.population < 6
        or min(args.variations, args.validation_variations) < 0
    ):
        parser.error("use positive workers and generations, a population of at least six, and nonnegative variations")
    if not np.isfinite(args.spread) or args.spread <= 0:
        parser.error("--spread must be finite and positive")
    if not np.isfinite(args.strength) or args.strength < 0:
        parser.error("--strength must be finite and nonnegative")
    if args.takeover is not None and (
        not np.isfinite(args.takeover) or not 0.05 <= args.takeover < args.seconds - 0.1
    ):
        parser.error("--takeover must leave room for timing variations and recovery")
    if args.independent_swing and args.scenario != "step":
        parser.error("--independent-swing requires --scenario step")
    if args.mode == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
