"""Train and measure post-step balance without moving the planted stilt."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time

import mujoco
import numpy as np

from probe import SIDES
from recovery import CONTROL_STEPS, Recovery, Start, load, write_checkpoint


FORMAT = "takeuma-residual-v1"
FEATURES = 7
SAGITTAL = 6
LATERAL = 4
ACTION_SIZE = SAGITTAL + LATERAL
LINEAR_SIZE = ACTION_SIZE * FEATURES
END_SECONDS = 5.0
HOLDOUT_SEED = 941_207
ENV = None


@dataclass(frozen=True)
class Trial:
    case: Start
    friction_scale: float = 1.0
    shove: tuple[float, int, float] | None = None


def starts(seed, count, strength, friction=0.0, shove=0.0):
    rng = np.random.default_rng(seed)
    yield Trial(Start("nominal"))
    for number in range(1, count + 1):
        vx, vy = rng.uniform(-strength, strength, size=2)
        offset = float(rng.choice([-0.02, 0.0, 0.02]))
        strength_scale = float(rng.uniform(0.94, 1.0))
        grip = float(rng.uniform(1 - friction, 1 + friction))
        disturbance = None
        if shove > 0 and rng.random() < .45:
            moment = float(rng.choice([2.12, 2.40, 2.66, 3.12]))
            force = float(rng.uniform(.5 * shove, shove) * rng.choice([-1, 1]))
            disturbance = (moment, int(rng.integers(2)), force)
        yield Trial(Start(f"variation {number}", float(vx), float(vy), offset, strength_scale),
                    grip, disturbance)


class Episode:
    """Apply an optional learned residual over the existing motor controller."""

    def __init__(self, baseline, seconds, drift_cost, base_gain=1.0):
        self.checkpoint, self.base_weights = load(Path(baseline))
        self.robot = Recovery("step", self.checkpoint.get("takeover_s"))
        self.seconds = seconds
        self.drift_cost = drift_cost
        self.base_gain = base_gain
        self.floor = self.robot.probe.floor
        self.control_steps = CONTROL_STEPS
        self.sample_support_each_substep = False
        self.rider = self.robot.rider
        self.ids = self.robot.ids
        self.tip_ids = self.robot.tip_ids
        self.floor_friction = self.robot.model.geom_friction[self.floor].copy()
        self.original_tip_friction = self.robot.model.geom_friction[self.tip_ids].copy()

    @property
    def elapsed(self):
        return self.robot.data.time

    def reset(self, trial):
        self.robot.model.geom_friction[self.floor] = self.floor_friction
        self.robot.model.geom_friction[self.tip_ids] = self.original_tip_friction
        self.robot.data.warning.number[:] = 0
        self.robot.restore_start(trial.case)
        self.robot.model.geom_friction[self.floor, 0] *= trial.friction_scale
        self.robot.model.geom_friction[self.tip_ids, 0] *= trial.friction_scale
        self.start_time = self.elapsed
        self.shove = trial.shove
        self.ticks_left = round((self.seconds - self.start_time) / self.robot.dt)
        self.fell = False
        self.support_drift = 0.0
        self.final_loaded = 0.0
        self.loaded_time = 0.0
        self.score = 0.0
        self.action = np.zeros(ACTION_SIZE)
        self._sense()
        return self.observe()

    def _sense(self):
        robot, data = self.robot, self.robot.data
        self.tip_xy = data.geom_xpos[self.tip_ids, :2].copy()
        self.com = data.subtree_com[self.rider].copy()
        self.error = self.com[:2] - self.tip_xy.mean(axis=0)
        self.delta = self.tip_xy - robot.origin
        self.height = float(data.xpos[self.rider, 2])
        self.support_drift = max(self.support_drift, float(np.linalg.norm(self.delta[0])))
        self.tip_loads, self.peg_loads, grounded = robot.probe.contacts()
        self.upright = float(data.xmat[self.rider, 8])
        self.fell |= bool(grounded or self.height < 0.50 or self.upright < 0.65)
        self.loaded = all(self.tip_loads[side] > 10 and self.peg_loads[side] > 10 for side in SIDES)

    def observe(self):
        robot, data = self.robot, self.robot.data
        mujoco.mj_subtreeVel(robot.model, data)
        vx, vy = data.subtree_linvel[self.rider, :2]
        frame = data.xmat[self.rider]
        pitch = np.arctan2(frame[2], frame[8])
        roll = np.arctan2(-frame[5], frame[8])
        wx, wy, wz = data.qvel[3:6]
        phase = min(1.0, (self.elapsed - self.start_time) / 0.65)
        obs = np.array([
            1, self.error[0] / .10, vx / .50, pitch / .20, wy / 1.5, self.delta[0, 0] / .06, phase,
            1, self.error[1] / .15, vy / .50, roll / .20, wx / 1.5, self.delta[0, 1] / .06, phase,
            (self.height - .79) / .15, wz / 1.5, self.delta[1, 0] / .15, self.delta[1, 1] / .15,
            *(self.tip_loads[side] / 370 for side in SIDES),
            *(self.peg_loads[side] / 250 for side in SIDES),
            *self.action,
        ], dtype=np.float32)
        return np.clip(obs, -4, 4)

    def targets(self, action):
        robot, data = self.robot, self.robot.data
        robot.apply(self.base_weights)
        fore, reach, pole, ankle, right_knee, right_arm, hip, shoulder, lateral_tip, lateral_ankle = action
        ctrl = data.ctrl
        if self.base_gain != 1.0:
            ctrl[:] = robot.base_targets + self.base_gain * (ctrl - robot.base_targets)
        ctrl[self.ids["hip_pitch"]] += .22 * fore
        ctrl[self.ids["ankle_pitch"]] += .23 * ankle - .22 * fore
        ctrl[self.ids["shoulder_pitch"]] += .22 * reach
        ctrl[self.ids["wrist_pitch"]] += .32 * pole - .22 * reach
        ctrl[self.ids["knee"][1]] += .35 * right_knee
        ctrl[self.ids["ankle_pitch"][1]] -= .35 * right_knee
        ctrl[self.ids["elbow"][1]] += .28 * right_arm
        ctrl[self.ids["shoulder_pitch"][1]] -= .14 * right_arm
        ctrl[self.ids["wrist_pitch"][1]] -= .14 * right_arm
        ctrl[self.ids["hip_roll"]] += .19 * hip
        ctrl[self.ids["ankle_roll"]] += .22 * lateral_ankle - .19 * hip
        ctrl[self.ids["shoulder_roll"]] += .21 * shoulder
        ctrl[self.ids["wrist_roll"]] += .26 * lateral_tip - .21 * shoulder
        np.clip(ctrl, robot.low, robot.high, out=ctrl)

    def step(self, action):
        robot, data = self.robot, self.robot.data
        if self.shove:
            at, axis, force = self.shove
            current = round(self.elapsed / robot.dt)
            start = round(at / robot.dt)
            active = start <= current < start + round(.10 / robot.dt)
            data.xfrc_applied[self.rider, axis] = force if active else 0.0
        self.targets(action)
        if self.sample_support_each_substep:
            support = self.tip_ids[0]
            origin = robot.origin[0]
            for _ in range(self.control_steps):
                mujoco.mj_step(robot.model, data)
                drift = np.linalg.norm(data.geom_xpos[support, :2] - origin)
                self.support_drift = max(self.support_drift, float(drift))
        else:
            mujoco.mj_step(robot.model, data, nstep=self.control_steps)
        self.ticks_left -= 1
        self._sense()
        dt = robot.dt
        self.final_loaded = self.final_loaded + dt if self.loaded else 0.0
        self.loaded_time += dt if self.loaded else 0.0
        current_drift = float(np.linalg.norm(self.delta[0]))
        short = max(0.0, .10 - self.delta[1, 0])
        action_change = float(np.mean(np.square(action - self.action)))
        self.action = np.asarray(action).copy()
        reward = dt * (
            2.0 + .85 * self.loaded + .45 * self.upright
            - min(.7, 3.0 * np.linalg.norm(self.error))
            - self.drift_cost * min(1.3, current_drift / .08)
            - min(.6, 7.0 * short) - .18 * action_change
        )
        if self.fell:
            reward -= .5
        self.score += float(reward)
        return self.observe(), float(reward), self.fell, self.ticks_left <= 0

    def metrics(self):
        data = self.robot.data
        return {
            "score": round(self.score, 5),
            "fell": self.fell,
            "finite": bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()),
            "time_s": round(float(self.elapsed), 3),
            "loaded_after_takeover_s": round(self.loaded_time, 3),
            "last_mounted_s": round(self.final_loaded, 3),
            "right_tip_advance_m": round(float(self.delta[1, 0]), 4),
            "max_left_tip_drift_m": round(self.support_drift, 4),
            "passed_relaxed": self.passed(.12),
            "passed_strict": self.passed(.020),
        }

    def passed(self, drift_limit):
        return bool(not self.fell and self.ticks_left <= 0 and self.final_loaded >= .25
                    and self.delta[1, 0] >= .10 and self.support_drift <= drift_limit)


def linear_action(weights, feature):
    matrices = weights.reshape(ACTION_SIZE, FEATURES)
    sagittal = matrices[:SAGITTAL] @ feature[:FEATURES]
    lateral = matrices[SAGITTAL:] @ feature[FEATURES:2 * FEATURES]
    return np.tanh(np.concatenate([sagittal, lateral]))


@dataclass(frozen=True)
class TimedResidual:
    early: np.ndarray
    correction: np.ndarray
    after: float

    def at_time(self, observation, seconds):
        nominal = linear_action(self.early, observation)
        if seconds <= self.after:
            return nominal
        blend = min(1.0, (seconds - self.after) / .25)
        return np.clip(nominal + .75 * blend * linear_action(self.correction, observation), -1, 1)


def action_for(policy, observation, seconds):
    if isinstance(policy, TimedResidual):
        return policy.at_time(observation, seconds)
    return policy(observation)


def play(env, policy, trial):
    observation = env.reset(trial)
    while True:
        observation, _, terminal, truncated = env.step(action_for(policy, observation, env.elapsed))
        if terminal or truncated:
            return env.metrics()


def init_worker(baseline, seconds, drift_cost, base_gain):
    global ENV
    ENV = Episode(baseline, seconds, drift_cost, base_gain)


def rate(weights, env, trials):
    values = np.array([play(env, lambda obs: linear_action(weights, obs), case)["score"] for case in trials])
    return float(.7 * values.mean() + .3 * values.min())


def rate_worker(job):
    return rate(job[0], ENV, job[1])


def read_linear(path):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    values = np.array(record["weights"], dtype=np.float64)
    if record["format"] != FORMAT or record["method"] != "CEM" or values.shape != (LINEAR_SIZE,):
        raise ValueError("Incorrect CEM checkpoint format")
    return values


def train_cem(args):
    mean = read_linear(args.initial) if args.initial else np.zeros(LINEAR_SIZE)
    spread = np.full(LINEAR_SIZE, args.spread)
    incumbent = mean.copy()
    env = Episode(args.baseline, args.seconds, args.drift_cost, args.base_gain)
    held = tuple(starts(args.seed + 31_407, 6, args.strength * 1.1))
    best = rate(incumbent, env, held)
    print(f"Initial validation {best:.3f}", flush=True)
    rng = np.random.default_rng(args.seed)
    timer = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(args.baseline, args.seconds, args.drift_cost, args.base_gain)) as pool:
        for generation in range(1, args.generations + 1):
            samples = np.clip(rng.normal(mean, spread, (args.population - 2, LINEAR_SIZE)), -4, 4)
            candidates = np.vstack([mean, incumbent, samples])
            trials = tuple(starts(args.seed + 1597 * generation, args.variations, args.strength))
            scores = np.array(list(pool.map(rate_worker, ((w, trials) for w in candidates))))
            ranks = np.argsort(scores)[::-1]
            elite = candidates[ranks[:max(4, args.population // 6)]]
            mean = .20 * mean + .80 * elite.mean(axis=0)
            spread = np.maximum(.035, .74 * spread + .26 * elite.std(axis=0))
            for candidate in (candidates[ranks[0]], mean):
                score = rate(candidate, env, held)
                if score <= best:
                    continue
                incumbent = candidate.copy()
                best = score
                write_checkpoint(args.output, {
                    "format": FORMAT,
                    "method": "CEM",
                    "baseline": args.baseline.name,
                    "generation": generation,
                    "seed": args.seed,
                    "seconds": args.seconds,
                    "strength": args.strength,
                    "drift_cost": args.drift_cost,
                    "base_gain": args.base_gain,
                    "validation_score": round(best, 6),
                    "weights": incumbent.tolist(),
                })
            if generation == 1 or generation % 5 == 0 or generation == args.generations:
                print(f"CEM {generation}/{args.generations} | validation {best:.3f} | "
                      f"{time.perf_counter() - timer:.1f} s", flush=True)


def compare(env, policy, seed, count, strength, friction):
    cases = []
    gain = env.base_gain
    for trial in starts(seed, count, strength, friction):
        env.base_gain = 1.0
        before = play(env, lambda _: np.zeros(ACTION_SIZE), trial)
        env.base_gain = gain
        after = play(env, policy, trial)
        cases.append({"case": trial.case.__dict__, "friction_scale": trial.friction_scale,
                      "previous": before, "candidate": after})
    return {
        "seed": seed, "seconds": env.seconds, "strength": strength, "friction_fraction": friction,
        "trials": len(cases),
        "summary": {
            side: {
                "strict": sum(c[side]["passed_strict"] for c in cases),
                "relaxed": sum(c[side]["passed_relaxed"] for c in cases),
                "falls": sum(c[side]["fell"] for c in cases),
                "median_time_s": float(np.median([c[side]["time_s"] for c in cases])),
                "median_left_drift_m": float(np.median([c[side]["max_left_tip_drift_m"] for c in cases])),
            }
            for side in ("previous", "candidate")
        },
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--baseline", type=Path, default=Path(__file__).with_name("step-policy.json"))
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("balance-cem.json"))
    parser.add_argument("--seed", type=int, default=339_481)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--generations", type=int, default=80)
    parser.add_argument("--population", type=int, default=36)
    parser.add_argument("--variations", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=END_SECONDS)
    parser.add_argument("--spread", type=float, default=.16)
    parser.add_argument("--drift-cost", type=float, default=1.1)
    parser.add_argument("--base-gain", type=float, default=1.0, help="scale of the inherited motor corrections")
    parser.add_argument("--strength", type=float, default=.05)
    parser.add_argument("--friction", type=float, default=0)
    args = parser.parse_args()
    if not all(np.isfinite(v) for v in (args.seconds, args.spread, args.drift_cost, args.strength,
                                       args.friction, args.base_gain)):
        parser.error("settings must be finite")
    if (args.seconds < 2 or args.spread <= 0 or args.drift_cost < 0 or args.strength < 0 or args.base_gain < 0
            or not 0 <= args.friction < 1 or args.workers < 1 or args.generations < 1
            or args.population < 6 or args.variations < 0):
        parser.error("invalid horizon, scale, or sample count")
    if args.mode == "train":
        train_cem(args)
    else:
        weights = read_linear(args.output)
        record = json.loads(args.output.read_text(encoding="utf-8"))
        result = compare(Episode(args.baseline, args.seconds, args.drift_cost, record.get("base_gain", 1.0)),
                         lambda obs: linear_action(weights, obs), args.seed,
                         args.variations, args.strength, args.friction)
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
