"""Probe whether a mirrored second swing can launch from the first landing."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from balance_lab import Trial, action_for, starts
from benchmark_balance import get_policy
from landing_search import LandingEpisode, prefix_command
from mirror_check import Reflection
from probe import smoothstep
from recovery import Start


TUNER = None
START_TIMES = (2.72, 2.80, 2.90, 3.00, 3.10, 3.20, 3.30, 3.50, 3.70)
CENTER = np.array([2.90, .90, 1.30, 1.25, 0, 0, 0, 0])
SPAN = np.array([.50, .36, .55, .65, .21, .20, .38, .35])


class Continuation:
    def __init__(self, baseline, controller, trial=None):
        policy, gain, profile = controller
        self.env = LandingEpisode(baseline, 8.0, 1.5, gain)
        self.env.configure(profile)
        self.policy = policy
        self.profile = profile
        self.trial = trial or Trial(Start("nominal"))
        self.robot = self.env.robot
        self.model, self.data = self.robot.model, self.robot.data
        self.dt = self.model.opt.timestep
        self.reflection = Reflection(self.model, True)
        self.roll_channels = np.array(
            [self.model.actuator(i).name.endswith("_roll") for i in range(self.model.nu)],
        )
        self.scratch = mujoco.MjData(self.model)
        self.probe = SimpleNamespace(data=self.scratch, rider=self.robot.rider)
        self.states = {}
        self.mode = mujoco.mjtState.mjSTATE_INTEGRATION

    def record_first(self, start_times):
        env = self.env
        observation = env.reset(self.trial)
        for requested in sorted(start_times):
            while env.elapsed < requested - self.robot.dt / 2:
                action = action_for(self.policy, observation, env.elapsed)
                observation, _, terminal, _ = env.step(action)
                if terminal:
                    return
            if not env.loaded or env.delta[1, 0] < .10 or env.support_drift > .02:
                continue
            state = np.empty(mujoco.mj_stateSize(self.model, self.mode))
            mujoco.mj_getState(self.model, self.data, state, self.mode)
            self.states[requested] = state

    def controls(self, base, phase, roll_gain, swing_gain, settle):
        # Express the mirrored script as a displacement about the existing
        # target posture. The physical state stays continuous across the step.
        scratch = self.scratch
        frame = self.data.xmat[self.robot.rider]
        scratch.xmat[self.robot.rider] = frame
        scratch.xmat[self.robot.rider, [1, 3, 5, 7]] *= -1
        scratch.time = 0.0
        scratch.ctrl[:] = 0
        prefix_command(self.probe, self.profile, self.robot.ids, (self.robot.low, self.robot.high))
        reference = scratch.ctrl.copy()
        scratch.time = phase
        prefix_command(self.probe, self.profile, self.robot.ids, (self.robot.low, self.robot.high))
        scratch.ctrl[:] -= reference
        correction = self.reflection.motor_targets(scratch)
        correction[self.roll_channels] *= roll_gain
        correction[~self.roll_channels] *= swing_gain
        forward, lean, knee, elbow = settle * smoothstep((phase - 1.28) / .35)
        ids = self.robot.ids
        correction[ids["hip_pitch"]] += forward
        correction[ids["ankle_pitch"]] -= forward
        correction[ids["hip_roll"]] += lean
        correction[ids["ankle_roll"]] -= lean
        correction[ids["knee"][0]] += knee
        correction[ids["ankle_pitch"][0]] -= knee
        correction[ids["elbow"][0]] += elbow
        correction[ids["shoulder_pitch"][0]] -= .5 * elbow
        correction[ids["wrist_pitch"][0]] -= .5 * elbow
        self.data.ctrl[:] = np.clip(base + correction, self.robot.low, self.robot.high)

    def try_step(self, start, tempo, roll_gain, swing_gain, fore=0., lean=0., knee=0., elbow=0.):
        mujoco.mj_setState(self.model, self.data, self.states[start], self.mode)
        mujoco.mj_forward(self.model, self.data)
        return self.continue_step(tempo, roll_gain, swing_gain, fore, lean, knee, elbow)

    def continue_step(self, tempo, roll_gain, swing_gain, fore, lean, knee, elbow, observer=None):
        time = float(self.data.time)
        base = self.data.ctrl.copy()
        swing, support = self.robot.tip_ids
        initial_swing = self.data.geom_xpos[swing].copy()
        initial_support = self.data.geom_xpos[support, :2].copy()
        lift = drift = longest = single = mounted = 0.0
        fell = False
        settle = np.array([fore, lean, knee, elbow])
        for tick in range(round(2.25 / self.dt)):
            self.controls(base, (self.data.time - time) * tempo, roll_gain, swing_gain, settle)
            mujoco.mj_step(self.model, self.data)
            if observer:
                observer(self, "left")
            lift = max(lift, float(self.data.geom_xpos[swing, 2] - initial_swing[2]))
            drift = max(drift, float(np.linalg.norm(self.data.geom_xpos[support, :2] - initial_support)))
            if (tick + 1) % 5:
                continue
            tips, pegs, grounded = self.robot.probe.contacts()
            fell = bool(grounded or self.data.xpos[self.robot.rider, 2] < .50
                        or self.data.xmat[self.robot.rider, 8] < .65)
            if fell:
                break
            if tips["right"] > 30 and pegs["right"] > 10 and tips["left"] < 1:
                single += 5 * self.dt
                longest = max(longest, single)
            else:
                single = 0.0
            loaded = all(tips[side] > 10 and pegs[side] > 10 for side in ("left", "right"))
            mounted = mounted + 5 * self.dt if loaded else 0.0
        duration = float(self.data.time) - time
        advance = float(self.data.geom_xpos[swing, 0] - initial_swing[0])
        passed = not fell and lift >= .015 and longest >= .10 and advance >= .10 and drift <= .02 and mounted >= .25
        score = (
            3 * duration + 2 * min(.3, longest) + 4 * min(.18, max(0, advance))
            + 4 * min(.45, mounted) - 10 * drift + 3 * passed
        )
        return {
            "start_s": round(time, 3), "tempo": tempo, "roll_gain": roll_gain, "swing_gain": swing_gain,
            "settling_offsets_rad": settle.tolist(),
            "fell": fell, "passed": bool(passed), "seconds_after_launch": round(duration, 3),
            "second_tip_advance_m": round(advance, 4), "second_tip_lift_m": round(lift, 4),
            "support_drift_m": round(drift, 4), "right_only_support_s": round(longest, 3),
            "final_mounted_s": round(mounted, 3), "score": round(score, 5),
        }

    def candidate(self, parameters):
        values = (CENTER + SPAN * np.tanh(parameters)).tolist()
        values[0] = min(self.states, key=lambda stamp: abs(stamp - values[0]))
        return self.try_step(*values)

    def verify(self, result, observer=None):
        """Run both motions on one live state with no reset at the second step."""
        env, robot, data = self.env, self.robot, self.data
        profile = self.profile
        env.reset(self.trial)
        handoff = env.start_time
        robot.reset()
        env.configure(profile)
        self.model.geom_friction[env.floor] = env.floor_friction
        self.model.geom_friction[env.tip_ids] = env.original_tip_friction
        if observer:
            observer(self, "right")
        for _ in range(round(handoff / self.dt)):
            env.raw_step()
            if observer:
                observer(self, "right")
        data.qvel[0] += self.trial.case.velocity_x
        data.qvel[1] += self.trial.case.velocity_y
        self.model.actuator_forcerange[:] = robot.force_range * self.trial.case.motor_scale
        self.model.geom_friction[env.floor, 0] *= self.trial.friction_scale
        self.model.geom_friction[env.tip_ids, 0] *= self.trial.friction_scale
        mujoco.mj_forward(self.model, data)
        env._sense()
        observation = env.observe()
        while env.elapsed < result["start_s"] - robot.dt / 2 and not env.fell:
            action = action_for(self.policy, observation, env.elapsed)
            observation, _, _, _ = env.step(action)
            if observer:
                observer(self, "right")
        first = env.metrics()
        first_valid = bool(not env.fell and env.loaded and env.final_loaded >= .25
                           and env.delta[1, 0] >= .10 and env.support_drift <= .02
                           and first["valid_prefix"])
        first["at_second_launch"] = first_valid
        if not first_valid:
            return {"first_step": first, "second_step": None, "passed": False}
        mujoco.mj_forward(self.model, data)
        if observer:
            observer(self, "left")
        second = self.continue_step(
            result["tempo"], result["roll_gain"], result["swing_gain"],
            *result["settling_offsets_rad"], observer=observer,
        )
        return {"first_step": first, "second_step": second, "passed": second["passed"]}


def init_tuner(baseline, candidate, seed, variations):
    global TUNER
    controller = get_policy(candidate)
    TUNER = tuple(Continuation(baseline, controller, trial) for trial in starts(seed, variations, .013))
    for probe in TUNER:
        probe.record_first(START_TIMES)
    shared = set.intersection(*(set(probe.states) for probe in TUNER))
    if not shared:
        raise ValueError("No common second-step launch time has a valid first landing")
    for probe in TUNER:
        probe.states = {time: state for time, state in probe.states.items() if time in shared}


def evaluate_candidate(parameters):
    rows = [probe.candidate(parameters) for probe in TUNER]
    values = [row["score"] for row in rows]
    return {
        **rows[0],
        "training_passes": sum(row["passed"] for row in rows),
        "training_cases": len(rows),
        "training_score": round(.65 * float(np.mean(values)) + .35 * min(values), 5),
    }


def rank(row):
    return row["training_passes"], row["passed"], row["training_score"]


def tune(args):
    if args.initial_tuning:
        initial = json.loads(args.initial_tuning.read_text(encoding="utf-8-sig"))
        center = np.array(initial["parameters"])
    else:
        center = np.zeros(len(CENTER))
    spread = np.full(len(CENTER), .20 if args.initial_tuning else .55)
    best = center.copy()
    result = None
    rng = np.random.default_rng(args.seed)
    trace = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_tuner,
                             initargs=(args.baseline, args.candidate, args.seed + 51_997,
                                       args.training_variations)) as workers:
        for epoch in range(1, args.fit_generations + 1):
            population = np.vstack([best, center, np.clip(
                rng.normal(center, spread, (args.population - 2, len(CENTER))), -3, 3,
            )])
            rows = list(workers.map(evaluate_candidate, population))
            ranking = sorted(range(len(rows)), key=lambda i: rank(rows[i]), reverse=True)
            winner = rows[ranking[0]]
            if result is None or rank(winner) > rank(result):
                best = population[ranking[0]].copy()
                result = winner
                trace.append({"generation": epoch, **winner})
            elite = population[ranking[:max(4, args.population // 6)]]
            center = .24 * center + .76 * elite.mean(axis=0)
            spread = np.maximum(.04, .74 * spread + .26 * elite.std(axis=0))
    return {"fit_generations": args.fit_generations, "population": args.population,
            "seed": args.seed, "best": result, "parameters": best.tolist(), "improvements": trace}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path(__file__).with_name("step-policy.json"))
    parser.add_argument("--fit-generations", type=int, default=0)
    parser.add_argument("--population", type=int, default=26)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--seed", type=int, default=607_193)
    parser.add_argument("--verify", type=Path, help="replay a tuned chain from the initial mounted pose")
    parser.add_argument("--variations", type=int, default=5)
    parser.add_argument("--training-variations", type=int, default=0)
    parser.add_argument("--initial-tuning", type=Path)
    args = parser.parse_args()
    if min(args.fit_generations, args.variations, args.training_variations) < 0 or args.population < 6 or args.workers < 1:
        parser.error("invalid search population or worker count")
    if args.verify:
        result = json.loads(args.verify.read_text(encoding="utf-8-sig"))["best"]
        controller = get_policy(args.candidate)
        rows = [
            {"case": trial.case.__dict__,
             **Continuation(args.baseline, controller, trial).verify(result)}
            for trial in starts(args.seed + 1939, args.variations, .012)
        ]
        print(json.dumps({
            "seed": args.seed + 1939, "velocity_range_m_s": .012,
            "first_checkpoint": args.candidate.name, "tuning_checkpoint": args.verify.name,
            "cases": rows, "passed": sum(row["passed"] for row in rows), "trials": len(rows),
        }, indent=2, allow_nan=False))
        return
    if args.fit_generations:
        print(json.dumps(tune(args), indent=2, allow_nan=False))
        return
    probe = Continuation(args.baseline, get_policy(args.candidate))
    probe.record_first((2.9, 3.3, 3.7))
    trials = [probe.try_step(*choice) for choice in itertools.product(
        sorted(probe.states), (.9, 1.08, 1.23), (.65, 1.0, 1.30), (.75, 1.0, 1.25),
    )]
    ranked = sorted(trials, key=lambda row: (row["passed"], row["score"]), reverse=True)
    print(json.dumps({"valid_first_landings": len(probe.states), "trials": len(trials),
                      "passed": sum(row["passed"] for row in trials), "ranked": ranked},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
