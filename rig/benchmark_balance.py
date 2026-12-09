"""Compare learned step controllers on the same physically perturbed starts."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path

import mujoco
import numpy as np

from balance_lab import ACTION_SIZE, TimedResidual, Trial, linear_action, play, read_linear, starts
from landing_search import DEFAULT, NAMES, LandingEpisode, get_profile
from ppo_balance import mean_action, read_policy
from recovery import Start


SEEDS = {"selection": 419_381, "holdout": 79_352_681, "surface": 206_173, "stress": 61_754_997}


@dataclass(frozen=True)
class Check:
    label: str
    group: str
    trial: Trial
    timestep: float = .002
    shove: tuple[float, int, float] | None = None
    slip: tuple[float, float, float] | None = None


def cases(seed, nearby_only=False):
    yield from (
        Check(trial.case.label, "small start changes", trial)
        for trial in starts(seed, 15, .035)
    )
    if nearby_only:
        return
    yield from (
        Check(trial.case.label, "larger start changes and grip variation", trial)
        for trial in starts(seed + 193_387, 15, .075, .12)
    )
    nominal = Trial(Start("nominal"))
    for moment in (2.2, 2.8):
        for axis, name in enumerate(("x", "y")):
            for force in (-8.0, 8.0):
                yield Check(f"{moment:g} s, {name}, {force:+g} N", "brief shoves", nominal,
                            shove=(moment, axis, force))
    for dt in (.001, .004):
        yield Check(f"{dt * 1000:g} ms", "alternate physics timestep", nominal, timestep=dt)


def surface_cases(seed):
    nearby = tuple(starts(seed, 7, .018))
    for index, trial in enumerate(nearby):
        axis = (index // 2) % 2
        force = -10.0 if index % 2 else 10.0
        shove = (2.62, axis, force)
        label = f"{trial.case.label}, {'xy'[axis]}, {force:+g} N"
        yield Check(label, "dry floor", trial, shove=shove)
        for grip in (.65, .40):
            yield Check(label, f"grip reduced to {grip:.0%}", trial,
                        shove=shove, slip=(2.50, .60, grip))


def stress_cases(seed):
    rng = np.random.default_rng(seed + 9721)
    for index, trial in enumerate(starts(seed, 63, .095, .18)):
        push = None
        if index % 3 == 2:
            push = (float(rng.uniform(2.2, 4.0)), int(rng.integers(2)),
                    float(rng.uniform(5, 11) * rng.choice([-1, 1])))
        yield Check(trial.case.label, "wide disturbances", trial, shove=push)


class MeasuredEpisode(LandingEpisode):
    def __init__(self, baseline, seconds, drift_cost, timestep):
        super().__init__(baseline, seconds, drift_cost)
        self.robot.model.opt.timestep = timestep
        self.control_steps = round(self.robot.dt / timestep)
        self.sample_support_each_substep = True
        self.check = None

    def reset(self, trial):
        self.peak_peg_load = 0.0
        self.peak_tip_load = 0.0
        self.motor_work = 0.0
        self.impulse = 0.0
        self.slip_active = False
        self.slip_seconds = 0.0
        return super().reset(trial)

    def step(self, action):
        if self.check.slip:
            time, duration, grip = self.check.slip
            now = round(self.elapsed / self.robot.dt)
            start = round(time / self.robot.dt)
            active = start <= now < start + round(duration / self.robot.dt)
            if active:
                self.slip_seconds += self.robot.dt
            if active != self.slip_active:
                scale = self.check.trial.friction_scale * (grip if active else 1.0)
                self.robot.model.geom_friction[self.floor, 0] = self.floor_friction[0] * scale
                self.robot.model.geom_friction[self.tip_ids, 0] = self.original_tip_friction[:, 0] * scale
                self.slip_active = active
        if self.check.shove:
            time, axis, force = self.check.shove
            current = round(self.elapsed / self.robot.dt)
            start = round(time / self.robot.dt)
            pushing = start <= current < start + round(.10 / self.robot.dt)
            applied = force if pushing else 0.0
            self.robot.data.xfrc_applied[self.rider, axis] = applied
            self.impulse += applied * self.robot.dt
        result = super().step(action)
        data = self.robot.data
        self.peak_peg_load = max(self.peak_peg_load, *self.peg_loads.values())
        self.peak_tip_load = max(self.peak_tip_load, *self.tip_loads.values())
        self.motor_work += np.abs(data.actuator_force * data.actuator_velocity).sum() * self.robot.dt
        return result

    def metrics(self):
        values = super().metrics()
        data = self.robot.data
        warnings = [item.name for item in (
            mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
            mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADCTRL,
        ) if data.warning[item].number]
        values.update({
            "peak_peg_load_n": round(self.peak_peg_load, 1),
            "peak_tip_load_n": round(self.peak_tip_load, 1),
            "approximate_absolute_motor_work_j": round(float(self.motor_work), 2),
            "shove_impulse_n_s": round(self.impulse, 3),
            "reduced_grip_s": round(self.slip_seconds, 3),
            "numerical_warnings": warnings,
        })
        if warnings or not values["finite"]:
            values["passed_strict"] = values["passed_relaxed"] = False
        return values


def get_policy(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    method = record["method"]
    gain = record.get("base_gain", 1.0)
    if method == "CEM":
        return partial(linear_action, read_linear(path)), gain, DEFAULT
    if method == "PPO":
        _, actor, teacher = read_policy(path)
        profile = np.array([record["profile"][name] for name in NAMES]) if record.get("profile") else DEFAULT
        return (lambda obs: np.tanh(mean_action(actor, teacher, obs))), gain, profile
    if method == "CEM-profile":
        profile, teacher, gain = get_profile(path)
        return partial(linear_action, teacher), gain, profile
    if method == "CEM-tail":
        profile, teacher, gain = get_profile(path)
        tail = TimedResidual(teacher, np.array(record["tail_weights"]), record["tail_after_s"])
        return tail, gain, profile
    raise ValueError(f"Unsupported controller method: {method}")


def summarize(results):
    return {
        "trials": len(results),
        "strict": sum(case["passed_strict"] for case in results),
        "relaxed": sum(case["passed_relaxed"] for case in results),
        "falls": sum(case["fell"] for case in results),
        "median_time_s": round(float(np.median([case["time_s"] for case in results])), 3),
        "median_max_drift_m": round(float(np.median([case["max_left_tip_drift_m"] for case in results])), 4),
        "median_capture_distance_m": round(float(np.median([case["capture_distance_m"] for case in results])), 4),
        "median_peak_peg_load_n": round(float(np.median([case["peak_peg_load_n"] for case in results])), 1),
    }


def benchmark(baseline, controllers, suite, seconds, nearby_only=False):
    if suite == "surface":
        checks = tuple(surface_cases(SEEDS[suite]))
    elif suite == "stress":
        checks = tuple(stress_cases(SEEDS[suite]))
    else:
        checks = tuple(cases(SEEDS[suite], nearby_only))
    envs = {step: MeasuredEpisode(baseline, seconds, 1.5, step) for step in {case.timestep for case in checks}}
    report = {"suite": suite, "seed": SEEDS[suite], "horizon_s": seconds, "trial_count": len(checks),
              "controllers": {}}
    for name, (policy, gain, profile) in controllers.items():
        rows = []
        grouped = defaultdict(list)
        for case in checks:
            env = envs[case.timestep]
            env.check = case
            env.base_gain = gain
            env.configure(profile)
            metrics = play(env, policy, case.trial)
            grouped[case.group].append(metrics)
            rows.append({
                "label": case.label, "group": case.group, "timestep_s": case.timestep,
                "start": case.trial.case.__dict__, "friction_scale": case.trial.friction_scale,
                "timed_grip_change": case.slip,
                **metrics,
            })
        report["controllers"][name] = {
            "overall": summarize(rows),
            "groups": {name: summarize(items) for name, items in grouped.items()},
            "trials": rows,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path, nargs="+")
    parser.add_argument("--baseline", type=Path, default=Path(__file__).with_name("step-policy.json"))
    parser.add_argument("--suite", choices=tuple(SEEDS), default="holdout")
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--nearby-only", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds < 2:
        parser.error("the test horizon must be finite and at least two seconds")
    if len({path.stem for path in args.candidates}) != len(args.candidates) or any(
        path.stem == "previous" for path in args.candidates
    ):
        parser.error("candidate file stems must be unique and distinct from 'previous'")
    controllers = {"previous": (lambda _: np.zeros(ACTION_SIZE), 1.0, DEFAULT)}
    controllers.update({path.stem: get_policy(path) for path in args.candidates})
    result = benchmark(args.baseline, controllers, args.suite, args.seconds, args.nearby_only)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
