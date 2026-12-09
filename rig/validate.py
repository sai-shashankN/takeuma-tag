"""Check the mounted rig and report which cases still need balance control."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
import sys

import mujoco
import numpy as np

from probe import Probe, SIDES, measure


@dataclass(frozen=True)
class Case:
    label: str
    group: str
    scenario: str
    seconds: float
    tilt: tuple[int, float] | None = None
    shove: tuple[int, float] | None = None
    timestep: float | None = None


def cases():
    for scenario in ("stance", "step"):
        yield Case(f"{scenario}, 2 s", "Baseline", scenario, 2)
        duration = 5 if scenario == "stance" else 3
        yield Case(f"{scenario}, {duration} s", "Extended", scenario, duration)
        for milliseconds in (1, 4):
            yield Case(f"{scenario}, {milliseconds} ms timestep", "Timestep", scenario,
                       2, timestep=milliseconds / 1000)
        for axis, name in enumerate(("roll", "pitch")):
            for degrees in (-0.5, 0.5):
                yield Case(
                    f"{scenario}, {name} {degrees:+g} deg", "Starting tilt",
                    scenario, 2, tilt=(axis, degrees),
                )
        for axis, name in enumerate(("forward", "left")):
            for force in (-12.0, 12.0):
                yield Case(
                    f"{scenario}, {name} shove {force:+g} N", "Shove",
                    scenario, 2, shove=(axis, force),
                )


class ValidationProbe(Probe):
    def __init__(self, case):
        super().__init__(case.scenario)
        self.case = case
        self.impulse = 0.0
        if case.timestep:
            self.model.opt.timestep = case.timestep
        if case.tilt:
            axis, degrees = case.tilt
            angle = math.radians(degrees) / 2
            root = self.data.joint("base").qpos
            root[3:7] = [math.cos(angle), 0, 0, 0]
            root[4 + axis] = math.sin(angle)
            mujoco.mj_forward(self.model, self.data)
            # Reset with the lowest edge of a tip resting on the floor.
            z_offsets = []
            for tip in self.tips.values():
                cosine = abs(self.data.geom_xmat[tip, 8])
                radius, half_length = self.model.geom_size[tip, :2]
                reach = half_length * cosine + radius * math.sqrt(max(0, 1 - cosine ** 2))
                z_offsets.append(self.data.geom_xpos[tip, 2] - reach)
            root[2] -= min(z_offsets)
            mujoco.mj_forward(self.model, self.data)

    def command(self):
        super().command()
        if self.case.shove:
            axis, force = self.case.shove
            start = 0.60 if self.scenario == "stance" else 1.70
            tick = round(self.data.time / self.model.opt.timestep)
            first = round(start / self.model.opt.timestep)
            duration = round(0.08 / self.model.opt.timestep)
            applied = force if first <= tick < first + duration else 0.0
            self.data.xfrc_applied[self.rider, axis] = applied
            self.impulse += applied * self.model.opt.timestep


def run(case):
    probe = ValidationProbe(case)
    metrics = measure(probe, case.seconds)
    del metrics["samples"]
    failures = []
    warnings = [warning.name for warning in (
        mujoco.mjtWarning.mjWARN_BADQPOS,
        mujoco.mjtWarning.mjWARN_BADQVEL,
        mujoco.mjtWarning.mjWARN_BADQACC,
        mujoco.mjtWarning.mjWARN_BADCTRL,
    ) if probe.data.warning[warning].number]
    if not metrics["finite"] or warnings:
        failures.append("numerical instability")
    if metrics["fell"]:
        failures.append("fell")
    if metrics["final_continuous_two_loaded_tips_and_pegs_s"] < 0.25:
        failures.append("both stilts and pegs were not loaded for the final 0.25 s")
    if case.scenario == "stance":
        if metrics["two_loaded_tips_and_pegs_s"] < case.seconds * 0.80:
            failures.append("both stilts and pegs were loaded for under 80% of stance")
    else:
        if metrics["longest_left_only_support_s"] < 0.10:
            failures.append("single-stilt support was under 0.10 s")
        if metrics["right_tip_lift_m"] < 0.015:
            failures.append("right tip lifted under 15 mm")
        if metrics["right_tip_forward_displacement_m"] < 0.10:
            failures.append("right tip finished less than 100 mm forward")
        if metrics["left_tip_max_horizontal_drift_m"] > 0.02:
            failures.append("left tip drifted over 20 mm")
    if case.shove and not math.isclose(probe.impulse, case.shove[1] * 0.08, abs_tol=1e-7):
        failures.append("incorrect shove impulse")
    return {
        "case": case.label,
        "group": case.group,
        "passed": not failures,
        "failures": failures,
        "numerical_warnings": warnings,
        "timestep_s": probe.model.opt.timestep,
        "starting_tilt_deg": case.tilt[1] if case.tilt else None,
        "shove_impulse_n_s": round(probe.impulse, 3) if case.shove else None,
        **metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print per-case metrics as JSON")
    parser.add_argument("--require-ready", action="store_true",
                        help="exit with an error if any robustness check fails")
    args = parser.parse_args()
    reports = [run(case) for case in cases()]
    totals = Counter(report["group"] for report in reports)
    passed = Counter(report["group"] for report in reports if report["passed"])
    if args.json:
        print(json.dumps({
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
            "passed": sum(passed.values()),
            "total": len(reports),
            "cases": reports,
        }, indent=2, allow_nan=False))
    else:
        for group, count in totals.items():
            print(f"{group}: {passed[group]}/{count}")
        for report in reports:
            if not report["passed"]:
                print(f"FAIL {report['case']}: {', '.join(report['failures'])}")
    baseline_ok = passed["Baseline"] == totals["Baseline"]
    return 0 if baseline_ok and (not args.require_ready or sum(passed.values()) == len(reports)) else 1


if __name__ == "__main__":
    sys.exit(main())
