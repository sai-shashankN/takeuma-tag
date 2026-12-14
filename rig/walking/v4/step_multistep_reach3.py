"""Paired test of reach-limited horizontal swing timing on the rigid-foot walker."""

import argparse
import json
from itertools import groupby
from pathlib import Path

import numpy as np

from step_multistep_reach2 import (
    SWING_PHASES, SwingAudit, event, fp, ms, panel_summary, publish_best,
    run_gpu_vector_panel,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "step-part33"
BASELINE = HERE / "step-part32" / "input.json"
# Previous baseline: slowest peak second-swing tip speed and common contact age.
HORIZONTAL = dict(rate_mps=2.62, reserve_s=.060, tolerance_m=.019,
                  descent_fraction=.70, second_contact_prior_s=.204)


class ReachAwareSwing(SwingAudit):
    """Change only the x reference after the first catch."""

    def __init__(self, ref, params, repaired, p):
        super().__init__(ref, params, repaired, p)
        self.horizontal = dict(HORIZONTAL, **self.p.get("reach_horizontal", {}))
        self.previous_clearance = None

    def vertical_reference(self, ages):
        """Sample the stock vertical reference from the current swing state."""
        p = self.p
        ground = self.floor_z + self.ref.r
        side = 1 - self.stance
        f = event.c2_move(np.clip(ages / p["swing_s"], 0., 1.))
        up = event.c2_move(np.clip(ages / .10, 0., 1.))
        arc = self.arc_lift * np.sin(np.pi * np.clip(f / .9, 0., 1.))
        lift = np.maximum(p["lift_m"] * up * (1. - .5 * f), arc)
        reference = self.cap0[side, 2] - ground + lift + p["reach_lift_m"] * self.reach_fraction * up
        if self.phase == "ms_plant":
            plant_age = self.ms_enter - self.swing_t0
            plant_start = self.descent_from[2] - ground
            duration = self.plant_descent_s
        else:
            plant_age = np.ceil(p["swing_s"] / event.TICK - 1e-9) * event.TICK
            last_swing_age = plant_age - event.TICK
            last_f = event.c2_move(np.clip(last_swing_age / p["swing_s"], 0., 1.))
            last_up = event.c2_move(np.clip(last_swing_age / .10, 0., 1.))
            last_arc = self.arc_lift * np.sin(np.pi * np.clip(last_f / .9, 0., 1.))
            plant_start = (self.cap0[side, 2] - ground
                           + max(p["lift_m"] * last_up * (1. - .5 * last_f), last_arc)
                           + p["reach_lift_m"] * self.reach_fraction * last_up)
            duration = p["descent_s"] + p["reach_descent_s"] * self.reach_fraction
        blend = event.c2_move(np.clip((ages - plant_age) / duration, 0., 1.))
        return np.where(ages < plant_age, reference, (1. - blend) * plant_start + blend * p["soft_gap"]), plant_age, duration

    def touchdown_remaining(self, age, clearance, catch, crossing):
        if crossing:
            return 0.
        p = self.p
        ages = age + np.arange(1 + int(np.ceil(
            (p["swing_s"] + p["descent_s"] + p["reach_descent_s"]) / event.TICK
        ))) * event.TICK
        profile, plant_age, duration = self.vertical_reference(ages)
        # Carry the measured vertical tracking error into the remaining reference.
        predicted = profile + clearance - profile[0]
        crossing_indices = np.flatnonzero((predicted[:-1] > 0.) & (predicted[1:] <= 0.))
        remaining = max(0., plant_age + duration - age)
        if crossing_indices.size:
            i = crossing_indices[0]
            remaining = (i + predicted[i] / (predicted[i] - predicted[i + 1])) * event.TICK
        if self.previous_clearance is not None and 0. < clearance < self.previous_clearance:
            remaining = min(remaining, event.TICK * clearance / (self.previous_clearance - clearance))
        prior = self.horizontal["second_contact_prior_s"]
        if catch == 2 and age < prior - 1e-9:
            remaining = min(remaining, prior - age)
        return float(remaining)

    def advance(self, d, com, v, tips, shoes, caps):
        stance = self.stance
        count = len(self.swing_ticks)
        super().advance(d, com, v, tips, shoes, caps)
        if len(self.swing_ticks) == count:
            return
        row = self.swing_ticks[-1]
        if stance is None:
            # The original first step uses its own short-start timing and bounds.
            pull_left = max(0., self.arm_lead - row["phase_s"]) if row["phase"] == "pull" else 0.
            swing_left = .20 if row["phase"] == "pull" else max(0., .20 - row["phase_s"])
            descent_left = max(self.descent_s, self.p["soft_s"])
            if row["phase"] == "plant":
                descent_left = max(0., descent_left - row["phase_s"])
            remaining = 0. if row["accepted"] else pull_left + swing_left + descent_left
            cp_x = row["stance_x"] + (row["capture_x"] - row["stance_x"]) * np.exp(ms.OMEGA * remaining)
            row.update(t_rem=remaining, t_td=row["t"] + remaining, cp_x=cp_x,
                       tip_minus_goal=row["tip_x"] - row["goal_x"])
            return

        h = self.horizontal
        release = row["swing_s"] < 1e-9
        clearance = row["clearance_m"]
        if release:
            self.previous_clearance = None
        crossing = self.previous_clearance is not None and self.previous_clearance > 0. >= clearance
        if row["accepted"]:
            remaining = 0.
        else:
            remaining = self.touchdown_remaining(row["swing_s"], clearance, row["catch"], crossing)
        self.previous_clearance = clearance

        t, tip, support = row["t"], row["tip_x"], row["stance_x"]
        cp_x = support + (row["capture_x"] - support) * np.exp(ms.OMEGA * remaining)
        lower, upper = support + self.p["min_step"], support + self.p["max_step"]
        stride_goal = float(np.clip(cp_x, lower, upper))
        reserve_time = max(0., remaining - h["reserve_s"])
        if release:
            p = self.p
            descent_deadline = p["swing_s"] + h["descent_fraction"] * p["descent_s"]
            transit = max(event.TICK, min(reserve_time, p["swing_s"], descent_deadline))
            self.deadline = t + transit
            required_rate = max(0., stride_goal - tip - h["tolerance_m"]) / transit
            self.horizontal_rate = max(h["rate_mps"], required_rate)
            self.horizontal_x = tip
            self.deadline_error = None
        upper_reach = tip + self.horizontal_rate * reserve_time
        # When the intervals are disjoint, keep the shortest legal placement
        # target and let the rate-limited command approach it.
        goal = max(lower, min(stride_goal, upper_reach))
        if self.deadline_error is None and t >= self.deadline - 1e-9:
            self.deadline_error = tip - goal
        row.update(
            t_rem=remaining, t_td=t + remaining, cp_x=cp_x, goal_x=goal,
            tip_minus_goal=tip - goal, goal_minus_cp=goal - cp_x,
            rate_mps=self.horizontal_rate, reach_upper_x=upper_reach,
            reach_clamped=upper_reach < stride_goal - 1e-9,
            reach_infeasible=upper_reach < lower - 1e-9,
            horizontal_deadline=self.deadline, deadline_error=self.deadline_error,
            floor_crossing=crossing, issued_x=None,
        )

    def targets(self, t, com, v):
        targets = super().targets(t, com, v)
        if self.phase in SWING_PHASES:
            row = self.swing_ticks[-1]
            goal = row["goal_x"]
            error = goal - self.horizontal_x
            transit_left = max(event.TICK, self.deadline - t)
            rate = min(self.horizontal_rate, abs(error) / transit_left)
            self.horizontal_x += float(np.clip(error, -rate * event.TICK, rate * event.TICK))
            self.cap_targets[1 - self.stance, 0] = self.horizontal_x
            row["issued_x"] = self.horizontal_x
        return targets


def summarize_swings(rows):
    report = []
    for row in rows:
        for attempt, ticks in groupby(row["swing_ticks"], key=lambda tick: tick["attempt"]):
            ticks = list(ticks)
            if attempt == 1:
                continue
            active = [tick for tick in ticks if tick["issued_x"] is not None]
            last = ticks[-1]
            crossings = [dict(t=tick["t"], swing_s=tick["swing_s"], phase=tick["phase"],
                              accepted=tick["accepted"])
                         for tick in ticks if tick["floor_crossing"]]
            report.append(dict(
                seed=row["seed"], catch=last["catch"], accepted=last["accepted"],
                ticks=len(active), clamped_ticks=sum(tick["reach_clamped"] for tick in active),
                infeasible_ticks=sum(tick["reach_infeasible"] for tick in active),
                median_goal_minus_cp_mm=1000. * float(np.median([tick["goal_minus_cp"] for tick in ticks])),
                last_goal_minus_cp_mm=1000. * last["goal_minus_cp"],
                last_tip_minus_goal_mm=1000. * last["tip_minus_goal"],
                deadline_tip_minus_goal_mm=None if last["deadline_error"] is None else 1000. * last["deadline_error"],
                rate_mps=last["rate_mps"], crossings=crossings,
            ))
    return report


def before_second_tilt(row):
    return row["tilt_fail"] and row["n_steps"] < 2


def run_pair(params, horizontal):
    ref, frozen = fp.load_inputs()
    assert ref.model_path.name == "takeuma_v4.2.xml"
    baseline, base_replays = run_gpu_vector_panel(ref, frozen, params, SwingAudit)
    trial, trial_replays = run_gpu_vector_panel(
        ref, frozen, dict(params, reach_horizontal=horizontal), ReachAwareSwing,
    )
    assert all(a["first_lean"] == b["first_lean"] and a["steps"][:1] == b["steps"][:1]
               for a, b in zip(baseline, trial))
    swing_report = summarize_swings(trial)
    base_summary = panel_summary(baseline, params["horizon_s"])
    trial_summary = panel_summary(trial, params["horizon_s"])
    shortfalls = [row["shortfall_mm"][1] for row in trial if row["n_steps"] >= 2]
    second = float(np.median(shortfalls)) if shortfalls else None
    new_tilts = [b["seed"] for a, b in zip(baseline, trial) if before_second_tilt(b) and not before_second_tilt(a)]
    gate = dict(
        catch2_n=len(shortfalls), catch2_median_mm=second,
        catch2_shortfall_pass=second is not None and second < 50.,
        catches_pass=trial_summary["mean_catches"] > 3.25 and trial_summary["reached"]["4"] >= 2,
        new_pre_catch2_tilt_seeds=new_tilts, no_new_pre_catch2_tilt=not new_tilts,
    )
    gate["pass"] = gate["catch2_shortfall_pass"] and gate["catches_pass"] and gate["no_new_pre_catch2_tilt"]
    for filename, data in (
        ("baseline", baseline), ("reach-aware", trial), ("swings", swing_report),
        ("summary", dict(baseline=base_summary, trial=trial_summary, gate=gate)),
    ):
        event.write_json(OUT / f"{filename}.json", data)
    event.OUT = OUT
    publish_best(ref, baseline, base_replays, "baseline-best", "Original swing timing")
    publish_best(ref, trial, trial_replays, "best", "Reach-aware forward swing")


def gpu_comparison(path, params, horizontal):
    # The current GPU walker serves as the reference until it has the x policy.
    import gpu_multistep as gpu
    from validate_multistep import compare, summarize
    from step_search_multistep import score

    if not gpu.torch.cuda.is_available() or not gpu.wp.is_cuda_available():
        raise SystemExit("A CUDA device is required for this comparison.")
    ref, frozen = fp.load_inputs()
    cpu, traces = run_gpu_vector_panel(ref, frozen, dict(params, reach_horizontal=horizontal), ReachAwareSwing)
    device = gpu.MultiStepRollout(len(cpu))
    result = device.run(gpu.params_matrix([params] * len(cpu)), list(range(len(cpu))), record_phase=False)
    comparisons = []
    for i, (row, trace) in enumerate(zip(cpu, traces)):
        speeds = [max(0., tick["com_vx"] - .6) for tick in trace if tick["t"] > 1.]
        row["over_speed"] = float(np.mean(speeds)) if speeds else 0.
        row["score"] = score(row)
        comparisons.append(compare(row, gpu.gpu_row(result, i, seed=i)))
    report = dict(params_file=str(path), summary=summarize(comparisons), cases=comparisons)
    event.write_json(OUT / "gpu-comparison.json", report)
    print(json.dumps(report["summary"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=BASELINE)
    parser.add_argument("--gpu-parity", action="store_true", help="Compare the candidate CPU runs to the GPU walker")
    args = parser.parse_args()
    config = json.loads(args.params.read_text())
    params = config["params"]
    horizontal = config.get("reach_horizontal", HORIZONTAL)
    OUT.mkdir(exist_ok=True)
    if args.gpu_parity:
        gpu_comparison(args.params, params, horizontal)
    else:
        event.write_json(OUT / "params.json", dict(params=params, reach_horizontal=horizontal))
        run_pair(params, horizontal)


if __name__ == "__main__":
    main()
