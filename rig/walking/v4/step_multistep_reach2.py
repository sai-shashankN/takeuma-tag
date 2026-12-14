"""Trace and test repeated-swing reach with paired replays."""

import argparse
import json
from pathlib import Path

import numpy as np

import step_event as event
import step_frozen_plant as fp
import step_multistep as ms

HERE = Path(__file__).resolve().parent
OUT = HERE / "step-part25"
SOURCE = HERE / "step-part24-search" / "best.json"
SEEDS = range(6)
SWING_PHASES = ("ms_swing", "ms_plant")
GPU_SOURCE = HERE.parent / "gpu-warp" / "search-multistep-reach" / "best.json"
GPU_OUT = HERE / "step-part32"


class ReachTrace(ms.MultiStep):
    def __init__(self, *args):
        super().__init__(*args)
        self.swing_ticks = []

    def advance(self, d, com, v, tips, shoes, caps):
        stance, phase, catches = self.stance, self.phase, len(self.steps)
        previous_target_x = float(self.cap_targets[1 - stance, 0]) if stance is not None else None
        super().advance(d, com, v, tips, shoes, caps)
        if stance is None or (phase not in SWING_PHASES and self.phase not in SWING_PHASES):
            return
        swing = 1 - stance
        accepted = len(self.steps) > catches
        self.swing_ticks.append(dict(
            t=float(d.time), catch=catches + 1, attempt=self.attempts, side=swing,
            phase=phase, next_phase=self.phase, accepted=accepted,
            tip_x=float(tips[swing, 0]), stance_x=float(tips[stance, 0]),
            goal_x=float(self.goal[0]), capture_x=float(com[0] + v[0] / ms.OMEGA),
            forecast_x=float(self.xi_pred), com_vx=float(v[0]),
            previous_target_x=previous_target_x,
            clearance_m=float(tips[swing, 2] - self.ref.r - self.floor_z),
        ))


class EarlierForwardSwing(ReachTrace):
    def targets(self, t, com, v):
        targets = super().targets(t, com, v)
        if self.phase == "ms_swing":
            # Give the tip more time to track the forward command before the arc drops.
            age = t - self.ms_enter
            travel_s = 0.70 * self.p["swing_s"]
            progress = event.c2_move(np.clip(age / travel_s, 0., 1.))
            swing = 1 - self.stance
            self.cap_targets[swing, 0] = self.swing_start[0] + progress * (self.goal[0] - self.swing_start[0])
        return targets


def run_panel(ref, frozen, params, controller):
    rows, traces = [], []
    for seed in SEEDS:
        ctrl = None

        def capture(*args):
            nonlocal ctrl
            ctrl = controller(*args)
            return ctrl

        result, trace = ms.run(ref, frozen, seed, params, record=True, controller=capture)
        shortfalls = []
        if ctrl.steps:
            first_catch = next(row for row in ctrl.reach_events if row["t"] == ctrl.steps[0][0])
            shortfalls.append(first_catch["shortfall_m"])
        shortfalls.extend(row["capture_x"] - row["tip_x"] for row in ctrl.swing_ticks if row["accepted"])
        assert len(shortfalls) == result["n_steps"]
        result.update(shortfall_mm=[round(1000 * x, 1) for x in shortfalls],
                      first_lean=ctrl.swing, swing_ticks=ctrl.swing_ticks)
        rows.append(result)
        traces.append(trace)
        print(controller.__name__, seed, result["n_steps"], round(result["end_s"], 3), result["shortfall_mm"], flush=True)
    return rows, traces


def publish_best(ref, rows, traces, filename, description):
    i = max(range(len(rows)), key=lambda i: (rows[i]["n_steps"], rows[i]["end_s"]))
    row = rows[i]
    ending = "before falling" if row["fell"] else "and stays upright"
    caption = (f"{description}: seed {row['seed']} makes {row['n_steps']} catches in "
               f"{row['end_s']:.2f} seconds {ending}.")
    event.publish(ref, filename, traces[i], caption)


def main():
    OUT.mkdir(exist_ok=True)
    snapshot = OUT / "input.json"
    if not snapshot.exists():
        snapshot.write_bytes(SOURCE.read_bytes())
    selected = json.loads(snapshot.read_text())
    ref, frozen = fp.load_inputs()
    assert ref.model_path.name == "takeuma_v4.2.xml"
    baseline, baseline_traces = run_panel(ref, frozen, selected["params"], ReachTrace)
    trial, trial_traces = run_panel(ref, frozen, selected["params"], EarlierForwardSwing)
    for before, after in zip(baseline, trial):
        assert before["first_lean"] == after["first_lean"]
        assert before["steps"][:1] == after["steps"][:1]
        if after["first_lean"] is not None:
            assert after["first_lean"]["vx_rise"] > 0.
    event.write_json(OUT / "baseline.json", baseline)
    event.write_json(OUT / "earlier-forward.json", trial)
    event.OUT = OUT
    publish_best(ref, baseline, baseline_traces, "baseline-best", "Original swing timing")
    publish_best(ref, trial, trial_traces, "best", "Earlier forward swing")


class SwingAudit(ms.MultiStep):
    def __init__(self, *args):
        super().__init__(*args)
        self.swing_ticks = []

    def advance(self, d, com, v, tips, shoes, caps):
        stance, phase, catches = self.stance, self.phase, len(self.steps)
        phase_start = self.enter if stance is None else self.ms_enter
        swing = 1 if stance is None else 1 - stance
        previous_target_x = float(self.cap_targets[swing, 0])
        previous_goal_x = float(self.right_goal[0] if stance is None else self.goal[0]) if (
            stance is None or self.goal is not None
        ) else None
        super().advance(d, com, v, tips, shoes, caps)
        phases = ("pull", "swing", "plant") if stance is None else SWING_PHASES
        if phase not in phases and self.phase not in phases:
            return

        t = float(d.time)
        accepted = len(self.steps) > catches
        if stance is None:
            start = self.swing["t"]
            goal_x = previous_goal_x if accepted else float(self.right_goal[0])
            stance = 0
        else:
            start = self.swing_t0
            goal_x = float(self.goal[0])
        if phase not in phases:
            phase = self.phase
            phase_start = t
        self.swing_ticks.append(dict(
            t=t, catch=catches + 1, attempt=self.attempts, side=swing,
            phase=phase, next_phase=self.phase, phase_s=t - phase_start,
            swing_s=t - start, accepted=accepted, tip_x=float(tips[swing, 0]),
            goal_x=goal_x, capture_x=float(com[0] + v[0] / ms.OMEGA), com_vx=float(v[0]),
            stance_x=float(tips[stance, 0]), previous_target_x=previous_target_x,
            clearance_m=float(tips[swing, 2] - self.ref.r - self.floor_z),
        ))


class LateSwingClearance(SwingAudit):
    """Raise the repeated-swing arc before the baseline's early ground strike."""

    EXTRA_CLEARANCE_M = .050
    LIFT_START_S = .10
    LIFT_RISE_S = .08

    def targets(self, t, com, v):
        targets = super().targets(t, com, v)
        if self.phase == "ms_swing":
            age = t - self.ms_enter
            # Support the late arc, where the tip drops before horizontal travel is complete.
            rise = event.c2_move(np.clip((age - self.LIFT_START_S) / self.LIFT_RISE_S, 0., 1.))
            self.cap_targets[1 - self.stance, 2] += self.EXTRA_CLEARANCE_M * rise
        return targets


def run_gpu_vector_panel(ref, frozen, params, controller):
    cases, traces = [], []
    for seed in range(8):
        def build(*args):
            nonlocal walker
            walker = controller(*args)
            return walker

        walker = None
        result, trace = ms.run(ref, frozen, seed, params, record=True, controller=build)
        landings = [tick for tick in walker.swing_ticks if tick["accepted"]]
        assert len(landings) == result["n_steps"]
        shortfalls = [1000 * (tick["capture_x"] - tick["tip_x"]) for tick in landings]
        result.update(shortfall_mm=shortfalls, swing_ticks=walker.swing_ticks, first_lean=walker.swing)
        cases.append(result)
        traces.append(trace)
        print(controller.__name__, seed, result["n_steps"], round(result["end_s"], 3),
              np.round(shortfalls, 1).tolist(), flush=True)
    return cases, traces


def panel_summary(rows, horizon_s):
    def passes_milestone(row, count):
        sides = [step[1] for step in row["steps"]]
        speed = row["walk_vx_range"]
        return (len(sides) >= count and all(a != b for a, b in zip(sides, sides[1:]))
                and not row["fell"] and row["end_s"] >= horizon_s - event.TICK / 2
                and speed is not None and .20 <= speed[0] <= speed[1] <= .60)

    max_catches = max(row["n_steps"] for row in rows)
    per_catch = []
    for index in range(max_catches):
        values = [row["shortfall_mm"][index] for row in rows if row["n_steps"] > index]
        per_catch.append(dict(catch=index + 1, n=len(values), median_mm=float(np.median(values))))
    return dict(
        seeds=len(rows), falls=sum(row["fell"] for row in rows),
        mean_catches=float(np.mean([row["n_steps"] for row in rows])), max_catches=max_catches,
        mean_end_s=float(np.mean([row["end_s"] for row in rows])),
        mean_peak_vx=float(np.mean([row["peak_vx"] for row in rows])),
        max_peak_vx=max(row["peak_vx"] for row in rows),
        shortfall_per_catch=per_catch,
        reached={str(n): sum(row["n_steps"] >= n for row in rows) for n in (4, 8)},
        milestone={str(n): sum(passes_milestone(row, n) for row in rows) for n in (4, 8)},
        best_seed=max(rows, key=lambda row: (row["n_steps"], row["end_s"]))["seed"],
    )


def test_gpu_vector():
    GPU_OUT.mkdir(exist_ok=True)
    snapshot = GPU_OUT / "input.json"
    if not snapshot.exists():
        snapshot.write_bytes(GPU_SOURCE.read_bytes())
    params = json.loads(snapshot.read_text())["params"]
    ref, frozen = fp.load_inputs()
    assert ref.model_path.name == "takeuma_v4.2.xml"
    baseline, baseline_traces = run_gpu_vector_panel(ref, frozen, params, SwingAudit)
    trial, trial_traces = run_gpu_vector_panel(ref, frozen, params, LateSwingClearance)
    for before, after in zip(baseline, trial):
        assert before["first_lean"] == after["first_lean"]
        assert before["steps"][:1] == after["steps"][:1]
    event.write_json(GPU_OUT / "baseline.json", baseline)
    event.write_json(GPU_OUT / "late-swing-clearance.json", trial)
    event.write_json(GPU_OUT / "summary.json", {
        "baseline": panel_summary(baseline, params["horizon_s"]),
        "late_swing_clearance": panel_summary(trial, params["horizon_s"]),
    })
    event.OUT = GPU_OUT
    publish_best(ref, baseline, baseline_traces, "baseline-best", "Original swing clearance")
    publish_best(ref, trial, trial_traces, "best", "Higher late swing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-vector", action="store_true", help="Test eight nominal starts with the GPU search vector")
    if parser.parse_args().gpu_vector:
        test_gpu_vector()
    else:
        main()
