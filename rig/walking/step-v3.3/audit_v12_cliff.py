"""Paired v12 lift/carry audit and distance-conditioning ablations."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from audit_v12_distance import numpy_actor, ref_delta
from forward_step import smooth, write_json
from lift_v7_rules import VALIDATION_SEEDS, wilson_lcb
from step_v12 import FULL_REFERENCE_MM, StepTaskV12


TRACE_DISTANCES = (0., .5, 1., 1.5, 2., 3.)
TABLE_DISTANCES = (0., 1., 2., 3., 5.)
_actor = None
_tasks = {}


class Probe(StepTaskV12):
    reference_mm = None
    observation_mm = None

    def observation(self):
        if self.observation_mm is None:
            return super().observation()
        distance, strength = self.distance_mm, self.strength
        self.distance_mm = self.observation_mm
        self.strength = smooth(self.observation_mm / FULL_REFERENCE_MM)
        try:
            return super().observation()
        finally:
            self.distance_mm, self.strength = distance, strength

    def adjust_reference(self, offset, q_ref, v_ref, u_ref):
        native = q_ref.copy(), v_ref.copy(), u_ref.copy()
        if self.reference_mm is None:
            super().adjust_reference(offset, q_ref, v_ref, u_ref)
        else:
            distance, strength, goal = self.distance, self.strength, self.goal
            self.distance = self.reference_mm / 1000.
            self.strength = smooth(self.reference_mm / FULL_REFERENCE_MM)
            self.goal = self.anchors[1, :2] + [self.distance, 0.]
            try:
                super().adjust_reference(offset, q_ref, v_ref, u_ref)
            finally:
                self.distance, self.strength, self.goal = distance, strength, goal
        self.targets = native, (q_ref.copy(), v_ref.copy(), u_ref.copy())

    def commands(self, action, window_t, level, rate):
        result = super().commands(action, window_t, level, rate)
        self.pull_command = float(result[0])
        return result


def init(checkpoint, use_numpy):
    global _actor
    if use_numpy:
        _actor = numpy_actor(checkpoint)
    else:
        from step_policy import load_actor

        actor = load_actor(checkpoint)
        _actor = lambda obs: actor.predict(obs, deterministic=True)[0]


def rollout(seed, distance, variant, trace=False):
    key = variant.startswith("fixed"), trace or variant.startswith("obs") or variant.startswith("ref"), variant
    if key not in _tasks:
        task_type = Probe if key[1] else StepTaskV12
        args = {"near_lift_bridge": key[0]}
        _tasks[key] = task_type(**args)
    task = _tasks[key]
    if variant.startswith("fixed-ramp-"):
        task.bridge_ramp_s = float(variant.removeprefix("fixed-ramp-"))
    task.reference_mm = 1. if variant in ("ref1", "ref1obs1") else None
    task.observation_mm = 1. if variant in ("obs1", "ref1obs1") else None
    obs, _ = task.reset(np.random.default_rng(seed), {"distance_mm": distance})
    rows = []
    total = 0.
    while True:
        action = _actor(obs)
        extras = obs[-8:].tolist()
        clock = task.clock()
        obs, reward, done, truncated, info = task.step(action)
        total += reward
        if trace:
            native, edited = task.targets
            rows.append({"clock_s": clock, "phase": info["step_phase"], "native_phase": task.phase,
                         "hold_goal_s": task.hold_s, "hold_met": bool(task.hold_met), "native_gate": task.native_gate,
                         "carry_at_s": task.params.policy_carry_at_s, "carry_start_s": task.start_carry,
                         "extras": extras, "reward": reward, "reward_terms": info["reward_components"],
                         "planned_distance_mm": task.planned_distance_mm(clock),
                         "done": done, "truncated": truncated, "fell": info["fell"],
                         "cap_N": info["right_cap_N"], "shoe_N": info["right_shoe_N"],
                         "clearance_mm": info["clearance_mm"], "travel_mm": info["forward_m"] * 1000.,
                         "torso_deg": info["torso_actual_tilt_deg"], "pull_N": task.pull_command,
                         "reference_overlay": ref_delta(task, native, edited),
                         "q_ref": edited[0].tolist(), "v_ref": edited[1].tolist(), "u_ref": edited[2].tolist(),
                         "action": action.tolist()})
        if done or truncated:
            np.testing.assert_allclose(total, sum(info["reward_sums"].values()), atol=1e-7)
            return {"seed": seed, "distance": distance, "variant": variant, "success": info["step_success"],
                    "legacy": info["legacy_target_replanted"], "hold_met": bool(task.hold_met),
                    "fell": info["fell"], "last_clock_s": clock, "last_phase": info["step_phase"],
                    "carry_start_s": task.start_carry, "return": total,
                    "landing_error_mm": (None if info["step_landing_error_m"] is None
                                         else 1000. * info["step_landing_error_m"]),
                    "final_error_mm": 1000. * info["step_final_error_m"],
                    "forward_mm": 1000. * info["forward_m"], "loaded_s": info["stable_loaded_s"], "trace": rows}


def run(job):
    return rollout(*job)


def summarize(rows):
    reports = []
    for variant, distance in sorted({(r["variant"], r["distance"]) for r in rows}):
        cases = [r for r in rows if r["variant"] == variant and r["distance"] == distance]
        successes = sum(r["success"] for r in cases)
        reports.append({"variant": variant, "distance": distance, "count": len(cases), "successes": successes,
                        "falls": sum(r["fell"] for r in cases), "legacy": sum(r["legacy"] for r in cases),
                        "hold_met": sum(r["hold_met"] for r in cases), "wilson_lcb": wilson_lcb(successes, len(cases))})
    return reports


def write_trace_diffs(out, traces):
    by_seed = {case["seed"]: case["trace"] for case in traces if case["distance"] == 1.}
    output = []
    for case in traces:
        if case["distance"] == 1.:
            continue
        baseline = by_seed[case["seed"]]
        ticks = []
        for ref, row in zip(baseline, case["trace"]):
            vector_diff = {key: (np.asarray(row[key]) - ref[key]).tolist()
                           for key in ("q_ref", "v_ref", "u_ref", "extras", "action")}
            scalar_diff = {key: row[key] - ref[key] for key in
                           ("clock_s", "hold_goal_s", "carry_at_s", "reward", "pull_N", "cap_N", "shoe_N",
                            "clearance_mm", "travel_mm", "torso_deg")}
            state = {key: (ref[key], row[key]) for key in
                     ("phase", "native_phase", "hold_met", "native_gate", "carry_start_s", "done", "truncated", "fell")}
            keys = ref["reward_terms"].keys() | row["reward_terms"].keys()
            terms = {key: row["reward_terms"].get(key, 0.) - ref["reward_terms"].get(key, 0.)
                     for key in sorted(keys)}
            ticks.append(dict(t=ref["clock_s"], **vector_diff, **scalar_diff, state=state, reward_terms=terms))
        output.append(dict(seed=case["seed"], distance=case["distance"], compared_to_mm=1.,
                           ticks_at_distance=len(case["trace"]), ticks_at_baseline=len(baseline), deltas=ticks))
    with gzip.open(out / "diffs-vs-1mm.json.gz", "wt", encoding="utf-8") as stream:
        json.dump(output, stream, separators=(",", ":"), allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--numpy", action="store_true")
    parser.add_argument("--mode", choices=("before", "fixed", "ablation", "ramp-check"), default="before")
    parser.add_argument("--validation-count", type=int, default=len(VALIDATION_SEEDS))
    args = parser.parse_args()
    if args.workers < 1 or not 1 <= args.validation_count <= len(VALIDATION_SEEDS):
        parser.error("need positive workers and 1–120 validation starts")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.mode == "ablation":
        jobs = [(seed, distance, variant) for seed in VALIDATION_SEEDS[:24]
                for distance in (1., 2., 3.) for variant in ("before", "obs1", "ref1", "ref1obs1")]
    elif args.mode == "ramp-check":
        jobs = [(seed, distance, f"fixed-ramp-{ramp}") for seed in range(1_912_000_000, 1_912_000_024)
                for distance in (2., 3.) for ramp in (.12, .18, .30, .45)]
    else:
        jobs = [(seed, distance, args.mode) for distance in TABLE_DISTANCES
                for seed in VALIDATION_SEEDS[:args.validation_count]]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                             initializer=init, initargs=(args.checkpoint, args.numpy)) as pool:
        if args.mode in ("before", "fixed"):
            trace_jobs = [(seed, distance, args.mode, True)
                          for seed in VALIDATION_SEEDS[:3] for distance in TRACE_DISTANCES]
            traces = list(pool.map(run, trace_jobs))
            with gzip.open(args.out / "traces.json.gz", "wt", encoding="utf-8") as stream:
                json.dump(traces, stream, separators=(",", ":"), allow_nan=False)
            write_trace_diffs(args.out, traces)
        rows = list(pool.map(run, jobs, chunksize=3))
    summary = summarize(rows)
    write_json(args.out / "validation.json", {"checkpoint": str(args.checkpoint), "cases": rows, "summary": summary})
    for row in summary:
        print(row, flush=True)


if __name__ == "__main__":
    main()
