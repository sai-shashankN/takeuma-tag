"""Measure signed step displacement, audit the overshoot tail and replay the strict gate."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np

from audit_v12_distance import numpy_actor
from forward_step import write_json
from lift_v7_rules import VALIDATION_SEEDS, wilson_lcb
from step_v12 import StepTaskV12


_actor = None
_tasks = {}


class Probe(StepTaskV12):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.target_data = mujoco.MjData(self.m)

    def adjust_reference(self, offset, q_ref, v_ref, u_ref):
        self.target_data.qpos[:] = q_ref
        mujoco.mj_kinematics(self.m, self.target_data)
        self.base_reference_x = float(self.geometry.points(self.target_data)[1, 0] - self.anchors[1, 0])
        native_ctrl = u_ref.copy()
        super().adjust_reference(offset, q_ref, v_ref, u_ref)
        self.target_data.qpos[:] = q_ref
        mujoco.mj_kinematics(self.m, self.target_data)
        points = self.geometry.points(self.target_data)
        self.reference_x = float(points[1, 0] - self.anchors[1, 0])
        self.servo_overlay = float(np.max(np.abs(u_ref - native_ctrl)))
        err = np.empty(self.m.nv)
        mujoco.mj_differentiatePos(self.m, err, 1., q_ref, self.d.qpos)
        correction = -self.orbit["gain"][self.orbit_index] @ np.r_[err, self.d.qvel - v_ref]
        self.lqr_clipped_joints = int(np.sum(np.abs(correction) >= .3))


def init(checkpoint, use_numpy):
    global _actor
    if use_numpy:
        _actor = numpy_actor(checkpoint)
    else:
        from step_policy import load_actor

        model = load_actor(checkpoint)
        _actor = lambda obs: model.predict(obs, deterministic=True)[0]


def rollout(job):
    seed, distance, strict, reach, reach_ticks = job
    key = strict, reach, reach_ticks
    if key not in _tasks:
        task_type = StepTaskV12 if strict else Probe
        _tasks[key] = task_type(strict_step=strict, reach_by_touchdown=reach, reach_ticks=reach_ticks)
    task = _tasks[key]
    obs, _ = task.reset(np.random.default_rng(seed), {"distance_mm": distance})
    rows = []
    total = 0.
    while True:
        t = task.clock()
        action = _actor(obs)
        obs, reward, done, truncated, info = task.step(action)
        total += reward
        if not strict:
            rows.append({"clock_s": t, "phase": info["step_phase"], "native_phase": task.phase,
                         "ref_dx_m": task.reference_x, "native_ref_dx_m": task.base_reference_x,
                         "actual_dx_m": info["forward_m"], "actual_dy_m": info["lateral_m"],
                         "cap_N": info["right_cap_N"], "shoe_N": info["right_shoe_N"],
                         "clearance_mm": info["clearance_mm"], "tilt_deg": info["torso_actual_tilt_deg"],
                         "ref_servo_delta_rad": task.servo_overlay, "lqr_clipped_joints": task.lqr_clipped_joints,
                         "motor_abs_max_rad": float(np.max(np.abs(task.previous[:-1] * task.residual_limit))),
                         "motor_saturated_actions": int(np.count_nonzero(np.abs(action[:-1]) >= .999)),
                         "ctrl_rad": task.d.ctrl.tolist()})
        if done or truncated:
            np.testing.assert_allclose(total, sum(info["reward_sums"].values()), atol=1e-7)
            selected = ("step_success", "fell", "forward_m", "lateral_m", "landing_forward_m", "landing_lateral_m",
                        "legacy_target_replanted", "stable_loaded_s", "reward_sums")
            return {"seed": seed, "distance_mm": distance, **{key: info[key] for key in selected}}, rows


def summary(cases):
    accepted = [r for r in cases if r["step_success"]]
    median = lambda key: float(np.median([r[key] * 1000. for r in accepted])) if accepted else None
    short = sum(r["forward_m"] < .0025 for r in cases)
    return dict(distance_mm=cases[0]["distance_mm"], successes=len(accepted), falls=sum(r["fell"] for r in cases),
                count=len(cases), wilson_lcb=wilson_lcb(len(accepted), len(cases)),
                median_final_dx_mm=float(np.median([r["forward_m"] for r in cases]) * 1000.),
                final_dx_below_2p5_mm=short, final_dx_below_2p5_share=short / len(cases),
                success_median_dx_mm=median("forward_m"), success_median_dy_mm=median("lateral_m"),
                success_median_landing_dy_mm=median("landing_lateral_m"),
                final_overshoots_gt_90_mm=sum(r["forward_m"] > .09 for r in cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--distances", type=float, nargs="+", default=(5., 8.))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--numpy", action="store_true")
    parser.add_argument("--strict-step", action="store_true")
    reach = parser.add_mutually_exclusive_group()
    reach.add_argument("--reach-by-touchdown", action="store_true")
    reach.add_argument("--reach-ticks", type=int)
    args = parser.parse_args()
    if args.reach_ticks is not None and args.reach_ticks < 1:
        parser.error("--reach-ticks must be positive")
    if args.workers < 1 or not all(0. <= d <= 60. for d in args.distances):
        parser.error("need positive workers and distances in [0, 60] mm")
    jobs = [(seed, distance, args.strict_step, args.reach_by_touchdown, args.reach_ticks)
            for distance in args.distances for seed in VALIDATION_SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                             initializer=init, initargs=(args.checkpoint, args.numpy)) as pool:
        scores = list(pool.map(rollout, jobs, chunksize=2))
    cases = [row for row, _ in scores]
    summaries = [summary([row for row in cases if row["distance_mm"] == distance]) for distance in args.distances]
    write_json(args.out, {"checkpoint": str(args.checkpoint), "strict_step": args.strict_step,
                          "reach_by_touchdown": args.reach_by_touchdown,
                          "reach_ticks": args.reach_ticks,
                          "inference": "numpy" if args.numpy else "sb3", "summary": summaries, "cases": cases})
    if not args.strict_step:
        tails = [{"case": row, "ticks": ticks} for row, ticks in scores if row["forward_m"] > .09]
        with gzip.open(args.out.with_name(args.out.stem + "-tail.json.gz"), "wt", encoding="utf-8") as stream:
            json.dump(tails, stream, separators=(",", ":"), allow_nan=False)
    for row in summaries:
        print(row, flush=True)


if __name__ == "__main__":
    main()
