"""Track the hip during repeat swings and wait for the body to pass the stance tip."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np

import step_event as event
import step_frozen_plant as fp
import step_multistep as ms
from step_multistep_vault_reach import CLEARANCE_M, CLEARANCE_RISE_S, SEEDS, STANCE_SAMPLE_S

OUT = Path(__file__).resolve().parent
GOAL_AHEAD_M = .05
GOAL_TOLERANCE_M = .05
HIP_PAST_STANCE_M = .30
SWING_TIMEOUT_S = .60


def back_lean(data, pole):
    axis = data.xmat[pole].reshape(3, 3)[:, 2]
    return float(np.degrees(np.arctan2(-axis[0], axis[2])))


class BodyTrack(ms.MultiStep):
    def __init__(self, ref, params, repaired, p):
        super().__init__(ref, params, repaired, p)
        self.hip_x = None
        self.release_reason = None
        self.swings = []
        self.pending_stances = []
        self.sample = mujoco.MjData(ref.m)
        self.back_dwell = [0., 0.]
        self.max_back_dwell = 0.
        self.first_back_trip = None

    def descent_allowed(self, age, swing_tip, stance_tip, clearance):
        # Stock calls this after updating its capture-point goal and before
        # latching the descent height or checking for a touchdown.
        self.goal[0] = self.hip_x + GOAL_AHEAD_M
        error = float(self.goal[0] - swing_tip[0])
        self.reach_fraction = float(np.clip(error / .10, 0., 1.))
        if self.hip_x - stance_tip[0] >= HIP_PAST_STANCE_M and abs(error) <= GOAL_TOLERANCE_M:
            self.release_reason = "hip_past_stance_and_tip_at_goal"
        elif age >= SWING_TIMEOUT_S - 1e-9:
            self.release_reason = "timeout"
        return self.release_reason is not None

    def targets(self, t, com, v):
        targets = super().targets(t, com, v)
        if self.phase == "ms_swing":
            rise = event.c2_move(np.clip((t - self.ms_enter) / CLEARANCE_RISE_S, 0., 1.))
            floor = self.floor_z + self.ref.r
            side = 1 - self.stance
            self.cap_targets[side, 2] = max(self.cap_targets[side, 2], floor + CLEARANCE_M * rise)
        return targets

    def advance(self, d, com, v, tips, shoes, caps):
        # The rider frame origin is midway between the hip joints.
        self.hip_x = float(d.xpos[self.ref.rider, 0])
        phase_before = self.phase
        first = self.stance is None
        first_goal_before = float(self.right_goal[0]) if first else None
        catches = len(self.steps)
        self.release_reason = None
        if phase_before == "ms_plant":
            self.goal[0] = self.hip_x + GOAL_AHEAD_M
        super().advance(d, com, v, tips, shoes, caps)

        landed = len(self.steps) > catches
        if first:
            if self.swing is None:
                return
            lift_s = self.swing["t"]
            side = 1
            goal_x = first_goal_before if landed else self.right_goal[0]
            reason = "stock_first_step" if phase_before != "plant" and self.phase == "plant" else None
        elif landed or self.phase in ("ms_swing", "ms_plant"):
            lift_s = self.swing_t0
            side = self.steps[-1][1] if landed else 1 - self.stance
            goal_x = self.goal[0]
            reason = self.release_reason
        else:
            return

        stance_x = float(tips[1 - side, 0])
        tip_x = float(tips[side, 0])
        tick = dict(t_s=float(d.time), hip_x_m=self.hip_x, stance_tip_x_m=stance_x,
                    hip_past_stance_m=self.hip_x - stance_x, tip_x_m=tip_x,
                    goal_x_m=float(goal_x), tip_to_goal_error_m=float(goal_x - tip_x))
        if not self.swings or self.swings[-1]["lift_s"] != lift_s:
            self.swings.append(dict(catch=catches + 1, swing_side=side, lift_s=lift_s,
                                    lift=tick, release_reason=None, release=None, touchdown=None))
        swing = self.swings[-1]
        swing["last_swing_tick"] = tick
        if reason:
            swing.update(release_reason=reason, release=tick)
        if landed:
            if swing["release_reason"] is None:
                swing["release_reason"] = "touchdown_before_release"
            lean = back_lean(d, self.ref.pole[side])
            touchdown = dict(tick, tip_gap_m=tip_x - stance_x, back_lean_deg=lean,
                             max_back_lean_deg=lean, observed_s=0., vx_mps=float(v[0]),
                             vx_150ms_mps=None, stance_dv_mps=None)
            swing["touchdown"] = touchdown
            self.pending_stances.append((side, touchdown))

    def observe_substep(self, data, dt):
        # Mirror the stock guard for reporting only. The stock run owns the fall decision.
        for side in range(2):
            lean = back_lean(data, self.ref.pole[side])
            grounded = data.geom_xpos[self.ref.tip[side], 2] < .03
            self.back_dwell[side] = (self.back_dwell[side] + dt
                                    if grounded and lean > ms.BACK_HOLD_DEG else 0.)
            dwell = self.back_dwell[side]
            self.max_back_dwell = max(self.max_back_dwell, dwell)
            over_limit = lean > self.p["back_tilt_max"]
            over_time = dwell > ms.BACK_HOLD_S
            if grounded and (over_limit or over_time) and self.first_back_trip is None:
                self.first_back_trip = dict(t_s=float(data.time), side=side, back_lean_deg=lean,
                                            dwell_s=dwell, angle_trip=over_limit, hold_trip=over_time)

        if not self.pending_stances:
            return
        self.sample.qpos[:] = data.qpos
        mujoco.mj_kinematics(self.ref.m, self.sample)
        remaining = []
        for side, td in self.pending_stances:
            elapsed = float(data.time) - td["t_s"]
            td["observed_s"] = elapsed
            td["max_back_lean_deg"] = max(td["max_back_lean_deg"],
                                          back_lean(self.sample, self.ref.pole[side]))
            if elapsed < STANCE_SAMPLE_S - 1e-9:
                remaining.append((side, td))
                continue
            self.sample.qvel[:] = data.qvel
            mujoco.mj_comPos(self.ref.m, self.sample)
            _, v = event.com_state(self.ref, self.sample)
            td["vx_150ms_mps"] = float(v[0])
            td["stance_dv_mps"] = td["vx_mps"] - float(v[0])
        self.pending_stances = remaining


def init_worker():
    global inputs
    inputs = fp.load_inputs()
    if inputs[0].model_path.name != "takeuma_v4.2.xml":
        raise ValueError("Body tracking requires the v4.2 rig")


def case(params, seed):
    ref, frozen = inputs
    walker = None

    def build(*args):
        nonlocal walker
        walker = BodyTrack(*args)
        return walker

    result, trace = ms.run(ref, frozen, seed, params, record=True, controller=build)
    assert sum(s["touchdown"] is not None for s in walker.swings) == result["n_steps"]
    assert (walker.first_back_trip is not None) == result["tilt_fail"]
    for swing in walker.swings:
        if swing["release_reason"] is None:
            swing["release_reason"] = "run_ended_before_release"
    result.update(swings=walker.swings, max_back_hold_s=walker.max_back_dwell,
                  first_back_guard_trip=walker.first_back_trip)
    return result, trace


def summarize(rows):
    swings = [s for r in rows for s in r["swings"]]
    planted = [s for s in swings if s["touchdown"] is not None]
    second_gaps = [s["touchdown"]["tip_gap_m"] for s in planted if s["catch"] == 2]
    repeat_gaps = [s["touchdown"]["tip_gap_m"] for s in planted if s["catch"] > 1]
    samples = [s["touchdown"]["stance_dv_mps"] for s in planted
               if s["touchdown"]["stance_dv_mps"] is not None]
    repeat_samples = [s["touchdown"]["stance_dv_mps"] for s in planted
                      if s["catch"] > 1 and s["touchdown"]["stance_dv_mps"] is not None]
    mean_catches = float(np.mean([r["n_steps"] for r in rows]))
    wide_seconds = sum(gap >= .25 for gap in second_gaps)
    safe_seeds = sum(not r["tilt_fail"] and r["max_back_hold_s"] < ms.BACK_HOLD_S for r in rows)
    return dict(seeds=len(rows), mean_catches=mean_catches,
                catches_by_seed=[r["n_steps"] for r in rows],
                second_catches=len(second_gaps), second_catches_ge_25cm=wide_seconds,
                median_second_gap_m=float(np.median(second_gaps)) if second_gaps else None,
                median_repeat_gap_m=float(np.median(repeat_gaps)) if repeat_gaps else None,
                seeds_under_150ms_without_back_guard_trip=safe_seeds,
                back_guard_trips=sum(r["tilt_fail"] for r in rows),
                max_back_hold_s=max(r["max_back_hold_s"] for r in rows),
                max_grounded_back_lean_deg=max(r["back_tilt_deg"] for r in rows),
                max_post_touchdown_back_lean_deg=max(
                    (s["touchdown"]["max_back_lean_deg"] for s in planted), default=None),
                stance_dv_samples=len(samples),
                mean_stance_dv_mps=float(np.mean(samples)) if samples else None,
                repeat_stance_dv_samples=len(repeat_samples),
                mean_repeat_stance_dv_mps=float(np.mean(repeat_samples)) if repeat_samples else None,
                gate_passed=wide_seconds >= 4 and safe_seeds >= 7 and mean_catches >= 3.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    config = json.loads((OUT / "input.json").read_text())
    params = config["params"]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                             initializer=init_worker) as pool:
        pairs = list(pool.map(case, [params] * len(SEEDS), SEEDS))
    rows = [result for result, _ in pairs]
    summary = summarize(rows)
    best, trace = max(pairs, key=lambda pair: (pair[0]["n_steps"], pair[0]["end_s"]))
    event.write_json(OUT / "bodytrack-swing-log.json",
                     dict(input=config, summary=summary, replay_seed=best["seed"], runs=rows))
    print(json.dumps(summary, indent=2), flush=True)
    init_worker()
    ref, _ = inputs
    event.OUT = OUT
    count = best["n_steps"]
    noun = "catch" if count == 1 else "catches"
    event.publish(ref, "bodytrack", trace,
                  f"Seed {best['seed']} makes {count} {noun} with the swing tip tracking the hip "
                  f"and ends at {best['end_s']:.2f} seconds.")


if __name__ == "__main__":
    main()
