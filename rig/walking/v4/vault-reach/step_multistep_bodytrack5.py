"""Compare forward swing drive rates at the 220 ms descent fallback."""

import argparse
import json
from collections import deque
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
GOAL_LEAD = -.10
COMMIT_HIP = .05
GOAL_TOLERANCE_M = .10
SPEED_LEAD_S = .20
SWING_TMOUT = .22
SWING_RATE = 1.0
SWING_RATES = (1.0, 1.6)


def back_lean(data, pole):
    axis = data.xmat[pole].reshape(3, 3)[:, 2]
    return float(np.degrees(np.arctan2(-axis[0], axis[2])))


class BodyTrack(ms.MultiStep):
    def __init__(self, ref, params, repaired, p):
        super().__init__(ref, params, repaired, p)
        self.hip_x = None
        self.hip_vx = None
        self.hip_x_dof = ref.m.joint("rider_base").dofadr[0]
        self.release_reason = None
        self.swings = []
        self.pending_stances = []
        self.sample = mujoco.MjData(ref.m)
        self.back_dwell = [0., 0.]
        self.max_back_dwell = 0.
        self.first_back_trip = None
        self.hip_speed_history = deque()
        self.tip_jac = np.empty((3, ref.m.nv))

    def tip_vx(self, data, side):
        mujoco.mj_jacGeom(self.ref.m, data, self.tip_jac, None, self.ref.tip[side])
        return float(self.tip_jac[0] @ data.qvel)

    def plant_goal_x(self):
        return self.hip_x + GOAL_LEAD + SPEED_LEAD_S * self.hip_vx

    def descent_allowed(self, age, swing_tip, stance_tip, clearance):
        # Stock calls this after updating its capture-point goal and before
        # latching the descent height or checking for a touchdown.
        self.goal[0] = self.plant_goal_x()
        error = float(self.goal[0] - swing_tip[0])
        self.reach_fraction = float(np.clip(error / .10, 0., 1.))
        if self.hip_x >= stance_tip[0] + COMMIT_HIP:
            self.release_reason = "goal_window" if abs(error) <= GOAL_TOLERANCE_M else "hip_only"
        elif age >= SWING_TMOUT - 1e-9:
            self.release_reason = "timeout"
        return self.release_reason is not None

    def targets(self, t, com, v):
        targets = super().targets(t, com, v)
        if self.phase == "ms_swing":
            rise = event.c2_move(np.clip((t - self.ms_enter) / CLEARANCE_RISE_S, 0., 1.))
            floor = self.floor_z + self.ref.r
            side = 1 - self.stance
            if SWING_RATE != 1.0:
                # Scale only the forward displacement commanded from liftoff.
                forward = max(0., self.cap_targets[side, 0] - self.swing_start[0])
                self.cap_targets[side, 0] += (SWING_RATE - 1.) * forward
            self.cap_targets[side, 2] = max(self.cap_targets[side, 2], floor + CLEARANCE_M * rise)
        return targets

    def advance(self, d, com, v, tips, shoes, caps):
        # The rider frame origin is midway between the hip joints.
        self.hip_x = float(d.xpos[self.ref.rider, 0])
        # Free-joint translation and its velocity are expressed in world axes.
        self.hip_vx = float(d.qvel[self.hip_x_dof])
        phase_before = self.phase
        first = self.stance is None
        first_goal_before = float(self.right_goal[0]) if first else None
        catches = len(self.steps)
        pickup_count = len(self.release_log)
        self.release_reason = None
        if phase_before == "ms_plant":
            self.goal[0] = self.plant_goal_x()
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
                    tip_gap_m=tip_x - stance_x,
                    hip_vx_mps=self.hip_vx, hip_past_stance_m=self.hip_x - stance_x, tip_x_m=tip_x,
                    goal_x_m=float(goal_x), tip_to_goal_error_m=float(goal_x - tip_x))
        if len(self.release_log) > pickup_count:
            pickup = self.release_log[-1]
            pickup.update(tip_vx_mps=self.tip_vx(d, 1 - pickup["stance"]), swing_rate=SWING_RATE)
        if not self.swings or self.swings[-1]["lift_s"] != lift_s:
            self.swings.append(dict(catch=catches + 1, goal_lead_m=GOAL_LEAD, commit_hip_m=COMMIT_HIP,
                                    swing_side=side, lift_s=lift_s,
                                    swing_rate=SWING_RATE, lift=tick, release_reason=None,
                                    release=None, touchdown=None))
        swing = self.swings[-1]
        swing["last_swing_tick"] = tick
        if reason:
            swing.update(release_reason=reason,
                         release=dict(tick, tip_vx_mps=self.tip_vx(d, side), swing_rate=SWING_RATE))
        if landed:
            if swing["release_reason"] is None:
                swing["release_reason"] = "touchdown_before_release"
            lean = back_lean(d, self.ref.pole[side])
            touchdown = dict(tick, tip_vx_mps=self.tip_vx(d, side), swing_rate=SWING_RATE, back_lean_deg=lean,
                             max_back_lean_deg=lean, observed_s=0., vx_mps=float(v[0]),
                             vx_150ms_mps=None, stance_dv_mps=None)
            swing["touchdown"] = touchdown
            self.pending_stances.append((side, touchdown))

    def observe_substep(self, data, dt):
        now = float(data.time)
        hip_vx = float(data.qvel[self.hip_x_dof])
        self.hip_speed_history.append((now, hip_vx))
        while (len(self.hip_speed_history) > 1
               and self.hip_speed_history[1][0] <= now - STANCE_SAMPLE_S + 1e-9):
            self.hip_speed_history.popleft()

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
            td["hip_vx_150ms_mps"] = hip_vx
            td["hip_dv_150ms_mps"] = td["hip_vx_mps"] - hip_vx
            self.sample.qvel[:] = data.qvel
            mujoco.mj_comPos(self.ref.m, self.sample)
            _, v = event.com_state(self.ref, self.sample)
            td["vx_150ms_mps"] = float(v[0])
            td["stance_dv_mps"] = td["vx_mps"] - float(v[0])
        self.pending_stances = remaining


    def fall_trace(self, result):
        data = self.ref.rig.d
        now = float(data.time)
        hip_vx = float(data.qvel[self.hip_x_dof])
        recent_dv = None
        if self.hip_speed_history:
            prev_t, prev_vx = self.hip_speed_history[0]
            if abs(now - prev_t - STANCE_SAMPLE_S) < 1e-9:
                recent_dv = prev_vx - hip_vx

        last_plant = next((s["touchdown"] for s in reversed(self.swings) if s["touchdown"]), None)
        active = self.swings[-1] if self.swings and self.swings[-1]["touchdown"] is None else None
        release = active["release"] if active else None
        support_side = self.stance if self.stance is not None else 0
        swing_side = active["swing_side"] if active else 1 - support_side
        side = ("left", "right")[support_side]
        com_x = float(data.subtree_com[self.ref.rider, 0])
        tip_x = float(data.geom_xpos[self.ref.tip[support_side], 0])
        com_ahead = com_x - tip_x
        direction = "ahead" if com_ahead > 0. else "behind" if com_ahead < 0. else "over"
        knee = float(np.degrees(data.joint(f"{side}_knee").qpos[0]))
        thigh = back_lean(data, self.ref.m.body(f"{side}_thigh").id)

        if not result["fell"]:
            cause = None
        elif self.first_back_trip:
            trip = self.first_back_trip
            if trip["angle_trip"] and trip["hold_trip"]:
                cause = "grounded_back_lean_angle_and_hold"
            else:
                cause = "grounded_back_lean_angle" if trip["angle_trip"] else "grounded_back_lean_hold"
        elif active and direction == "ahead":
            cause = "forward_fall_before_next_plant"
        elif active and direction == "behind":
            cause = "backward_fall_before_next_plant"
        else:
            cause = f"body_fall_com_{direction}_stance"

        return dict(t_s=now, phase=self.phase, fell=result["fell"], cause=cause, stance_side=support_side,
                    t_since_last_plant_s=now - last_plant["t_s"] if last_plant else None,
                    hip_vx_mps=hip_vx, hip_dv_trailing_150ms_mps=recent_dv,
                    last_plant_hip_dv_150ms_mps=last_plant.get("hip_dv_150ms_mps") if last_plant else None,
                    com_ahead_of_stance_tip_m=com_ahead, com_position=direction,
                    swing_in_flight=active is not None, swing_catch=active["catch"] if active else None,
                    release_branch=active["release_reason"] if active else None,
                    swing_timeout_truncated=active["release_reason"] == "timeout" if active else None,
                    tip_gap_at_release_m=release["tip_gap_m"] if release else None,
                    tip_vx_at_release_mps=release["tip_vx_mps"] if release else None,
                    swing_tip_vx_at_end_mps=self.tip_vx(data, swing_side), swing_rate=SWING_RATE,
                    stance_knee_joint_deg=knee, stance_thigh_forward_deg=thigh,
                    com_z_m=float(data.subtree_com[self.ref.rider, 2]),
                    torso_tilt_deg=float(np.degrees(np.arccos(np.clip(data.xmat[self.ref.rider, 8], -1., 1.)))))


def init_worker():
    global inputs
    inputs = fp.load_inputs()
    if inputs[0].model_path.name != "takeuma_v4.2.xml":
        raise ValueError("Body tracking requires the v4.2 rig")


def case(params, swing_rate, seed):
    global SWING_RATE
    SWING_RATE = swing_rate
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
    result.update(swing_rate=SWING_RATE, swing_timeout_s=SWING_TMOUT,
                  swings=walker.swings, fall_trace=walker.fall_trace(result),
                  max_back_hold_s=walker.max_back_dwell,
                  first_back_guard_trip=walker.first_back_trip)
    return result, trace


def summarize(rows):
    swings = [s for r in rows for s in r["swings"] if s["touchdown"] is not None]
    touchdowns = [s["touchdown"] for s in swings]
    repeat_touchdowns = [s["touchdown"] for s in swings if s["catch"] > 1]
    samples = [td["stance_dv_mps"] for td in touchdowns if td["stance_dv_mps"] is not None]
    repeat_samples = [td["stance_dv_mps"] for td in repeat_touchdowns if td["stance_dv_mps"] is not None]

    def median_gap(tds):
        return float(np.median([td["tip_gap_m"] for td in tds])) if tds else None

    mean_catches = float(np.mean([r["n_steps"] for r in rows]))
    third_catches = sum(len(r["steps"]) >= 3 and r["steps"][0][1] == r["steps"][2][1]
                        and r["steps"][0][1] != r["steps"][1][1] for r in rows)
    safe_seeds = sum(not r["tilt_fail"] and r["back_tilt_deg"] <= 6. for r in rows)
    reasons = [s["release_reason"] for r in rows for s in r["swings"] if s["catch"] > 1]
    release_speeds = [s["release"]["tip_vx_mps"] for r in rows for s in r["swings"]
                      if s["catch"] > 1 and s["release"] is not None]
    reason_counts = {reason: reasons.count(reason) for reason in (
        "goal_window", "hip_only", "timeout", "touchdown_before_release", "run_ended_before_release")}
    mean_dv = float(np.mean(samples)) if samples else None
    repeat_gap = median_gap(repeat_touchdowns)
    n_releases = sum(reason_counts[reason] for reason in ("goal_window", "hip_only", "timeout"))
    timeout_share = reason_counts["timeout"] / n_releases if n_releases else None
    grouped_falls = {}
    for row in rows:
        cause = row["fall_trace"]["cause"]
        if cause is not None:
            grouped_falls.setdefault(cause, []).append(row["seed"])
    fall_causes = {name: dict(count=len(seeds), seeds=seeds) for name, seeds in sorted(grouped_falls.items())}
    gate = dict(third_catches=third_catches >= 5,
                mean_catches=mean_catches >= 3.5,
                mean_stance_dv150=mean_dv is not None and mean_dv <= .12,
                back_hold=safe_seeds == len(SEEDS),
                median_repeat_gap=repeat_gap is not None and .20 <= repeat_gap <= .35,
                repeat_timeout_share=timeout_share is not None and timeout_share < .25)
    return dict(seeds=len(rows), mean_catches=mean_catches,
                catches_by_seed=[r["n_steps"] for r in rows], third_catches=third_catches,
                median_repeat_gap_m=repeat_gap, median_all_gap_m=median_gap(touchdowns),
                median_second_gap_m=median_gap([s["touchdown"] for s in swings if s["catch"] == 2]),
                seeds_within_grounded_back_lean_gate=safe_seeds, release_reason_counts=reason_counts,
                repeat_timeout_share=timeout_share, repeat_releases=n_releases, fall_causes=fall_causes,
                median_repeat_release_tip_vx_mps=float(np.median(release_speeds)) if release_speeds else None,
                back_guard_trips=sum(r["tilt_fail"] for r in rows),
                max_back_hold_s=max(r["max_back_hold_s"] for r in rows),
                max_grounded_back_lean_deg=max(r["back_tilt_deg"] for r in rows),
                max_post_touchdown_back_lean_deg=max(
                    (td["max_back_lean_deg"] for td in touchdowns), default=None),
                stance_dv_samples=len(samples), mean_stance_dv_mps=mean_dv,
                repeat_stance_dv_samples=len(repeat_samples),
                mean_repeat_stance_dv_mps=float(np.mean(repeat_samples)) if repeat_samples else None,
                gate=gate, walking_gate_passed=all(gate.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    config = json.loads((OUT / "input.json").read_text())
    params = config["params"]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                             initializer=init_worker) as pool:
        jobs = [pool.submit(case, params, rate, seed) for rate in SWING_RATES for seed in SEEDS]
        pairs = [job.result() for job in jobs]

    arms = []
    for rate in SWING_RATES:
        rows = [r for r, _ in pairs if r["swing_rate"] == rate]
        arms.append(dict(swing_rate=rate, summary=summarize(rows), runs=rows))
    control, faster = (arm["summary"] for arm in arms)
    reference_reproduced = (control["mean_catches"] == 3.375
                            and round(100 * (control["median_repeat_gap_m"] or 0.), 1) == 15.2
                            and control["repeat_timeout_share"] == .75
                            and control["third_catches"] == 8)
    control_speed = control["median_repeat_release_tip_vx_mps"]
    faster_speed = faster["median_repeat_release_tip_vx_mps"]
    speed_ratio = faster_speed / control_speed if control_speed and faster_speed is not None else None
    better = max(arms if reference_reproduced else arms[:1],
                 key=lambda arm: (arm["summary"]["walking_gate_passed"],
                                  sum(arm["summary"]["gate"].values()),
                                  arm["summary"]["mean_catches"], arm["summary"]["third_catches"]))
    better_rate = better["swing_rate"]
    best, trace = max((pair for pair in pairs if pair[0]["swing_rate"] == better_rate),
                      key=lambda pair: (pair[0]["n_steps"], pair[0]["end_s"]))
    walking_pass = reference_reproduced and any(arm["summary"]["walking_gate_passed"] for arm in arms)
    report = dict(reference_reproduced=reference_reproduced, better_swing_rate=better_rate,
                  repeat_release_tip_vx_ratio=speed_ratio,
                  swing_speed_saturation=(speed_ratio < 1.3
                                          if reference_reproduced and speed_ratio is not None else None),
                  replay_seed=best["seed"], walking_gate_passed=walking_pass)
    fall_table = [dict(seed=row["seed"], **row["fall_trace"]) for row, _ in pairs]
    event.write_json(OUT / "bodytrack5-swing-log.json",
                     dict(report, input=config, commit_hip_m=COMMIT_HIP, goal_lead_m=GOAL_LEAD,
                          speed_lead_s=SPEED_LEAD_S, swing_timeout_s=SWING_TMOUT,
                          fall_cause_table=fall_table, arms=arms))
    print(json.dumps(dict(report, arms=[{key: arm[key] for key in ("swing_rate", "summary")}
                                        for arm in arms]), indent=2), flush=True)

    init_worker()
    ref, _ = inputs
    event.OUT = OUT
    count = best["n_steps"]
    noun = "catch" if count == 1 else "catches"
    event.publish(ref, "bodytrack5", trace,
                  f"Seed {best['seed']} makes {count} {noun} at {better_rate:g}× swing drive with a 220 ms fallback.")


if __name__ == "__main__":
    main()
