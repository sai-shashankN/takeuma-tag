"""Compare repeat-swing lift and acceleration at the 220 ms fallback."""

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
ARMS = {"A": "control", "B": "immediate lift", "C": "bang-bang hip drive"}
TRACE_MS = 20
CLEAR_HEIGHT_M = .01
EARLY_SPEED_MPS = .30
BANG_SPEED_MPS = 1.10
BANG_DEADLINE_MS = 60


def back_lean(data, pole):
    axis = data.xmat[pole].reshape(3, 3)[:, 2]
    return float(np.degrees(np.arctan2(-axis[0], axis[2])))


class BodyTrack(ms.MultiStep):
    def __init__(self, ref, params, repaired, p, arm):
        super().__init__(ref, params, repaired, p)
        self.trial_arm = arm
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
        self.swing_sample = mujoco.MjData(ref.m)
        self.hip_actuators = [ref.m.actuator(f"{side}_hip_pitch").id for side in ("left", "right")]
        self.hip_dofs = [ref.act_dof[act] for act in self.hip_actuators]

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
            clearance = CLEARANCE_M + .02 if self.trial_arm == "B" else CLEARANCE_M * rise
            self.cap_targets[side, 2] = max(self.cap_targets[side, 2], floor + clearance)
            if self.trial_arm == "C":
                # Remove the position ramp while the hip controls forward speed.
                self.cap_targets[side, 0] = self.ref.rig.d.geom_xpos[self.ref.tip[side], 0]
        return targets

    def add_task_torque(self, data, requested):
        super().add_task_torque(data, requested)
        if self.trial_arm != "C" or self.phase != "ms_swing":
            return
        swing = self.swings[-1]
        if swing["t_clear_ms"] is None:
            return
        side = swing["swing_side"]
        act = self.hip_actuators[side]
        tip = data.geom_xpos[self.ref.tip[side]]
        speed_error = BANG_SPEED_MPS - self.tip_vx(data, side)
        # Map positive hip pitch to world-x at the tip through the rigid foot weld.
        mujoco.mj_jac(self.m, data, self.tip_jac, None, tip, self.ref.foot[side])
        forward_sign = np.sign(self.tip_jac[0, self.hip_dofs[side]])
        requested[act] = self.ref.flim[act] * forward_sign * np.sign(speed_error)
        if swing["bang_drive_start_ms"] is None:
            swing["bang_drive_start_ms"] = round(1000 * (data.time - swing["lift_s"]))

    def sample_swing(self, swing, data, elapsed_ms, applied_hip_torque):
        side = swing["swing_side"]
        tip = data.geom_xpos[self.ref.tip[side]]
        height = float(tip[2] - self.ref.r - self.floor_z)
        speed = self.tip_vx(data, side)
        if self.phase in ("swing", "ms_swing"):
            if swing["t_clear_ms"] is None and height >= CLEAR_HEIGHT_M:
                swing["t_clear_ms"] = elapsed_ms
            if swing["t_v30_ms"] is None and speed >= EARLY_SPEED_MPS:
                swing["t_v30_ms"] = elapsed_ms
            if swing["t_clear_ms"] is not None and swing["t_v110_ms"] is None and speed >= BANG_SPEED_MPS:
                swing["t_v110_ms"] = elapsed_ms
        if elapsed_ms % TRACE_MS == 0:
            swing["trace"].append(dict(
                elapsed_ms=elapsed_ms, phase=self.phase, tip_height_m=height, tip_vx_mps=speed,
                hip_pitch_torque_nm=float(applied_hip_torque),
                tip_dx_from_lift_m=float(tip[0] - swing["lift"]["tip_x_m"]),
                tip_gap_m=float(tip[0] - data.geom_xpos[self.ref.tip[1 - side], 0])))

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
            swing = dict(catch=catches + 1, goal_lead_m=GOAL_LEAD, commit_hip_m=COMMIT_HIP,
                         swing_side=side, lift_s=lift_s, com_vx_at_lift_mps=float(v[0]),
                         swing_rate=SWING_RATE, lift=tick, release_reason=None, release=None,
                         touchdown=None, trace=[], t_clear_ms=None, t_v30_ms=None,
                         t_v110_ms=None, bang_drive_start_ms=None)
            self.swings.append(swing)
            self.sample_swing(swing, d, 0, d.qfrc_actuator[self.hip_dofs[side]])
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
        if self.swings and self.swings[-1]["touchdown"] is None:
            swing = self.swings[-1]
            elapsed_ms = round(1000 * (now - swing["lift_s"]))
            if elapsed_ms % TRACE_MS == 0 or self.phase in ("swing", "ms_swing"):
                # mj_step leaves position caches at the start of the substep.
                sample = self.swing_sample
                sample.qpos[:] = data.qpos
                sample.qvel[:] = data.qvel
                mujoco.mj_kinematics(self.m, sample)
                mujoco.mj_comPos(self.m, sample)
                self.sample_swing(swing, sample, elapsed_ms, data.qfrc_actuator[self.hip_dofs[swing["swing_side"]]])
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


def case(params, arm, seed):
    ref, frozen = inputs
    walker = None

    def build(*args):
        nonlocal walker
        walker = BodyTrack(*args, arm=arm)
        return walker

    result, trace = ms.run(ref, frozen, seed, params, record=True, controller=build)
    assert sum(s["touchdown"] is not None for s in walker.swings) == result["n_steps"]
    assert (walker.first_back_trip is not None) == result["tilt_fail"]
    for swing in walker.swings:
        if swing["release_reason"] is None:
            swing["release_reason"] = "run_ended_before_release"
    result.update(arm=arm, swing_rate=SWING_RATE, swing_timeout_s=SWING_TMOUT,
                  swings=walker.swings, fall_trace=walker.fall_trace(result),
                  max_back_hold_s=walker.max_back_dwell,
                  first_back_guard_trip=walker.first_back_trip)
    return result, trace


def summarize(rows):
    repeat_swings = [s for r in rows for s in r["swings"] if s["catch"] > 1]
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
    reasons = [s["release_reason"] for s in repeat_swings]
    release_speeds = [s["release"]["tip_vx_mps"] for s in repeat_swings if s["release"] is not None]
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
    timing = {}
    for key in ("t_clear_ms", "t_v30_ms", "t_v110_ms"):
        times = [s[key] for s in repeat_swings if s[key] is not None]
        timing[key] = dict(median=float(np.median(times)) if times else None, observed=len(times))
    first_100ms = []
    for at_ms in range(0, 101, TRACE_MS):
        ticks = [t for s in repeat_swings for t in s["trace"] if t["elapsed_ms"] == at_ms]
        first_100ms.append(dict(
            elapsed_ms=at_ms, observed=len(ticks),
            **{key: float(np.median([t[key] for t in ticks])) if ticks else None
               for key in ("tip_dx_from_lift_m", "tip_gap_m", "tip_height_m", "tip_vx_mps")}))
    within_deadline = sum(s["t_v110_ms"] is not None
                          and s["t_v110_ms"] - s["t_clear_ms"] <= BANG_DEADLINE_MS
                          for s in repeat_swings)
    early_clear_and_speed = sum(s["t_clear_ms"] is not None and s["t_clear_ms"] <= 60
                                and s["t_v30_ms"] is not None and s["t_v30_ms"] <= 60
                                for s in repeat_swings)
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
                repeat_swing_count=len(repeat_swings), repeat_swing_timing=timing,
                repeat_clear_and_v30_by_60ms=early_clear_and_speed,
                repeat_v110_within_60ms_after_clear=within_deadline, first_100ms=first_100ms,
                gate=gate, walking_gate_passed=all(gate.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    config = json.loads((OUT / "input.json").read_text())
    params = config["params"]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                             initializer=init_worker) as pool:
        jobs = [pool.submit(case, params, arm, seed) for arm in ARMS for seed in SEEDS]
        pairs = [job.result() for job in jobs]

    arms = []
    for arm, label in ARMS.items():
        rows = [r for r, _ in pairs if r["arm"] == arm]
        arms.append(dict(arm=arm, label=label, summary=summarize(rows), runs=rows))
    control = arms[0]["summary"]
    reference_reproduced = (control["mean_catches"] == 3.375
                            and round(100 * (control["median_repeat_gap_m"] or 0.), 1) == 15.2
                            and control["repeat_timeout_share"] == .75
                            and control["third_catches"] == 8)
    better = max(arms if reference_reproduced else arms[:1],
                 key=lambda arm: (arm["summary"]["walking_gate_passed"],
                                  sum(arm["summary"]["gate"].values()),
                                  arm["summary"]["mean_catches"], arm["summary"]["third_catches"]))
    best, trace = max((pair for pair in pairs if pair[0]["arm"] == better["arm"]),
                      key=lambda pair: (pair[0]["n_steps"], pair[0]["end_s"]))
    walking_pass = reference_reproduced and any(arm["summary"]["walking_gate_passed"] for arm in arms)
    report = dict(reference_reproduced=reference_reproduced, best_arm=better["arm"],
                  replay_seed=best["seed"], walking_gate_passed=walking_pass)
    fall_table = [dict(seed=row["seed"], arm=row["arm"], **row["fall_trace"]) for row, _ in pairs]
    event.write_json(OUT / "bodytrack6-swing-log.json",
                     dict(report, input=config, commit_hip_m=COMMIT_HIP, goal_lead_m=GOAL_LEAD,
                          speed_lead_s=SPEED_LEAD_S, swing_timeout_s=SWING_TMOUT,
                          swing_rate=SWING_RATE, trace_interval_ms=TRACE_MS,
                          clearance_threshold_m=CLEAR_HEIGHT_M, early_speed_threshold_mps=EARLY_SPEED_MPS,
                          bang_speed_target_mps=BANG_SPEED_MPS, bang_deadline_after_clear_ms=BANG_DEADLINE_MS,
                          fall_cause_table=fall_table, arms=arms))
    print(json.dumps(dict(report, arms=[{key: arm[key] for key in ("arm", "summary")}
                                        for arm in arms]), indent=2), flush=True)

    init_worker()
    ref, _ = inputs
    event.OUT = OUT
    count = best["n_steps"]
    noun = "catch" if count == 1 else "catches"
    event.publish(ref, "bodytrack6", trace,
                  f"Seed {best['seed']} makes {count} {noun} with the {better['label']} swing at 220 ms.")


if __name__ == "__main__":
    main()
