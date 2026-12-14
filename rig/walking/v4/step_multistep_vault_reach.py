"""Trace repeat swings and test a measured swing-clearance hold on the stock walker."""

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

HERE = Path(__file__).resolve().parent
OUT = HERE / "vault-reach"
STANCE_SAMPLE_S = .150
CLEARANCE_M = .140
CLEARANCE_RISE_S = .120
MIN_TIP_GAP_M = .300
MAX_HOLD_S = .420
SEEDS = range(8)


class SwingTrace(ms.MultiStep):
    def __init__(self, ref, params, repaired, p, clearance_hold):
        super().__init__(ref, params, repaired, p)
        self.clearance_hold = clearance_hold
        self.swings = []
        self.stances = []
        self.active = None
        self.pending_stances = []
        self.sample = mujoco.MjData(ref.m)

    def advance(self, d, com, v, tips, shoes, caps):
        catches = len(self.steps)
        super().advance(d, com, v, tips, shoes, caps)
        if len(self.steps) > catches:
            t, side, _, _ = self.steps[-1]
            stance = dict(catch=catches + 1, touchdown_s=t, vx_td_mps=float(v[0]), dv_mps=None,
                          tip_gap_m=float(tips[side, 0] - tips[1 - side, 0]))
            self.stances.append(stance)
            self.pending_stances.append(stance)
            if self.active is not None:
                tick = self.active["profile"][-1]
                self.active["touchdown"] = dict(tick, swing_s=t - self.active["lift_s"])
                self.active = None

    def observe_reach(self, t, side, tip, goal, prediction, com, v, descent, crossing=None, phase=None):
        super().observe_reach(t, side, tip, goal, prediction, com, v, descent, crossing, phase)
        if phase not in ("ms_swing", "ms_plant"):
            return
        if self.active is None:
            self.active = dict(catch=len(self.steps) + 1, lift_s=self.swing_t0,
                               swing_side=side, tip_x_at_lift_m=float(tip[0]),
                               planned_swing_s=self.p["swing_s"], profile=[], touchdown=None)
            self.swings.append(self.active)
        support_x = float(self.ref.rig.d.geom_xpos[self.ref.tip[1 - side], 0])
        clearance = float(tip[2] - self.ref.r - self.floor_z)
        time_fraction = (t - self.swing_t0) / (self.p["swing_s"] + self.p["descent_s"])
        tip_gap = float(tip[0] - support_x)
        reason = None
        if crossing:
            if not self.contact_allowed(time_fraction):
                reason = "too_early"
            elif self.p["catch_fix"] and tip_gap <= .03:
                reason = "insufficient_tip_advance"
            else:
                reason = "accepted_before_descent" if phase == "ms_swing" and not descent else "accepted_in_descent"
        self.active["profile"].append(dict(
            t=t, phase=phase, planned_descent=bool(descent), contact_reason=reason,
            goal_x_m=float(goal), tip_x_m=float(tip[0]), stance_tip_x_m=support_x,
            tip_gap_m=tip_gap, goal_gap_from_tip_m=float(goal - tip[0]),
            clip_at_max_step=bool(abs(goal - support_x - self.p["max_step"]) < 1e-8),
            clearance_m=clearance, prior_ref_x_m=float(self.cap_targets[side, 0]),
            prior_ref_clearance_m=float(self.cap_targets[side, 2] - self.ref.r - self.floor_z),
            vx_mps=float(v[0]), crossing=bool(crossing),
        ))

    def descent_allowed(self, age, swing_tip, stance_tip, clearance):
        if not super().descent_allowed(age, swing_tip, stance_tip, clearance):
            return False
        return (not self.clearance_hold or age >= MAX_HOLD_S - 1e-9
                or swing_tip[0] - stance_tip[0] >= MIN_TIP_GAP_M)

    def targets(self, t, com, v):
        targets = super().targets(t, com, v)
        if self.clearance_hold and self.phase == "ms_swing":
            # Hold vertical clearance until the measured forward step is long
            # enough. The stock descent starts from the last issued height.
            age = t - self.ms_enter
            rise = event.c2_move(np.clip(age / CLEARANCE_RISE_S, 0., 1.))
            side = 1 - self.stance
            floor = self.floor_z + self.ref.r
            self.cap_targets[side, 2] = max(self.cap_targets[side, 2], floor + CLEARANCE_M * rise)
        return targets

    def observe_substep(self, data, dt):
        if not self.pending_stances:
            return
        stance = self.pending_stances[0]
        if data.time - stance["touchdown_s"] < STANCE_SAMPLE_S - 1e-9:
            return
        self.pending_stances.pop(0)
        self.sample.qpos[:] = data.qpos
        self.sample.qvel[:] = data.qvel
        mujoco.mj_kinematics(self.ref.m, self.sample)
        mujoco.mj_comPos(self.ref.m, self.sample)
        _, v = event.com_state(self.ref, self.sample)
        stance["vx_150ms_mps"] = float(v[0])
        stance["dv_mps"] = stance["vx_td_mps"] - float(v[0])


def init_worker():
    global inputs
    inputs = fp.load_inputs()
    assert inputs[0].model_path.name == "takeuma_v4.2.xml"


def case(params, clearance_hold, seed):
    ref, frozen = inputs
    walker = None

    def build(*args):
        nonlocal walker
        walker = SwingTrace(*args, clearance_hold=clearance_hold)
        return walker

    result, trace = ms.run(ref, frozen, seed, params, record=True, controller=build)
    assert len(walker.stances) == result["n_steps"]
    result.update(swings=walker.swings, stances=walker.stances)
    return result, trace


def summarize(rows):
    repeat = [swing for row in rows for swing in row["swings"]]
    planted = [swing for swing in repeat if swing["touchdown"] is not None]
    touchdowns = [swing["touchdown"] for swing in planted]
    second = [swing["touchdown"] for swing in planted if swing["catch"] == 2]
    dv = [s["dv_mps"] for row in rows for s in row["stances"] if s["dv_mps"] is not None]
    repeat_dv = [s["dv_mps"] for row in rows for s in row["stances"]
                 if s["catch"] > 1 and s["dv_mps"] is not None]

    def median(values):
        return float(np.median(values)) if values else None

    return dict(seeds=len(rows), mean_catches=float(np.mean([r["n_steps"] for r in rows])),
                max_catches=max(r["n_steps"] for r in rows), repeat_swings=len(repeat),
                repeat_catches=len(planted), second_catches=len(second),
                repeat_touchdowns_ge_30cm=sum(td["tip_gap_m"] >= .30 for td in touchdowns),
                seeds_ge_30cm=sum(any(s["touchdown"] and s["touchdown"]["tip_gap_m"] >= .30
                                      for s in r["swings"]) for r in rows),
                median_repeat_gap_m=median([td["tip_gap_m"] for td in touchdowns]),
                max_repeat_gap_m=max((td["tip_gap_m"] for td in touchdowns), default=None),
                median_second_gap_m=median([td["tip_gap_m"] for td in second]),
                median_second_swing_s=median([td["swing_s"] for td in second]),
                median_second_goal_gap_m=median([td["goal_gap_from_tip_m"] for td in second]),
                second_landed_before_descent=sum(td["contact_reason"] == "accepted_before_descent" for td in second),
                second_goal_at_max_step=sum(td["clip_at_max_step"] for td in second),
                stance_dv_samples=len(dv), mean_stance_dv_mps=float(np.mean(dv)) if dv else None,
                repeat_stance_dv_samples=len(repeat_dv),
                mean_repeat_stance_dv_mps=float(np.mean(repeat_dv)) if repeat_dv else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=OUT / "input.json")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--clearance-hold", action="store_true", help="Test the raised clearance hold")
    args = parser.parse_args()
    config = json.loads(args.params.read_text())
    params = dict(config["params"], horizon_s=10.)
    label = "clearance-hold" if args.clearance_hold else "stock"
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                             initializer=init_worker) as pool:
        jobs = [pool.submit(case, params, args.clearance_hold, seed) for seed in SEEDS]
        pairs = [job.result() for job in jobs]
    rows = [r for r, _ in pairs]
    summary = summarize(rows)
    event.write_json(OUT / f"{label}.json", dict(input=config, clearance_hold=args.clearance_hold,
                                                summary=summary, runs=rows))
    print(json.dumps(summary, indent=2), flush=True)
    if args.clearance_hold:
        ref, _ = fp.load_inputs()
        event.OUT = OUT
        best, trace = max(pairs, key=lambda pair: (
            max((s["touchdown"]["tip_gap_m"] for s in pair[0]["swings"] if s["touchdown"]), default=0.),
            pair[0]["n_steps"], pair[0]["end_s"]))
        count = best["n_steps"]
        event.publish(ref, "best", trace, f"Seed {best['seed']} makes {count} "
                      f"{'catch' if count == 1 else 'catches'} with the raised swing-clearance hold "
                      f"and ends at {best['end_s']:.2f} seconds.")


if __name__ == "__main__":
    main()
