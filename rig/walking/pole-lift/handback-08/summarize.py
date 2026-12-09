"""Compare the hand-back gates, end states, and command jumps recorded for brief 08."""

import json
from pathlib import Path
import pickle
import sys

import mujoco
import numpy as np


HERE = Path(__file__).resolve().parent
RIG = HERE.parents[2]
sys.path.insert(0, str(RIG))

from continuous_train import read
from standing_lqr import HOLD, LqrStanding


def state(rig, qpos, qvel, ctrl):
    d = rig.data
    mujoco.mj_resetData(rig.model, d)
    d.qpos[:], d.qvel[:], d.ctrl[:] = qpos, qvel, ctrl
    mujoco.mj_forward(rig.model, d)
    _, (left, right), _ = rig.loads()
    up = d.xmat[rig.body].reshape(3, 3)[:, 2]
    return {"left_tip_share": left / (left + right), "tips_N": [left, right],
            "pitch_deg": float(np.degrees(np.arctan2(up[0], up[2]))),
            "pitch_rate_rad_s": float(d.qvel[4]), "vx_m_s": float(d.qvel[0])}


def trace(name):
    return read(HERE / f"{name}-trace.json")["samples"]


def transition_metrics(samples, end):
    i = next(i for i, row in enumerate(samples) if row["time_s"] >= end)
    last, first = samples[i - 1:i + 1]
    early = [row for row in samples[i:] if row["time_s"] <= end + .1]
    return {
        "last_plan_sample_s": last["time_s"],
        "left_tip_share": last["tip_left_N"] / (last["tip_left_N"] + last["tip_right_N"]),
        "pitch_deg": last["pitch_deg"], "pitch_rate_rad_s": last["pitch_rate_rad_s"],
        "vx_m_s": last["root_vx_m_s"],
        "max_sagittal_command_jump_rad": max(abs(a - b) for a, b in zip(last["ctrl_rad"], first["ctrl_rad"])),
        "min_left_tip_next_100ms_N": min(row["tip_left_N"] for row in early),
        "peak_right_tip_next_100ms_N": max(row["tip_right_N"] for row in early),
    }


def first_shoe_loss(samples, start):
    post = [row for row in samples if row["time_s"] >= start]
    both_off = lambda row: max(row["shoe_left_N"], row["shoe_right_N"]) < 1.
    begin = next((i for i, row in enumerate(post) if both_off(row)), None)
    if begin is None:
        return None
    end = next((i for i in range(begin, len(post)) if not both_off(post[i])), len(post))
    return {"first_s": post[begin]["time_s"], "consecutive_ticks": end - begin,
            "samples_at_onset": post[max(0, begin - 3):begin + 1]}


def main():
    with (HERE.parent / "ilqr-lift-replant-01.pkl").open("rb") as stream:
        plan = pickle.load(stream)
    design = read(RIG / "walking/standing-lqr-grip3/lqr-controller.json")
    knots = read(RIG / "walking/weight-transfer/schedule-left-grip3-fine.json")["knots"]
    rig = LqrStanding(design)
    period = HOLD * rig.model.opt.timestep
    end = plan["start"] + plan["ticks"] * period
    q, v, u = plan["xs"][-1]
    knot = knots[0]
    output = {
        "handback_s": end, "stored_terminal": state(rig, q, v, u),
        "centered_knot": state(rig, knot["qpos"], np.zeros(rig.model.nv), knot["ctrl"]),
        "gates": {}, "transitions": {}, "shoe_loss": {},
    }
    for mode in ("abrupt", "frozen", "state", "tvlqr"):
        for suffix in ("", "-capture"):
            name = mode + suffix
            rows = read(HERE / name / "summary.json")
            forward = next(row for row in rows if row["case"] == "fore-pos-01")
            output["gates"][name] = {
                "revised_pass": sum(row["pass"] for row in rows if not row["case"].startswith("held-")),
                "held_upright": sum(not row["fell"] for row in rows if row["case"].startswith("held-")),
                "forward_01_fell": forward["fell"], "forward_01_end_s": forward["seconds"],
            }
        prefix = "" if mode == "abrupt" else mode + "-"
        output["transitions"][mode] = {case: transition_metrics(trace(prefix + case), end)
                                       for case in ("nominal", "forward")}
    for case in ("back", "back-no-capture", "knee-back", "knee-back-no-capture", "knee-nominal"):
        result = read(HERE / f"{case}.json")
        output["shoe_loss"][case] = {"fell": result["fell"], "seconds": result["seconds"],
                                     "loss": first_shoe_loss(trace(case), plan["start"])}
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
