"""Apply the same fore-aft velocity kick to standing, shifted, and scripted rigs."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


RIG = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RIG))

from continuous_train import read
from ilqr_lift import CHECKPOINT
from pole_lift import PoleLift
from standing_lqr import HOLD, LqrStanding
from weight_transfer import ScheduledShift


CONTROLLER = RIG / "walking" / "standing-lqr-grip3" / "lqr-controller.json"
SCHEDULE = RIG / "walking" / "weight-transfer" / "schedule-left-grip3-fine.json"
KICKS = (0., -.01, .01, -.02, .02, -.03, .03)


def replay(mode, design, knots, kick):
    if mode == "centre":
        rig = LqrStanding(design)
    elif mode == "shift":
        rig = ScheduledShift(design, .125, knots, 5., 2., 3.)
    else:
        rig = PoleLift(design, knots, **CHECKPOINT)
    period = HOLD * rig.model.opt.timestep
    kick_tick = round(8. / period)
    applied = None
    targets = rig.targets

    def kick_then_targets(policy):
        nonlocal applied
        if applied is None and round(float(rig.data.time) / period) == kick_tick:
            applied = float(rig.data.time)
            rig.data.qvel[0] += kick
        targets(policy)

    rig.targets = kick_then_targets
    samples = []

    def observe(_rig, sample):
        time, _, _, _, left, right = sample
        if left + right > 1.:
            samples.append((time, left / (left + right)))

    seconds = 14.
    metrics = rig.run(None, seconds, observer=observe)
    survived = not metrics["fell"] and metrics["seconds"] >= seconds - .003
    hold = [share for time, share in samples if 7. <= time <= 10.]
    final = [share for time, share in samples if time >= seconds - .5]
    if applied is None:
        raise RuntimeError(f"{mode} did not reach the kick tick")
    return {"mode": mode, "kick_x_m_s": kick, "kick_tick": kick_tick, "kick_time_s": round(applied, 6),
            "survived": survived, "seconds": metrics["seconds"], "lean_peak_deg": metrics["torso_peak_deg"],
            "hold_left_share_mean": round(float(np.mean(hold)), 4) if hold else None,
            "final_left_share_mean": round(float(np.mean(final)), 4) if survived and final else None,
            "final_left_share_range": [round(min(final), 4), round(max(final), 4)] if survived and final else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("centre", "shift", "scripted"))
    parser.add_argument("--controller", type=Path, default=CONTROLLER)
    parser.add_argument("--schedule", type=Path, default=SCHEDULE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new report path")
    design = read(args.controller)
    knots = read(args.schedule)["knots"]
    results = [replay(args.mode, design, knots, kick) for kick in KICKS]
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump({"controller": str(args.controller), "schedule": str(args.schedule), "cases": results}, stream, indent=2)
    for row in results:
        print(row["kick_x_m_s"], "survived" if row["survived"] else "fell", row["lean_peak_deg"], row["final_left_share_mean"])


if __name__ == "__main__":
    main()
