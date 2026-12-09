"""Compare the same sagittal disturbance at mount and in settled standing."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np


RIG = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RIG))

from continuous_train import read
from standing_lqr import HOLD, LqrStanding, gain_from_design


CONTROLLER = RIG / "walking" / "standing-lqr-grip3" / "lqr-controller.json"


def replay(design, start, kick):
    rig = LqrStanding(design)
    model, data = rig.model, rig.data
    period = HOLD * model.opt.timestep
    kick_tick = round(start / period)
    kick_time = kick_tick * period
    targets = rig.targets
    trace = []
    names = [model.actuator(i).name for i in range(model.nu)]
    pole_bodies = [model.jnt_bodyid[model.joint(f"{side}_pole_base").id]
                   for side in ("left", "right")]
    integral_dim = rig.gain.shape[1] - 2 * model.nv

    def observe_targets(policy):
        time = float(data.time)
        tick = round(time / period)
        if kick_tick and tick == kick_tick:
            data.qvel[0] += kick
        integral = np.zeros(integral_dim) if tick == 0 or not integral_dim else rig.integral.copy()
        targets(policy)
        velocity = rig.filtered if rig.velocity_filter else data.qvel
        requested = -rig.gain @ np.r_[rig.error, velocity, integral]
        goal = rig.setpoint(time)[1]
        feet, tips, _ = rig.loads()
        up = data.xmat[rig.body].reshape(3, 3)[:, 2]
        outside = np.abs(requested) >= rig.limit
        clipped = goal + np.clip(requested, -rig.limit, rig.limit)
        if rig.slew:
            clipped = goal + rig.previous
        low, high = model.actuator_ctrlrange.T
        pole_pitch = [math.degrees(math.atan2(data.xmat[body, 2], data.xmat[body, 8]))
                      for body in pole_bodies]
        shoe_relative_x = data.geom_xpos[rig.shoes, 0] - data.geom_xpos[rig.pads, 0]
        trace.append({
            "elapsed_s": round(time - kick_time, 6),
            "vx_m_s": float(data.qvel[0]),
            "filtered_vx_m_s": float(velocity[0]),
            "pitch_deg": math.degrees(math.atan2(up[0], up[2])),
            "pitch_rate_rad_s": float(data.qvel[4]),
            "pole_pitch_deg": pole_pitch,
            "pelvis_z_m": float(data.qpos[2]),
            "joints_rad": dict(zip(names, data.qpos[rig.joints].tolist())),
            "shoe_relative_x_m": shoe_relative_x.tolist(),
            "shoe_n": feet,
            "tip_n": tips,
            "requested_max_rad": float(np.max(np.abs(requested))),
            "cap_actuators": [names[i] for i in np.flatnonzero(outside)],
            "range_actuators": [names[i] for i in np.flatnonzero((clipped < low) | (clipped > high))],
        })

    rig.targets = observe_targets
    seconds = 14. if kick_tick else 10.
    metrics = rig.run(None, seconds, perturb=(kick, 0.) if not kick_tick else (0., 0.))
    post = [sample for sample in trace if sample["elapsed_s"] >= 0.]
    first_cap = next((sample for sample in post if sample["cap_actuators"]), None)
    return {"kick_time_s": kick_time, "kick_x_m_s": kick, "metrics": metrics,
            "first_cap": first_cap,
            "trace": [sample for sample in trace if sample["elapsed_s"] >= -period * 1.01]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", default="baseline", choices=("baseline", "cap", "fore-aft"))
    args = parser.parse_args()
    out = args.output
    design = read(CONTROLLER)
    if args.variant == "cap":
        design["correction_limit_rad"] = .45
    if args.variant == "fore-aft":
        weight = 1e4
        design["gain"] = gain_from_design(LqrStanding(design), np.asarray(design["qpos"]),
                                         np.asarray(design["ctrl"]), design, fore_aft=weight).tolist()
        design["fore_aft_weight"] = weight
        for key in ("open_loop_unstable", "closed_loop_max_eigenvalue", "riccati_iterations"):
            design.pop(key, None)
    if args.variant != "baseline":
        controller = out.with_name(f"{out.stem}-controller.json")
        with controller.open("x", encoding="utf-8") as stream:
            json.dump(design, stream, indent=2)
    else:
        controller = CONTROLLER
    results = [replay(design, 0., kick) for kick in (0., -.03, .03)]
    results += [replay(design, 8., kick) for kick in (0., -.03, .03, -.05, .05)]
    with out.open("x", encoding="utf-8") as stream:
        json.dump({"controller": str(controller), "cases": results}, stream, indent=2)
    for case in results:
        metrics = case["metrics"]
        cap = case["first_cap"]
        print(case["kick_time_s"], case["kick_x_m_s"], metrics["seconds"], metrics["passed"],
              metrics["torso_peak_deg"], None if cap is None else cap["elapsed_s"])


if __name__ == "__main__":
    main()
