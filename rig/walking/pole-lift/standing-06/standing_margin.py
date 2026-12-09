"""Compare standing controllers under identical sagittal kicks and mount verification."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


RIG = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RIG))

from continuous_train import read
from standing_lqr import HOLD, LqrStanding, gain_from_design, verify


BASELINE = RIG / "walking/standing-lqr-grip3/lqr-controller.json"
KICKS = (-.03, .03, -.05, .05)


def make_design(variant, combine=None):
    design = read(BASELINE)
    changes = {variant} if variant != "combined" else {combine, "cap"}
    if "short-filter" in changes:
        design["velocity_filter_s"] = .020
    if "cap" in changes:
        design["correction_limit_rad"] = .45
    if "pole-feedback" in changes:
        design.update(pole_pitch_weight=1500., pole_pitch_rate_weight=25.,
                      arm_effort_weight=70., ignore_pole_velocity=False, pole_angular_feedback=True)
        rig = LqrStanding(design)
        design["gain"] = gain_from_design(rig, rig.q0, rig.u0, design).tolist()
        for key in ("riccati_iterations", "open_loop_unstable", "closed_loop_max_eigenvalue"):
            design.pop(key, None)
    return design


def sagittal_arm_gains(rig):
    model = rig.model
    pitch = [int(model.joint(f"{side}_pole_base").dofadr[0]) + 4 for side in ("left", "right")]
    columns = [4, *pitch, model.nv + 4, *(model.nv + dof for dof in pitch)]
    return {model.actuator(i).name: rig.gain[i, columns].tolist() for i in range(model.nu)
            if model.actuator(i).name.endswith(("_shoulder_pitch", "_elbow"))}


def kick_run(design, kick):
    rig = LqrStanding(design)
    model, data = rig.model, rig.data
    period = HOLD * model.opt.timestep
    kick_tick = round(8. / period)
    arm_columns = [i for i in range(model.nu)
                   if model.actuator(i).name.endswith(("_shoulder_pitch", "_elbow"))]
    pole_pitch_dofs = [int(model.joint(f"{side}_pole_base").dofadr[0]) + 4
                       for side in ("left", "right")]
    n_integral = rig.gain.shape[1] - 2 * model.nv
    compute_targets = rig.targets
    trace, commands = [], []

    def targets(policy):
        time = float(data.time)
        tick = round(time / period)
        if tick == kick_tick:
            data.qvel[0] += kick
        integral = rig.integral.copy() if tick and n_integral else np.zeros(n_integral)
        compute_targets(policy)
        commands.append(data.ctrl.copy())
        if tick < kick_tick:
            return
        goal = rig.setpoint(time)[1]
        velocity = rig.filtered if rig.velocity_filter else data.qvel
        raw = -rig.gain @ np.r_[rig.error, velocity, integral]
        feet, tips, _ = rig.loads()
        up = data.xmat[rig.body].reshape(3, 3)[:, 2]
        trace.append({
            "seconds_since_kick": (tick - kick_tick) * period,
            "filtered_vx_m_s": float(velocity[0]),
            "pitch_deg": float(np.degrees(np.arctan2(up[0], up[2]))),
            "pitch_rate_rad_s": float(data.qvel[4]),
            "pole_pitch_rate_rad_s": data.qvel[pole_pitch_dofs].tolist(),
            "shoe_load_n": feet,
            "tip_load_n": tips,
            "knee_rad": [float(data.qpos[model.joint(f"{side}_knee").qposadr[0]])
                         for side in ("left", "right")],
            "arms_correction_rad": (data.ctrl - goal)[arm_columns].tolist(),
            "arms_pole_rate_contribution_rad": (
                -rig.gain[np.ix_(arm_columns, model.nv + np.asarray(pole_pitch_dofs))]
                @ velocity[pole_pitch_dofs]).tolist(),
            "capped": [model.actuator(i).name for i in np.flatnonzero(np.abs(raw) >= rig.limit)],
        })

    rig.targets = targets
    metrics = rig.run(None, 14.)
    commands = np.asarray(commands)

    def chatter(start, end):
        changes = np.diff(commands[max(0, start - 1):end], axis=0)
        return float(np.sqrt(np.mean(changes ** 2))) if changes.size else None

    return {"kick_x_m_s": kick, "kick_time_s": kick_tick * period, "metrics": metrics,
            "chatter_rad_per_tick": {
                "mount_first_0.5s": chatter(0, round(.5 / period)),
                "before_kick_2s": chatter(round(6. / period), kick_tick),
                "after_kick_first_0.5s": chatter(kick_tick, kick_tick + round(.5 / period)),
            }, "trace": trace}


def save(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("baseline", "short-filter", "pole-feedback", "combined"))
    parser.add_argument("--combine", choices=("short-filter", "pole-feedback"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (args.variant == "combined") != bool(args.combine):
        parser.error("Use --combine only with the combined variant")
    args.out.mkdir(parents=True, exist_ok=False)
    design = make_design(args.variant, args.combine)
    controller = args.out / "controller.json"
    save(controller, design)
    cases = [kick_run(design, kick) for kick in (0., *KICKS)]
    save(args.out / "kicks.json", {
        "controller": str(controller), "cases": cases,
        "arm_gain_columns": ["rider pitch", "left pole pitch", "right pole pitch",
                             "rider pitch rate", "left pole pitch rate", "right pole pitch rate"],
        "arm_gain": sagittal_arm_gains(LqrStanding(design)),
    })
    report = args.out / "verify.json"
    with (args.out / "verify.log").open("x", encoding="utf-8") as stream, redirect_stdout(stream):
        verify(SimpleNamespace(controller=controller, report=report))
    for case in cases:
        metrics = case["metrics"]
        chatter = case["chatter_rad_per_tick"]
        print(case["kick_x_m_s"], metrics["seconds"], metrics["fell"],
              metrics["torso_peak_deg"], round(1000 * chatter["after_kick_first_0.5s"], 3))
    for stage, scores in read(report)["stages"].items():
        print(stage, scores["held_out"]["passed"], scores["stress"]["passed"])


if __name__ == "__main__":
    main()
