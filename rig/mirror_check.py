"""Test whether the trained right step transfers to a physical left step."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from balance_lab import action_for, starts
from benchmark_balance import get_policy
from landing_search import LandingEpisode, prefix_command


class Reflection:
    def __init__(self, model, sideways):
        self.qpos = np.arange(model.nq)
        self.qvel = np.arange(model.nv)
        self.ctrl = np.arange(model.nu)
        self.pos_sign = np.ones(model.nq)
        self.vel_sign = np.ones(model.nv)
        self.ctrl_sign = np.ones(model.nu)
        if not sideways:
            return
        self.pos_sign[:7] = [1, -1, 1, 1, -1, 1, -1]
        self.vel_sign[:6] = [1, -1, 1, -1, 1, -1]
        for actuator in range(model.nu):
            name = model.actuator(actuator).name
            side, joint = name.split("_", 1)
            other = f'{"right" if side == "left" else "left"}_{joint}'
            a, b = model.joint(name), model.joint(other)
            self.qpos[a.qposadr[0]] = b.qposadr[0]
            self.qvel[a.dofadr[0]] = b.dofadr[0]
            self.ctrl[actuator] = model.actuator(other).id
            if name.endswith("_roll"):
                self.pos_sign[a.qposadr[0]] = -1
                self.vel_sign[a.dofadr[0]] = -1
                self.ctrl_sign[actuator] = -1

    def observe(self, model, actual, controller):
        controller.time = actual.time
        controller.qpos[:] = actual.qpos[self.qpos] * self.pos_sign
        controller.qvel[:] = actual.qvel[self.qvel] * self.vel_sign
        controller.ctrl[:] = actual.ctrl[self.ctrl] * self.ctrl_sign
        mujoco.mj_forward(model, controller)

    def motor_targets(self, canonical):
        return canonical.ctrl[self.ctrl] * self.ctrl_sign


def run(baseline, policy, gain, profile, trial, leftward, seconds):
    env = LandingEpisode(baseline, seconds, 1.5, gain)
    env.configure(profile)
    env.reset(trial)
    handoff = env.start_time
    robot = env.robot
    model, shadow = robot.model, robot.data
    physical = mujoco.MjData(model)
    reflection = Reflection(model, leftward)
    mujoco.mj_forward(model, physical)
    # Recreate the prefix in the physical model instead of teleporting to the
    # reflected pose. The scratch data only supplies controller observations.
    dt = model.opt.timestep
    support, swing = ([env.tip_ids[1], env.tip_ids[0]] if leftward else env.tip_ids)
    initial_support = physical.geom_xpos[support, :2].copy()
    initial_swing = physical.geom_xpos[swing].copy()
    max_drift, lift = 0.0, 0.0
    single = longest_single = 0.0
    prefix_fell = False
    model.actuator_forcerange[:] = robot.force_range
    model.geom_friction[env.floor] = env.floor_friction
    model.geom_friction[env.tip_ids] = env.original_tip_friction
    stride = round(.01 / dt)
    for tick in range(round(handoff / dt)):
        reflection.observe(model, physical, shadow)
        if tick % stride == 0:
            tips, pegs, grounded = robot.probe.contacts()
            prefix_fell |= grounded or shadow.xpos[env.rider, 2] < .50 or shadow.xmat[env.rider, 8] < .65
            if tips["left"] > 30 and tips["right"] < 1 and pegs["left"] > 10:
                single += stride * dt
                longest_single = max(longest_single, single)
            else:
                single = 0.0
        prefix_command(robot.probe, profile, env.indices, env.limits)
        physical.ctrl[:] = reflection.motor_targets(shadow)
        mujoco.mj_step(model, physical)
        max_drift = max(max_drift, float(np.linalg.norm(physical.geom_xpos[support, :2] - initial_support)))
        lift = max(lift, float(physical.geom_xpos[swing, 2] - initial_swing[2]))
    physical.qvel[0] += trial.case.velocity_x
    physical.qvel[1] += trial.case.velocity_y * (-1 if leftward else 1)
    model.actuator_forcerange[:] = robot.force_range * trial.case.motor_scale
    model.geom_friction[env.floor, 0] *= trial.friction_scale
    model.geom_friction[env.tip_ids, 0] *= trial.friction_scale
    env.fell = False
    end_loaded = 0.0
    for _ in range(round((seconds - physical.time) / robot.dt)):
        reflection.observe(model, physical, shadow)
        env._sense()
        if env.fell:
            break
        action = action_for(policy, env.observe(), physical.time)
        env.targets(action)
        env.action = action
        physical.ctrl[:] = reflection.motor_targets(shadow)
        for _ in range(env.control_steps):
            mujoco.mj_step(model, physical)
            max_drift = max(max_drift, float(np.linalg.norm(physical.geom_xpos[support, :2] - initial_support)))
        reflection.observe(model, physical, shadow)
        env._sense()
        end_loaded = end_loaded + robot.dt if env.loaded else 0.0
    advance = float(physical.geom_xpos[swing, 0] - initial_swing[0])
    fell = bool(env.fell or prefix_fell)
    passed = (not fell and physical.time >= seconds - robot.dt / 2
              and max_drift <= .020 and advance >= .10 and lift >= .015
              and longest_single >= .10 and end_loaded >= .25)
    return {
        "passed": bool(passed), "fell": fell, "elapsed_s": round(float(physical.time), 3),
        "tip_advance_m": round(advance, 4), "max_support_drift_m": round(max_drift, 4),
        "tip_lift_m": round(lift, 4), "single_support_s": round(longest_single, 3),
        "final_mounted_s": round(end_loaded, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path(__file__).with_name("step-policy.json"))
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--variations", type=int, default=7)
    parser.add_argument("--seed", type=int, default=734_192)
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds < 2 or args.variations < 0:
        parser.error("use a finite horizon of at least two seconds and nonnegative variations")
    controller = get_policy(args.candidate)
    rows = []
    for trial in starts(args.seed, args.variations, .025):
        rows.append({
            "case": trial.case.__dict__,
            "right_step": run(args.baseline, *controller, trial, False, args.seconds),
            "left_step": run(args.baseline, *controller, trial, True, args.seconds),
        })
    summary = {side: sum(row[side]["passed"] for row in rows) for side in ("right_step", "left_step")}
    print(json.dumps({
        "seed": args.seed, "horizon_s": args.seconds, "velocity_range_m_s": .025,
        "trials": len(rows), "summary": summary, "cases": rows,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
