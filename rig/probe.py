"""Run a fixed-timestep contact probe on the mounted Takeuma Tag rider."""

import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np


MODEL = Path(__file__).with_name("takeuma.xml")
SIDES = ("left", "right")


class Probe:
    def __init__(self, scenario):
        self.model = mujoco.MjModel.from_xml_path(str(MODEL))
        self.data = mujoco.MjData(self.model)
        self.scenario = scenario
        self.actuators = {
            self.model.actuator(i).name: i for i in range(self.model.nu)
        }
        self.floor = self.model.geom("floor").id
        self.rider = self.model.body("rider").id
        self.tips = {side: self.model.geom(f"{side}_tip").id for side in SIDES}
        self.pegs = {side: self.model.geom(f"{side}_peg").id for side in SIDES}
        self.shoes = {side: self.model.geom(f"{side}_shoe").id for side in SIDES}
        self.contact_wrench = np.zeros(6)
        mujoco.mj_forward(self.model, self.data)

    def set_target(self, name, value):
        index = self.actuators[name]
        self.data.ctrl[index] = np.clip(value, *self.model.actuator_ctrlrange[index])

    def command(self):
        d = self.data
        rider_pitch = np.arctan2(d.xmat[self.rider, 2], d.xmat[self.rider, 8])
        rider_roll = np.arctan2(-d.xmat[self.rider, 5], d.xmat[self.rider, 8])
        if self.scenario == "stance":
            for side in SIDES:
                self.set_target(f"{side}_shoulder_pitch", -0.075)
                self.set_target(f"{side}_elbow", 0.15)
                self.set_target(f"{side}_wrist_pitch", rider_pitch - 0.075)
            return

        # These are scripted joint targets for diagnosing contact, with no
        # forces on the floating root. The forward pulse is a first step test.
        shift = smoothstep((d.time - 0.45) / 0.55) * (1 - smoothstep((d.time - 0.94) / 0.38))
        lift = smoothstep((d.time - 1.0) / 0.22) * (1 - smoothstep((d.time - 1.23) / 0.28))
        forward = smoothstep((d.time - 1.04) / 0.40)
        for side in SIDES:
            roll = -0.16 * shift - 0.55 * rider_roll
            self.set_target(f"{side}_hip_roll", roll)
            self.set_target(f"{side}_ankle_roll", -roll - rider_roll)
            self.set_target(f"{side}_shoulder_roll", roll)
            self.set_target(f"{side}_wrist_roll", -roll - rider_roll)

        self.set_target("right_hip_pitch", 0.36 * lift + 0.28 * forward)
        self.set_target("right_knee", -0.75 * lift)
        self.set_target("right_ankle_pitch", rider_pitch + 0.39 * lift - 0.28 * forward)
        shoulder = -0.40 * lift + 0.16 * forward
        elbow = 0.81 * lift
        self.set_target("right_shoulder_pitch", shoulder)
        self.set_target("right_elbow", elbow)
        self.set_target("right_wrist_pitch", rider_pitch - shoulder - elbow)

    def step(self):
        self.command()
        mujoco.mj_step(self.model, self.data)

    def contacts(self):
        tip_loads = dict.fromkeys(SIDES, 0.0)
        peg_loads = dict.fromkeys(SIDES, 0.0)
        body_ground = False
        for index, contact in enumerate(self.data.contact):
            pair = {contact.geom1, contact.geom2}
            mujoco.mj_contactForce(self.model, self.data, index, self.contact_wrench)
            load = float(self.contact_wrench[0])
            if load <= 0.01:
                continue
            for side in SIDES:
                if pair == {self.floor, self.tips[side]}:
                    tip_loads[side] += load
                if pair == {self.shoes[side], self.pegs[side]}:
                    peg_loads[side] += load
            if self.floor in pair and not pair.intersection(self.tips.values()):
                body_ground = True
        return tip_loads, peg_loads, body_ground


def smoothstep(value):
    value = min(1.0, max(0.0, value))
    return value * value * (3 - 2 * value)


def measure(probe, seconds):
    data = probe.data
    minimum_height = float(data.xpos[probe.rider, 2])
    longest_single = single = 0
    final_mounted = 0
    stance_samples = 0
    samples = []
    fell = False
    tip_lift = 0.0
    step_size = probe.model.opt.timestep
    start_tip = data.geom_xpos[probe.tips["right"]].copy()
    start_left_tip = data.geom_xpos[probe.tips["left"], :2].copy()
    left_tip_drift = 0.0
    for step in range(round(seconds / step_size)):
        probe.step()
        tips, pegs, grounded = probe.contacts()
        height = float(data.xpos[probe.rider, 2])
        minimum_height = min(minimum_height, height)
        fell |= grounded or height < 0.50 or data.xmat[probe.rider, 8] < 0.65
        mounted = all(tips[side] > 10 and pegs[side] > 10 for side in SIDES)
        stance_samples += mounted
        final_mounted = final_mounted + 1 if mounted else 0
        tip_lift = max(tip_lift, float(data.geom_xpos[probe.tips["right"], 2] - start_tip[2]))
        left_tip_drift = max(left_tip_drift, np.linalg.norm(data.geom_xpos[probe.tips["left"], :2] - start_left_tip))
        if tips["left"] > 30 and tips["right"] < 1 and pegs["left"] > 10:
            single += 1
            longest_single = max(longest_single, single)
        else:
            single = 0
        if (step + 1) % round(0.20 / step_size) == 0:
            samples.append({
                "time_s": round(data.time, 3),
                "tip_load_n": {side: round(tips[side], 1) for side in SIDES},
                "peg_load_n": {side: round(pegs[side], 1) for side in SIDES},
                "com_m": data.subtree_com[probe.rider].round(4).tolist(),
            })
    return {
        "scenario": probe.scenario,
        "duration_s": round(data.time, 3),
        "finite": bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()),
        "fell": bool(fell),
        "minimum_pelvis_height_m": round(minimum_height, 4),
        "two_loaded_tips_and_pegs_s": round(stance_samples * step_size, 3),
        "final_continuous_two_loaded_tips_and_pegs_s": round(final_mounted * step_size, 3),
        "longest_left_only_support_s": round(longest_single * step_size, 3),
        "left_tip_max_horizontal_drift_m": round(float(left_tip_drift), 4),
        "right_tip_lift_m": round(tip_lift, 4),
        "right_tip_forward_displacement_m": round(float(data.geom_xpos[probe.tips["right"], 0] - start_tip[0]), 4),
        "samples": samples,
    }


def view(probe):
    import mujoco.viewer

    m, d = probe.model, probe.data
    with mujoco.viewer.launch_passive(m, d) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0, 0, 0.57]
            viewer.cam.distance = 2.5
            viewer.cam.azimuth = 125
            viewer.cam.elevation = -17
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = 1
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = 1
        while viewer.is_running():
            start = time.perf_counter()
            with viewer.lock():
                if d.time >= 2.0:
                    mujoco.mj_resetData(m, d)
                    mujoco.mj_forward(m, d)
                for _ in range(8):
                    probe.step()
                mujoco.mjv_initGeom(
                    viewer.user_scn.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.full(3, 0.023), d.subtree_com[probe.rider], np.eye(3).ravel(),
                    np.array([1.0, 0.75, 0.12, 1.0], dtype=np.float32),
                )
                viewer.user_scn.ngeom = 1
            viewer.sync()
            time.sleep(max(0, 8 * m.opt.timestep - (time.perf_counter() - start)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("stance", "step"), default="stance")
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds < 0.002:
        parser.error("--seconds must be finite and at least 0.002")
    probe = Probe(args.scenario)
    if args.view:
        view(probe)
    else:
        print(json.dumps(measure(probe, args.seconds), indent=2))


if __name__ == "__main__":
    main()
