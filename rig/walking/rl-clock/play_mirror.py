"""Replay a mirror checkpoint in CPU MuJoCo at the three fixed gate commands."""

import argparse
import json
import math
from pathlib import Path

import torch

import env_mirror as env
import play
from mirror import Reflection
from train_mirror import FULL_UPDATES, SMOKE_UPDATES, mirror_config


class MirrorWorld(play.CpuWorld):
    def __init__(self, rig, *args, **kwargs):
        super().__init__(rig, *args, **kwargs)
        self.num_actions = rig.model.nu + env.M4C_PLACEMENT_ACTIONS
        self.observe = env.Observation(rig, "cpu")
        self.steering = torch.zeros((1, env.M4C_PLACEMENT_ACTIONS))
        ctrl = torch.as_tensor(rig.ctrl0)
        self.ctrl0 = (.5 * (ctrl + Reflection(rig, "cpu").servo(ctrl))).numpy()

    def obs(self):
        obs = super().obs()
        obs["policy"] = torch.cat((obs["policy"], self.steering), dim=1)
        return obs

    def servo_targets(self, action):
        r = self.rig
        self.steering = action[:, r.model.nu:]
        pitch, yaw = env.mirror_turn_offsets(
            torch.tensor([self.steps]), self.yaw_command,
            torch.as_tensor(self.loads[None] / r.weight, dtype=torch.float32), self.steering)
        targets = self.ctrl0 + env.ACTION_SCALE * action[0, :r.model.nu].numpy()
        targets[r.hip_pitch] += pitch[0].numpy()
        targets[r.hip_yaw] += yaw[0].numpy()
        return targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--name", default="m4c-mirror")
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    info = saved.get("infos") or {}
    if info.get("mirror_augmentation") is not True:
        parser.error("checkpoint must record mirror_augmentation=true")
    if info.get("completed_updates", 0) < SMOKE_UPDATES + FULL_UPDATES:
        parser.error("the fixed-command yaw gate requires the checkpoint after the GPU smoke and full training")
    del saved

    torch.set_num_threads(1)
    with torch.inference_mode():
        play.replay(args.checkpoint, args.name, m4c=True, m4c_gate=True, world_type=MirrorWorld,
                    config=mirror_config, caption_for_turn=lambda row: f"mirror-aug: {play.turn_caption(row)}")

    path = env.HERE / "runs" / args.name / "replay.json"
    print(json.dumps(write_gate(path)))


def write_gate(path):
    report = json.loads(path.read_text())
    groups = report["fixed_yaw"]
    for group in groups.values():
        runs = [row for row in report["runs"]
                if math.isclose(row["yaw_command_rad_s"], group["command_rad_s"], abs_tol=1e-7)]
        group["speed_pass_seeds"] = sum(.2 <= row["mean_speed_mps"] <= .6 for row in runs)
        group["clearance_pass_seeds"] = sum((row["mean_mid_swing_clearance_m"] or 0.) >= .05 for row in runs)
        group["passed"] &= group["speed_pass_seeds"] == group["clearance_pass_seeds"] == group["seeds"]
    left = groups["left"]["mean_yaw_rad_s"]
    right = groups["right"]["mean_yaw_rad_s"]
    ratio = abs(left / right) if right else None
    report["mirror_gate"] = dict(left_to_right_yaw_ratio=ratio,
                                 passed=all(row["passed"] for row in groups.values())
                                 and ratio is not None and ratio <= 1.5)
    path.write_text(json.dumps(report, indent=2) + "\n")
    return report["mirror_gate"]


if __name__ == "__main__":
    main()
