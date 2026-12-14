"""Replay the warm start with the inherited hip-yaw assist masked."""

import argparse
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import torch
from rsl_rl.utils import resolve_class

import play
from env import M3_COMMAND_MIN, M3_COMMAND_SPAN, M3_EPISODE_STEPS, Rig, placement_offsets
from steering import load_steering_weights
from train import training_config


def mask_inherited_assist(steps, command, actions):
    masked = actions.clone()
    masked[:, 2] = 0.
    return placement_offsets(steps, command, masked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    baseline = json.loads(args.baseline.read_text())
    rig = Rig()
    device = torch.device("cpu")
    cfg = training_config(m4c=True)
    actor_cls, actor_cfg = resolve_class(cfg["actor"])
    actor = None
    report = {}
    with patch.object(play, "placement_offsets", mask_inherited_assist), torch.inference_mode():
        for direction, yaw in (("left", .1), ("right", -.1)):
            rows = []
            for seed in range(8):
                rng = torch.Generator().manual_seed(seed)
                q, v, speed = rig.reset_sample(rng, 1, device, noisy=True, m3=True)
                speed = M3_COMMAND_MIN + (seed * M3_COMMAND_SPAN + speed - M3_COMMAND_MIN) / 8
                world = play.CpuWorld(rig, q[0].numpy(), v[0].numpy(), speed[0], m3=True,
                                      yaw_command=yaw, push_seed=seed + 1000, m4c=True)
                if actor is None:
                    actor = actor_cls(world.obs(), cfg["obs_groups"], "actor", world.num_actions, **actor_cfg)
                    load_steering_weights(actor, model["actor_state_dict"])
                    actor.eval()
                frames = [world.frame()]
                while not world.cause and not world.floor_end and world.steps < M3_EPISODE_STEPS:
                    world.step(actor(world.obs()), frames)
                rows.append(dict(seed=seed, fall=bool(world.cause), **play.steering_metrics(world, frames)))
            on = baseline["fixed_yaw"][direction]["mean_yaw_rad_s"]
            off = mean(row["mean_yaw_rate_rad_s"] for row in rows)
            report[direction] = dict(command_rad_s=yaw, on_mean_yaw_rad_s=on, off_mean_yaw_rad_s=off,
                                     delta_off_minus_on_rad_s=off - on,
                                     off_falls=sum(row["fall"] for row in rows), rows=rows)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for side, group in report.items():
        print(side, {key: value for key, value in group.items() if key != "rows"})


if __name__ == "__main__":
    main()
