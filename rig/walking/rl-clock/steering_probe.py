"""Compare fixed leg-only steering inputs on the M3 checkpoint in native physics."""

import argparse
import functools
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from env import HERE, PERIOD_S, POLICY_DT, SWING_RATIO, Rig
from play import CpuWorld, publish, resolve_class, training_config

WARMUP_S = 2.
DURATION_S = 8.
SPEED_MPS = .35
SIDES = ("left", "right")
ARMS = {
    "length": ("hip_pitch", (-1., 1.), (.05, .10, .20), .80),
    "width": ("ankle_roll", (1., 1.), (.025, .05, .10), .30),
    "hip_roll": ("hip_roll", (1., 1.), (.06, .12, .24), None),
    "hip_yaw_swing": ("hip_yaw", (1., 1.), (.10, .20, .35), None),
    "hip_yaw_stance": ("hip_yaw", (-1., -1.), (.10, .20, .35), None),
    "hip_yaw_split": ("hip_yaw", (1., 1.), (.10, .20, .35), None),
    "length_yaw_split": ("hip_pitch", (-1., 1.), (.10, .20), .80),
}


class ProbeWorld(CpuWorld):
    def __init__(self, rig, q, v, *, yaw_command=0., m4b=False):
        super().__init__(rig, q, v, SPEED_MPS, yaw_command=yaw_command, m4b=m4b)
        self.landings = []

    def substep_metrics(self, t):
        n = len(self.catches)
        super().substep_metrics(t)
        if len(self.catches) != n:
            side = self.catches[-1]["side"]
            rot = self.data.xmat[self.rig.rider].reshape(3, 3)
            yaw = math.atan2(rot[1, 0], rot[0, 0])
            fore = np.array((math.cos(yaw), math.sin(yaw)))
            lateral = np.array((-fore[1], fore[0]))
            tips = self.data.geom_xpos[self.rig.tips, :2]
            gap = tips[side] - tips[1 - side]
            self.landings.append(dict(t=t, side=side, yaw=yaw, length=float(gap @ fore),
                                      width=float(gap @ lateral) * (1 - 2 * side)))


def probe_offset(rig, arm, amplitude, t):
    delta = np.zeros(rig.model.nu)
    if arm == "control" or t < WARMUP_S:
        return delta
    joint, signs, _, radius = ARMS[arm]
    angle = math.asin(amplitude / radius) if radius else amplitude
    phase = (t / PERIOD_S + np.array((0., .5))) % 1.
    swing = np.sin(np.pi * np.clip(phase / SWING_RATIO, 0., 1.)) ** 2
    stance = np.sin(np.pi * np.clip((phase - SWING_RATIO) / (1. - SWING_RATIO), 0., 1.)) ** 2
    pulse = swing
    if arm == "hip_yaw_stance":
        pulse = stance
    elif arm == "hip_yaw_split":
        pulse = swing - stance
    ids = [rig.model.actuator(f"{side}_{joint}").id for side in SIDES]
    delta[ids] = angle * pulse * signs
    if arm == "length_yaw_split":
        yaw_ids = [rig.model.actuator(f"{side}_hip_yaw").id for side in SIDES]
        delta[yaw_ids] = angle * (swing - stance)
    return delta


@functools.lru_cache(maxsize=1)
def checkpoint(path):
    torch.set_num_threads(1)
    return torch.load(path, weights_only=True, map_location="cpu")["actor_state_dict"]


@torch.inference_mode()
def run_case(path, arm, amplitude, seed, record=False):
    rig = Rig()
    rng = torch.Generator().manual_seed(seed)
    q, v, _ = rig.reset_sample(rng, 1, "cpu", m3=True)
    world = ProbeWorld(rig, q[0].numpy(), v[0].numpy())

    def m3_obs():
        obs = world.obs()
        obs["policy"] = obs["policy"][..., :-1]
        return obs

    config = training_config()
    actor_class, actor_cfg = resolve_class(config["actor"])
    actor = actor_class(m3_obs(), config["obs_groups"], "actor", rig.model.nu, **actor_cfg)
    actor.load_state_dict(checkpoint(path))
    actor.eval()
    frames = [world.frame()] if record else None
    while world.steps < round(DURATION_S / POLICY_DT) and not world.cause and not world.floor_end:
        t = world.steps * POLICY_DT
        world.step(actor(m3_obs()), frames, ctrl_offset=probe_offset(rig, arm, amplitude, t))
    landing = [row for row in world.landings if row["t"] >= WARMUP_S]
    valid = len(landing) >= 3
    turn, duration = None, None
    gaps = []
    for side in range(2):
        side_gaps = {}
        for field in ("length", "width"):
            values = [row[field] for row in landing if row["side"] == side]
            side_gaps[field] = mean(values) if values else None
        gaps.append(side_gaps)
    if valid:
        yaw = np.unwrap([row["yaw"] for row in landing])
        turn = float(yaw[-1] - yaw[0])
        duration = landing[-1]["t"] - landing[0]["t"]
    return dict(arm=arm, amplitude=amplitude, seed=seed, end_s=float(world.data.time),
                fall=world.cause, floor_end=world.floor_end, catches=len(landing),
                yaw_deg_per_step=math.degrees(turn) / (len(landing) - 1) if valid else None,
                yaw_rate_rad_s=turn / duration if valid else None,
                gaps_m=gaps, landings=landing), frames


def summarize(rows):
    fields = ("yaw_deg_per_step", "yaw_rate_rad_s")
    summary = []
    for arm, amplitude in dict.fromkeys((row["arm"], row["amplitude"]) for row in rows):
        group = [row for row in rows if (row["arm"], row["amplitude"]) == (arm, amplitude)]
        valid = [row for row in group if row["yaw_deg_per_step"] is not None]
        entry = dict(arm=arm, amplitude=amplitude, valid=len(valid), falls=sum(bool(row["fall"]) for row in group),
                     catches=mean(row["catches"] for row in group))
        for field in fields:
            entry[field] = mean(row[field] for row in valid) if valid else None
        for key in ("length", "width"):
            diffs = [row["gaps_m"][1][key] - row["gaps_m"][0][key] for row in valid
                     if all(side[key] is not None for side in row["gaps_m"])]
            entry[f"right_minus_left_{key}_cm"] = 100 * mean(diffs) if diffs else None
        summary.append(entry)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/m3-a/updates_1500.pt"))
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--name", default="m4b-capacity")
    parser.add_argument("--replay", nargs=2, metavar=("ARM", "AMPLITUDE"))
    args = parser.parse_args()
    if args.jobs < 1 or args.seeds < 1:
        parser.error("--jobs and --seeds must be positive")
    if not args.name or Path(args.name).name != args.name or args.name in (".", ".."):
        parser.error("--name must be one directory name")
    path = args.checkpoint.resolve()
    out = HERE / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    if args.replay:
        arm, amplitude = args.replay
        amplitude = float(amplitude)
        stored = json.loads((out / "probe.json").read_text())["runs"]
        matching = [r for r in stored if r["arm"] == arm and r["amplitude"] == amplitude
                    and r["yaw_deg_per_step"] is not None]
        if not matching:
            parser.error("no recorded case with that arm, amplitude and at least three catches")
        center = mean(row["yaw_deg_per_step"] for row in matching)
        matching.sort(key=lambda row: (row["fall"] != 0, -row["end_s"], abs(row["yaw_deg_per_step"] -
                      center)))
        row, trace = run_case(path, arm, amplitude, matching[0]["seed"], record=True)
        label = f"{args.name}-{arm}"
        caption = (f"Seed {row['seed']} turned {row['yaw_deg_per_step']:+.2f} degrees per catch "
                   f"with a fixed {arm.replace('_', ' ')} input over {row['catches']} catches.")
        publish(Rig(), out, label, trace, caption, frame_dt=trace[1]["t"], follow=True)
        return
    cases = [("control", 0.)] + [(arm, sign * value) for arm, (_, _, levels, _) in ARMS.items()
                                 for value in levels for sign in (-1, 1)]
    jobs = [(path, arm, value, seed) for arm, value in cases for seed in range(args.seeds)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_case, *job) for job in jobs]
        rows = [f.result()[0] for f in futures]
    summary = summarize(rows)
    (out / "probe.json").write_text(json.dumps(dict(summary=summary, runs=rows), indent=2) + "\n")
    for row in summary:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
