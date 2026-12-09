"""Cache gains re-linearized at double-support samples on an iLQR plan."""

import argparse
from itertools import groupby
from pathlib import Path
import pickle

import mujoco
import numpy as np

from continuous_train import read, write
from manifest import digest
from standing_lqr import HOLD, augment
from single_support import dare
from tvlqr_lift import cost, tick_dynamics
from weight_transfer import ScheduledShift


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=12)
    args = parser.parse_args()
    if args.out.exists() or args.stride < 1:
        parser.error("Use a new output path and a positive stride")
    design, schedule = read(args.controller), read(args.schedule)
    with args.plan.open("rb") as stream:
        plan = pickle.load(stream)
    rig = ScheduledShift(design, .125, schedule["knots"])
    m, d = rig.model, rig.data
    scratch = mujoco.MjData(m)
    dt = HOLD * m.opt.timestep
    warm = np.zeros(m.nv)
    integral = design["integral_weight"]
    effort = np.full(m.nu, design["effort_weight"], dtype=float)
    if design.get("arm_effort_weight") is not None:
        for i in range(m.nu):
            if any(part in m.actuator(i).name for part in ("shoulder", "elbow")):
                effort[i] = design["arm_effort_weight"]
    double = []
    for k, ((q, v, _), u) in enumerate(zip(plan["xs"], plan["us"])):
        d.qpos[:], d.qvel[:], d.ctrl[:], d.qacc_warmstart[:], d.time = q, v, u, warm, plan["start"] + k * dt
        mujoco.mj_forward(m, d)
        double.append(min(rig.loads()[1]) > 30.)
    gains = {}
    for supported, group in groupby(range(plan["ticks"]), double.__getitem__):
        segment = list(group)
        if not supported:
            continue
        samples = segment[::args.stride]
        local = {}
        for k in samples:
            q, v, _ = plan["xs"][k]
            a, b = tick_dynamics(m, scratch, q, v, plan["us"][k], warm, plan["start"] + k * dt)
            qmat = cost(rig, q, design, schedule["lateral_weight"], schedule["com_sway_weight"])
            if integral > 0:
                a, b = augment(a, b, dt, m.nv)
                qmat = np.pad(qmat, ((0, 2), (0, 2)))
                qmat[-2:, -2:] = integral * np.eye(2)
            gain, _ = dare(a, b, qmat, np.diag(effort), iterations=1500)
            if design.get("ignore_pole_velocity"):
                gain[:, 2 * m.nv - 12:2 * m.nv] = 0.
            if np.isfinite(gain).all():
                local[k] = gain.tolist()
        if local:
            for k in segment:
                gains[k] = local[min(local, key=lambda sample: abs(sample - k))]
        print(f"Double support {segment[0]}–{segment[-1]}: {len(local)} gain samples", flush=True)
    write(args.out, {"plan_sha256": digest(args.plan), "controller_sha256": digest(args.controller),
                     "schedule_sha256": digest(args.schedule), "gains": gains})


if __name__ == "__main__":
    main()
