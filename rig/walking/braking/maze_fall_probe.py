"""Run the usual maze test and also keep every rider's pose, speed and commands, to study falls.

run:    python maze_fall_probe.py run <maze_chase_eval options> [--walker-noise | --walker-smooth]     (writes tracks.npz next to eval.json)
        --walker-noise plays with the walker's training noise on its joint targets instead of its mean action
        --walker-smooth plays the average of its clamped noisy joint targets (no randomness, no training)
report: python maze_fall_probe.py report NAME [NAME ...]
"""
from functools import partial
import json
import sys

import numpy as np

import maze_chase_eval as ev
from brake_nav import WalkerWorld, run_path, smooth_joints

BANDS = (0, 3, 6, 10, 20, 1e9)


def run():
    name = sys.argv[sys.argv.index("--name") + 1]
    original = ev.dodge_metrics

    def keep(pose, measured, commanded, active, *, centres, distance, edges):
        out = run_path(name)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "tracks.npz", pose=pose, measured=measured, commanded=commanded, active=active)
        return original(pose, measured, commanded, active, centres=centres, distance=distance, edges=edges)

    ev.dodge_metrics = keep
    noise, smooth = ("--walker-noise" in sys.argv), ("--walker-smooth" in sys.argv)
    sys.argv = [a for a in sys.argv if a not in ("--walker-noise", "--walker-smooth")]
    if noise or smooth:
        make = WalkerWorld.__init__

        def changed(self, *args, **kwargs):
            make(self, *args, **kwargs)
            if noise:
                self.actor.forward = partial(self.actor.forward, stochastic_output=True)
            else:
                smooth_joints(self.actor, self.env.rig.model.nu)

        WalkerWorld.__init__ = changed
    source = open(ev.__file__).read().split('if __name__ == "__main__":\n')[1]   # the test's own options
    exec("if True:\n" + source, vars(ev))


def report(name):
    out = run_path(name)
    games = json.loads((out / "eval.json").read_text())["games"]
    d = np.load(out / "tracks.npz")
    active = d["active"]
    gap = np.linalg.norm(d["pose"][:, 0, :, :2] - d["pose"][:, 1, :, :2], axis=-1)   # straight line, metres
    cmd = d["commanded"][:, 0]                                                    # cycle, game, (v, w)
    last = active.sum(0) - 1
    who = np.arange(active.shape[1])
    fell = np.array([g["outcome"] == "runner_fell" for g in games])
    final = np.zeros_like(active)
    final[last[fell], who[fell]] = True
    v, w = cmd[..., 0], np.abs(cmd[..., 1])
    dw = np.abs(np.diff(cmd[..., 1], axis=0, prepend=cmd[:1, :, 1]))
    minutes = active.sum() * .8 / 60
    print(f"\n{name}: {fell.sum()} runner falls in {len(games)} games, {fell.sum() / minutes:.4f} per minute")

    def table(title, value, edges):
        print(f"  {title}")
        for lo, hi in zip(edges[:-1], edges[1:]):
            here = active & (value >= lo) & (value < hi)
            falls, mins = (here & final).sum(), here.sum() * .8 / 60
            if mins:
                print(f"    {lo:>5g} to {hi:<6g} time {100 * mins / minutes:5.1f}%  falls {falls:3d}  per minute {falls / mins:.4f}")

    table("chaser distance (m)", gap, BANDS)
    table("commanded speed (m/s)", v, (-9, .3, .6, .9, 1.2, 9))
    table("commanded turn rate (rad/s)", w, (0, .1, .25, .4, .55, 9))
    table("change in turn command from the last decision (rad/s)", dw, (0, .1, .3, .6, 9))
    table("speed x turn rate", v * w, (-9, .1, .2, .35, .5, 9))
    p = .25 * (20 + 12 * d["measured"][:, 0, :, 0] ** 2 + 40 * np.abs(d["measured"][:, 0].prod(-1)))
    print("  private fall cost at the falls: mean %.1f, 90th percentile %.1f" % (p[final].mean(), np.percentile(p[final], 90)))


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    run() if mode == "run" else [report(n) for n in sys.argv[1:]]
