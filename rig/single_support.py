"""Single-support LQR gain for the moments the right tip is off the floor (decision 12).

Finding (JOURNAL.md, "decision 11"): an over-shift of 0.04 rad with no lift at all takes the right tip
off the floor for 0.5 s with the right shoe still seated, but the rider's lean grows from 4 to 21 degrees
during it and the rider falls when the tip slams back. The double-support LQR and its knots cannot balance on
one stilt. Here a gain is designed *in* single support:

1. record that no-lift run (push 0.04) at every control tick;
2. at recorded single-support ticks (right tip < 5 N and above its resting height), finite-difference the
   12 ms dynamics along the real substeps (tick_dynamics) and check that the contact set is the single-support
   one (left tip touching, right tip not);
3. solve the LQR with the standing weights, a yaw-rate penalty, and a sway term on the centre of mass relative
   to the LEFT tip (the only support), and check the closed-loop eigenvalues at the other single-support ticks;
4. save the gain; pole_lift.py switches to it while single support is confirmed (`--ss-gain`).

    python rig/single_support.py --push 0.04 --at 8.35 8.40 8.45
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from continuous_train import read, write
from pole_lift import FOLDER, PoleLift
from standing_lqr import HOLD, weights
from tvlqr_lift import tick_dynamics


class Tape(PoleLift):
    def __init__(self, *a, window=(7.9, 9.2), **kw):
        super().__init__(*a, **kw)
        self.window, self.tape = window, []

    def targets(self, policy=None):
        super().targets(policy)
        d = self.data
        if self.window[0] <= d.time <= self.window[1]:
            _, tips, _ = self.loads()
            self.tape.append(dict(time=d.time, qpos=d.qpos.copy(), qvel=d.qvel.copy(), ctrl=d.ctrl.copy(),
                                  warm=d.qacc_warmstart.copy(), right=tips[1], left=tips[0],
                                  right_z=float(d.geom_xpos[self.tips[1], 2])))


def touching(m, d, geom):
    return any(geom in (c.geom1, c.geom2) for c in d.contact[:d.ncon])


def cost(rig, qpos, design, yaw, sway):
    m = rig.model
    nv = m.nv
    q = weights(m, design["tilt_weight"])
    for dof in (5, 27, 33):  # rider yaw and both pole twists: rate penalty
        q[nv + dof, nv + dof] += yaw
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    mujoco.mj_forward(m, d)
    jac_com, jac_tip = np.zeros((3, nv)), np.zeros((3, nv))
    mujoco.mj_jacSubtreeCom(m, d, jac_com, 0)  # whole rig, poles included
    mujoco.mj_jacGeom(m, d, jac_tip, None, rig.tips[0])
    for row in (0, 1):  # centre of mass over the left tip, both horizontal directions
        c = np.zeros(2 * nv)
        c[:nv] = (jac_com - jac_tip)[row]
        q += sway * np.outer(c, c)
    return q


def dare(a, b, q, r, iterations=200000):
    p = q.copy()
    for i in range(iterations):
        k = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
        new = q + a.T @ p @ (a - b @ k)
        new = .5 * (new + new.T)
        if np.max(np.abs(new - p)) < 1e-9 * max(1., np.max(np.abs(p))):
            return k, i
        p = new
    return k, iterations


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--controller", type=Path, default=FOLDER.parent / "standing-lqr-grip3" / "lqr-controller.json")
    parser.add_argument("--schedule", type=Path, default=FOLDER.parent / "weight-transfer" / "schedule-left-grip3-fine.json")
    parser.add_argument("--push", type=float, default=.04)
    parser.add_argument("--push-rise", type=float, default=.25)
    parser.add_argument("--at", type=float, nargs="+", default=[8.35, 8.40, 8.45])
    parser.add_argument("--yaw", type=float, default=100.)
    parser.add_argument("--sway", type=float, nargs="+", default=[0., 1e4, 1e6])
    args = parser.parse_args()
    design, meta = read(args.controller), read(args.schedule)
    rig = Tape(design, meta["knots"], clearance=0., push=args.push, push_rise=args.push_rise, wait=.8)
    rig.run(None, 9.2)
    m, nv = rig.model, rig.model.nv
    rest = min(r["right_z"] for r in rig.tape if r["time"] < 8.)
    single = [r for r in rig.tape if r["right"] < 5. and r["right_z"] > rest]
    print(f"recorded {len(rig.tape)} ticks; single support {len(single)} ticks "
          f"({single[0]['time']:.3f} .. {single[-1]['time']:.3f} s)" if single else "no single support", flush=True)
    scratch = mujoco.MjData(m)
    checks = single[::max(1, len(single) // 8)]
    dyn = []
    for r in checks:
        scratch.qpos[:], scratch.qvel[:] = r["qpos"], r["qvel"]
        mujoco.mj_forward(m, scratch)
        ok = touching(m, scratch, rig.tips[0]) and not touching(m, scratch, rig.tips[1])
        clear = 1000 * (r["right_z"] - rest)
        dyn.append((r["time"], tick_dynamics(m, scratch, r["qpos"], r["qvel"], r["ctrl"], r["warm"], r["time"])))
        print(f"  check {r['time']:.3f} s: single-support contact set {ok}, right tip {clear:.1f} mm above rest", flush=True)
    r_mat = np.eye(m.nu) * design["effort_weight"]
    for at in args.at:
        r0 = min(rig.tape, key=lambda r: abs(r["time"] - at))
        a, b = tick_dynamics(m, scratch, r0["qpos"], r0["qvel"], r0["ctrl"], r0["warm"], r0["time"])
        open_loop = float(np.abs(np.linalg.eigvals(a)).max())
        for sway in args.sway:
            k, its = dare(a, b, cost(rig, r0["qpos"], design, args.yaw, sway), r_mat)
            eig = [float(np.abs(np.linalg.eigvals(aa - bb @ k)).max()) for _, (aa, bb) in dyn]
            print(f"at {r0['time']:.3f} s sway {sway:g}: open loop {open_loop:.3f}, riccati {its} its, max |K| "
                  f"{np.abs(k).max():.1f}; closed-loop max |eig| at checks " + " ".join(f"{e:.3f}" for e in eig), flush=True)
            write(FOLDER / f"ss-gain-{r0['time']:.2f}-sway{sway:g}.json", {
                "controller": str(args.controller).replace("\\", "/"), "push": args.push, "time": r0["time"],
                "yaw_rate_weight": args.yaw, "sway_weight": sway, "check_times": [t for t, _ in dyn],
                "check_max_eig": [round(e, 4) for e in eig], "gain": np.c_[k, np.zeros((m.nu, 2))].tolist()})


if __name__ == "__main__":
    main()
