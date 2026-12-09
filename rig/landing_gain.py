"""Landing-only LQR gain for the pole replant (decision 5, step 3).

After touchdown the closed loop under the scheduled double-support gain had an unstable yaw rocking mode (both
poles twisting with rider yaw, period ~0.4 s, |lambda| up to 1.23 per 12 ms tick). This re-linearizes at the
recorded `settled` state of a lift on the grip rig, adds a penalty on rider yaw rate and pole twist rates, feeds
pole velocities back (the standing controller zeroes them), and checks the closed-loop eigenvalues of each
candidate at several recorded post-touchdown states before any of them is run.

    python rig/landing_gain.py --yaw 0 10 100 1000
"""

import argparse
from pathlib import Path

import numpy as np

from continuous_train import read, write
from pole_lift import FOLDER
from standing_lqr import FOLDER as LQR_FOLDER, gain_at
from tvlqr_lift import Recorder, tick_dynamics
from weight_transfer import FOLDER as SHIFT_FOLDER

import mujoco


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--controller", type=Path, default=LQR_FOLDER.parent / "standing-lqr-grip" / "lqr-controller.json")
    parser.add_argument("--schedule", type=Path, default=SHIFT_FOLDER / "schedule-left-grip-fine.json")
    parser.add_argument("--yaw", type=float, nargs="+", default=[0., 10., 100., 1000.])
    parser.add_argument("--at", type=float, default=0., help="linearize this many s after the settled event")
    args = parser.parse_args()
    design, meta = read(args.controller), read(args.schedule)
    kw = dict(clearance=.01, push=.02, extra=.02, release=.9, hold_after=.25, grip_follow=False, palm_latch=True)
    rig = Recorder(design, meta["knots"], after=2., **kw)
    rig.run(None, 9.6)
    m, nv = rig.model, rig.model.nv
    contact, settled = rig.events["contact"], rig.events["settled"]
    pick = lambda t: min(rig.tape, key=lambda r: abs(r[0] - t))
    _, q0, _, u0, _ = pick(settled + args.at)
    checks = [pick(contact + off) for off in (.05, .15, .3, .45)]
    scratch = mujoco.MjData(m)
    dyn = [tick_dynamics(m, scratch, q, v, u, w, t) for t, q, v, u, w in checks]
    sched = None
    print(f"linearized at {settled + args.at:.3f} s (settled {settled}); checks at contact +0.05/0.15/0.30/0.45 s")
    for yaw in args.yaw:
        gain = gain_at(rig, q0, u0, design["effort_weight"], design["tilt_weight"], design["integral_weight"], None,
                       False, meta["lateral_weight"], 0., 0., meta["com_sway_weight"], 0., yaw)[0]
        eig = [float(np.abs(np.linalg.eigvals(a - b @ gain[:, :2 * nv])).max()) for a, b in dyn]
        print(f"yaw-rate weight {yaw:>7g}: max |gain| {np.abs(gain).max():7.1f}; closed-loop max |eig| at checks "
              + " ".join(f"{e:.3f}" for e in eig), flush=True)
        write(FOLDER / f"landing-gain-yaw{yaw:g}.json", {
            "controller": str(args.controller).replace("\\", "/"), "schedule": str(args.schedule).replace("\\", "/"),
            "linearized_at_s": round(settled + args.at, 3), "yaw_rate_weight": yaw, "pole_velocity_feedback": True,
            "check_max_eig": [round(e, 4) for e in eig], "qpos": q0.tolist(), "ctrl": u0.tolist(), "gain": gain.tolist()})


if __name__ == "__main__":
    main()
