"""Run the v4 scripted lift once at 60 iterations, 2 ms, and print the contact trace."""
import sys
import numpy as np
from review_v4 import ReviewRig, lift_knots, rollout, LS_ITERATIONS
rig = ReviewRig(); rig.m.opt.ls_iterations = LS_ITERATIONS
seed = rig.seed_pose(); rig.place(seed, seed[rig.qadr])
q, u, cost = rig.fit(seed, rig.cap_points()[:, :2])
knots, fits = lift_knots(rig, q, u)
rows, _ = rollout(rig, knots, 60, .002, True)
print("t  shoeL shoeR capL capR clearR(mm) tilt")
for r in rows[::8]:
    print(" ".join(f"{v:7.2f}" for v in (r[0], r[1], r[2], r[3], r[4], r[5], r[-2])))
print("end", rows[-1][0])
