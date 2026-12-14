"""Retry the v4 weight shift with the sole-tilt penalty loosened 10x (poles may roll in a parallelogram)."""
import numpy as np, mujoco
import review_v4 as R, v4_rig
rig = v4_rig.V4Rig(); rig.m.opt.ls_iterations = R.LS_ITERATIONS
seed = rig.seed_pose(); rig.place(seed, seed[rig.qadr])
q, u, _ = rig.fit(seed, rig.cap_points()[:, :2]); cap_xy = rig.cap_points()[:, :2]
orig = rig.seat_tilt; rig.seat_tilt = lambda: orig() / 10.
for shift in (.2, .4, .6, .8, 1.):
    q, u, cost = rig.fit(q, cap_xy, None, shift)
    m, d = rig.m, rig.d; rig.place(q, q[rig.qadr]); d.qacc[:] = 0; mujoco.mj_inverse(m, d)
    feet, caps, cop = rig.loads(); pts = rig.cap_points()
    sup = ((1 + shift) * pts[0, :2] + (1 - shift) * pts[1, :2]) / 2
    print(f"shift {shift} cost {cost:.2f} feet {np.round(feet)} caps {np.round(caps)} com err mm {np.round(1000*(d.subtree_com[0,:2]-sup),1)}"
          f" capxy err {np.round(1000*(pts[:,:2]-cap_xy).ravel(),1)} tilt deg {np.round(np.degrees(orig()).ravel(),1)} gaps {np.round(1000*min(rig.leg_gaps()))}", flush=True)
