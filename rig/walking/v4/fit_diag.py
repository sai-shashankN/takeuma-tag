"""Which fit-residual terms block the weight shift on v4."""
import numpy as np, mujoco
import review_v4 as R
rig = R.ReviewRig(); rig.m.opt.ls_iterations = R.LS_ITERATIONS
seed = rig.seed_pose(); rig.place(seed, seed[rig.qadr])
q, u, _ = rig.fit(seed, rig.cap_points()[:, :2]); cap_xy = rig.cap_points()[:, :2]
names = ["balance6", "feet2", "com2", "capxy4", "cop2", "tilt", "leggap", "ctrl", "pose"]
for shift in (.3, .5):
    q2, u2, cost = rig.fit(q, cap_xy, None, shift)
    # recompute residual pieces
    m, d = rig.m, rig.d
    qj = q2[rig.qadr]; rig.place(q2, qj); d.qacc[:] = 0; mujoco.mj_inverse(m, d)
    ctrl = qj + d.qfrc_inverse[rig.dofs] / rig.kp
    feet, caps, cop = rig.loads(); pts = rig.cap_points()
    sup = ((1 + shift) * pts[0, :2] + (1 - shift) * pts[1, :2]) / 2
    print(f"shift {shift} cost {cost:.2f} balance {np.round(d.qfrc_inverse[:6],1)} feet {np.round(feet,1)} caps {np.round(caps,1)}")
    print("  com err mm", np.round(1000*(d.subtree_com[0,:2]-sup),1), "cap xy err mm", np.round(1000*(pts[:,:2]-cap_xy).ravel(),1),
          "cop mm", np.round(1000*cop,1), "tilt deg", np.round(np.degrees(rig.seat_tilt()).ravel(),2))
    over = ctrl - np.clip(ctrl, rig.lo, rig.hi)
    for a in np.nonzero(np.abs(over) > 1e-4)[0]:
        print("   ctrl limit", m.actuator(a).name, round(float(over[a]), 3))
    print("  leg gaps mm", np.round(1000*np.array(rig.leg_gaps()),1))
