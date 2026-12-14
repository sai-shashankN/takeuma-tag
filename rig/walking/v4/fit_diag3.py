"""Residual breakdown of the v4 shift fit (rider x/y free), stepping to full shift."""
import numpy as np, mujoco
import v4_rig
rig, q, u, _ = v4_rig.mounted(); cap_xy = rig.cap_points()[:, :2]; m, d = rig.m, rig.d
for shift in np.linspace(.1, 1., 10):
    q, u, cost = rig.fit(q, cap_xy, None, shift)
rig.place(q, q[rig.qadr]); d.qacc[:] = 0; mujoco.mj_inverse(m, d)
ctrl = q[rig.qadr] + d.qfrc_inverse[rig.dofs] / rig.kp
feet, caps, cop = rig.loads(); pts = rig.cap_points()
print("cost", round(cost, 2), "root wrench", np.round(d.qfrc_inverse[:6], 1), "feet", np.round(feet), "caps", np.round(caps))
print("com y", round(1000 * d.subtree_com[0, 1], 1), "caps y", np.round(1000 * pts[:, 1], 1))
for a in range(m.nu):
    lo, hi = rig.lo[a], rig.hi[a]; c = ctrl[a]; j = m.actuator_trnid[a, 0]
    jr = m.jnt_range[j]; qa = q[rig.qadr[a]]
    flag = ("CTRL" if not lo - 1e-3 <= c <= hi + 1e-3 else "") + (" JNT" if m.jnt_limited[j] and not jr[0] <= qa <= jr[1] else "")
    print(f"{m.actuator(a).name:22s} q {qa:6.3f} ctrl {c:6.3f} range [{lo:5.2f},{hi:5.2f}] torque {d.qfrc_inverse[rig.dofs[a]]:7.1f} kp {rig.kp[a]:5.0f} {flag}")
