"""Start at shift knot s~0.875 (both caps), then track the s=1 / lift knots with single-stance gains."""
import numpy as np, mujoco, v4_lift as L
from v4_ref import Ref
f = Ref(); plan = L.Plan(f); m = f.m; rig = f.rig
start = plan.shift[-2]
for tgt_name, tgt in (("shift[-1]", plan.shift[-1]), ("lift[1]", plan.lift[1])):
    d = mujoco.MjData(m); d.qpos[:], d.ctrl[:] = start["q"], start["u"]; mujoco.mj_forward(m, d); rig.d = d
    K = plan.gain(("t", tgt_name), tgt, single=True); err = np.empty(m.nv)
    for tick in range(100):
        mujoco.mj_differentiatePos(m, err, 1., tgt["q"], d.qpos)
        d.ctrl[:] = np.clip(tgt["u"] - np.clip(K @ np.r_[err, d.qvel], -.3, .3), rig.lo, rig.hi)
        for _ in range(6): mujoco.mj_step(m, d)
        if tick % 12 == 0 or tick == 99:
            sh, caps, _ = rig.loads()
            print(f"{tgt_name} t {d.time:.2f} shoe {sh.round()} cap {caps.round()} clear {1000*(d.geom_xpos[f.tip[1],2]-f.r):6.1f} root {np.round(1000*err[:3],1)}")
