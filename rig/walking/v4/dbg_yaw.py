import numpy as np, mujoco, v4_lift as L
from v4_ref import Ref
f = Ref(); plan = L.Plan(f); m = f.m; rig = f.rig; k = plan.lift[-1]
for clip in (0., .15):
    d = mujoco.MjData(m); d.qpos[:], d.ctrl[:] = k["q"], k["u"]; mujoco.mj_forward(m, d); rig.d = d
    K = plan.gain(("y",), k, single=True); err = np.empty(m.nv); out = []
    for tick in range(125):
        mujoco.mj_differentiatePos(m, err, 1., k["q"], d.qpos)
        d.ctrl[:] = np.clip(k["u"] - np.clip(K @ np.r_[err, d.qvel], -clip, clip), rig.lo, rig.hi)
        for _ in range(6): mujoco.mj_step(m, d)
        if tick % 25 == 24:
            sh, caps, _ = rig.loads()
            out.append(f"t{d.time:.1f} yaw {np.degrees(err[5]):5.1f} root {np.round(1000*err[:3]).astype(int)} capR {caps[1]:.0f} shoeR {sh[1]:.0f} clear {1000*(d.geom_xpos[f.tip[1],2]-f.r):.1f}")
    print("clip", clip, " | ".join(out))
