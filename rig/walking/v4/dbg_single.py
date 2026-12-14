"""Hold a single-stance lift knot: no feedback vs LQR. Which joints run away?"""
import numpy as np, mujoco, v4_lift as L
from v4_ref import Ref
f = Ref(); plan = L.Plan(f); m = f.m; rig = f.rig
k = plan.lift[2]
for clip in (0., .3):
    d = mujoco.MjData(m); d.qpos[:], d.ctrl[:] = k["q"], k["u"]; mujoco.mj_forward(m, d); rig.d = d
    K = L.lqr_gain(f, k); err = np.empty(m.nv)
    for tick in range(120):
        mujoco.mj_differentiatePos(m, err, 1., k["q"], d.qpos)
        fb = np.clip(K @ np.r_[err, d.qvel], -clip, clip)
        d.ctrl[:] = np.clip(k["u"] - fb, rig.lo, rig.hi)
        for _ in range(6): mujoco.mj_step(m, d)
        if tick in (2, 5, 10, 20, 40, 80, 119):
            sh, caps, _ = rig.loads()
            big = np.argsort(-np.abs(err[6:]))[:3]
            jn = [m.joint(int(np.searchsorted(m.jnt_dofadr, i + 6, side='right') - 1)).name for i in big]
            print(f"clip {clip} t {d.time:.2f} shoe {sh.round()} cap {caps.round()} clear {1000*(d.geom_xpos[f.tip[1],2]-f.r):6.1f} root {np.round(1000*err[:3],1)} worst {list(zip(jn, np.round(err[6:][big],3)))} fb-sat {int((np.abs(fb)>=clip-1e-9).sum()) if clip else 0}")
