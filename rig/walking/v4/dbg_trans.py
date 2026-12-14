import numpy as np, mujoco, v4_lift as L
from v4_ref import Ref
f = Ref(); plan = L.Plan(f); m = f.m; rig = f.rig
d = mujoco.MjData(m); d.qpos[:], d.ctrl[:] = f.q0, f.u0; mujoco.mj_forward(m, d); rig.d = d
err = np.empty(m.nv); rc = 1e3
for tick in range(int(1.32 / L.TICK)):
    t = tick * L.TICK
    q, qd, u, key, knot = plan.at(t)
    sw = rc < L.SINGLE_N and knot["right_cap"]
    if sw: knot = plan.lift[1]; key = (id(plan.lift), 1)
    K = plan.gain(key, knot)
    mujoco.mj_differentiatePos(m, err, 1., q, d.qpos)
    fb = np.clip(K @ np.r_[err, d.qvel - qd], -.3, .3)
    d.ctrl[:] = np.clip(u - fb, rig.lo, rig.hi)
    for _ in range(6): mujoco.mj_step(m, d)
    sh, caps, _ = rig.loads(); rc = caps[1]
    if t > 1.1:
        top = np.argsort(-np.abs(fb))[:4]
        print(f"t {t:.3f} sw {int(sw)} key {key[1]} cap {caps.round()} shoe {sh.round()} clear {1000*(d.geom_xpos[f.tip[1],2]-f.r):5.1f} fb", [(m.actuator(a).name, round(float(fb[a]),3)) for a in top],
              "qerr max", round(float(np.abs(err[6:]).max()),3), "qd max", round(float(np.abs(qd).max()),3))
