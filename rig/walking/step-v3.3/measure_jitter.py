"""Torso/leg jitter of a v12 policy rollout: measure_jitter.py policy.zip distance_mm seed..."""
import sys, numpy as np, mujoco
from stable_baselines3 import PPO
from train_v12 import make_env
model = PPO.load(sys.argv[1], device="cpu"); env = make_env(); env.set_distance(float(sys.argv[2]))
for seed in map(int, sys.argv[3:]):
    obs, _ = env.reset(seed=seed); t = env.task; m, d = t.m, t.d
    legs = [j for j in range(m.njnt) if any(s in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "") for s in ("hip", "knee", "ankle"))]
    dofs = [m.jnt_dofadr[j] for j in legs]; prev = None; w, q, da, tilt = [], [], [], []; done = False
    while not done:
        a, _ = model.predict(obs, deterministic=True); obs, _, te, tr, info = env.step(a); done = te or tr
        w.append(np.linalg.norm(d.cvel[t.rig.body][:3])); q.append(np.sqrt(np.mean(d.qvel[dofs] ** 2)))
        tilt.append(np.degrees(np.arccos(np.clip(d.xmat[t.rig.body, 8], -1, 1))))
        if prev is not None: da.append(np.sqrt(np.mean((a - prev) ** 2)))
        prev = a
    sat = 0
    print(f"seed {seed}: torso |w| rms {np.sqrt(np.mean(np.square(w))):.2f} rad/s max {max(w):.2f}; leg qvel rms {np.mean(q):.2f} rad/s;"
          f" action change rms {np.mean(da):.3f}; tilt mean {np.mean(tilt):.1f} max {max(tilt):.1f} deg; ticks {len(w)}"
          f"; leg joints {len(legs)}", flush=True)
