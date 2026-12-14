import sys, numpy as np
from stable_baselines3 import PPO
from v4_env import V4LiftEnv
model = PPO.load(sys.argv[1], device="cpu") if sys.argv[1] != "zero" else None
env = V4LiftEnv(stage=1, evaluation=True); f = env.f; d = env.d
for seed in (9000, 9003):
    obs, _ = env.reset(seed=seed); done = False; k = 0
    while not done:
        a = model.predict(obs, deterministic=True)[0] if model else np.zeros(env.m.nu)
        obs, r, te, tr, info = env.step(a); done = te or tr; k += 1
        if env.phase in ("lift", "lower") and k % 6 == 0:
            capR = 1000 * (d.geom_xpos[f.tip[1]] - np.r_[f.tip0[1, :2], f.r])
            capL = 1000 * (d.geom_xpos[f.tip[0], :2] - f.tip0[0, :2])
            print(seed, env.phase, round(env.t, 2), "yaw", round(np.degrees(env.yaw() - env.yaw0), 1), "capR dxyz", np.round(capR).astype(int),
                  "capL dxy", np.round(capL).astype(int), "caps", np.round(env.caps).astype(int), "shoeR", round(env.shoes[1]))
