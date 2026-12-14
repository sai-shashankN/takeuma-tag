import sys, numpy as np
from stable_baselines3 import PPO
from v4_env import V4LiftEnv
stage = int(sys.argv[2]); model = PPO.load(sys.argv[1], device="cpu") if sys.argv[1] != "zero" else None
env = V4LiftEnv(stage=stage, evaluation=True); res = []
for seed in range(9000, 9036):
    obs, _ = env.reset(seed=seed); done = False
    while not done:
        a = model.predict(obs, deterministic=True)[0] if model else np.zeros(env.m.nu)
        obs, r, te, tr, info = env.step(a); done = te or tr
    res.append((info["success"], info["fell"], info["land_err_mm"], info["max_yaw_deg"], round(env.t, 2), env.phase))
ok = sum(r[0] for r in res); falls = sum(r[1] for r in res)
print(sys.argv[1], "stage", stage, f"{ok}/36 falls {falls} land mm median {np.median([r[2] for r in res]):.0f} yaw {np.mean([r[3] for r in res]):.1f}")
print(" sample:", res[:6])
