import sys, time, numpy as np
from stable_baselines3 import PPO
from v4_env import V4LiftEnv
model = PPO.load(sys.argv[1], device="cpu") if sys.argv[1] != "zero" else None
for stage in map(int, sys.argv[2:]):
    env = V4LiftEnv(stage=stage, evaluation=True); res = []; t0 = time.time(); steps = 0
    for seed in range(9000, 9024):
        obs, _ = env.reset(seed=seed); done = False
        while not done:
            a = model.predict(obs, deterministic=True)[0] if model else np.zeros(env.m.nu)
            obs, r, te, tr, info = env.step(a); done = te or tr; steps += 1
        res.append((info["success"], info["fell"], info["land_err_mm"], info["touch_err_mm"], info["in_band_s"], info["max_yaw_deg"]))
    r = np.array(res, dtype=float)
    print(sys.argv[1][-22:], "stage", stage, f"{int(r[:,0].sum())}/24 falls {int(r[:,1].sum())} land med {np.median(r[:,2]):.0f} touch med {np.median(r[:,3]):.0f} band {r[:,4].mean():.2f} yaw {r[:,5].mean():.1f} | {steps/(time.time()-t0):.0f} steps/s", flush=True)
