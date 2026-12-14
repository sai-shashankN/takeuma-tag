import sys, numpy as np
from collections import Counter
from stable_baselines3 import PPO
from v4_env import V4LiftEnv
model = PPO.load(sys.argv[1], device="cpu") if sys.argv[1] != "zero" else None
env = V4LiftEnv(stage=int(sys.argv[2]), evaluation=True); ph = Counter(); info_s = []
for seed in range(9000, 9012):
    obs, _ = env.reset(seed=seed); done = False; yaw_lift = None
    while not done:
        a = model.predict(obs, deterministic=True)[0] if model else np.zeros(env.m.nu)
        obs, r, te, tr, info = env.step(a); done = te or tr
        if env.phase == "lift" and yaw_lift is None: yaw_lift = round(np.degrees(env.yaw() - env.yaw0), 1)
    ph[env.phase] += 1
    info_s.append((round(env.t, 2), env.phase, yaw_lift, round(np.degrees(env.yaw() - env.yaw0), 1), round(env.s, 3), info["gate"]))
print(sys.argv[1][-20:], "fall/end phases", dict(ph)); print(info_s[:6])
