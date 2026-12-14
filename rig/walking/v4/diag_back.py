"""How does a policy fail on the shift back? Phase, yaw, cap positions at replant and at the fall."""
import sys, numpy as np
from stable_baselines3 import PPO
from v4_env import V4LiftEnv
model = PPO.load(sys.argv[1], device="cpu"); env = V4LiftEnv(stage=2, evaluation=True)
for seed in range(9000, 9006):
    obs, _ = env.reset(seed=seed); done = False; rep = None; f = env.f; d = env.d
    while not done:
        ph = env.phase
        obs, r, te, tr, info = env.step(model.predict(obs, deterministic=True)[0]); done = te or tr
        if ph == "lower" and env.phase == "back":
            rep = (round(env.t, 2), round(np.degrees(env.yaw() - env.yaw0), 1),
                   np.round(1000 * (d.geom_xpos[f.tip] [:, :2] - f.tip0[:, :2]), 0).tolist(), np.round(env.caps))
    print(seed, "replant(t,yaw,capdxy mm,caps)", rep, "| end t", round(env.t, 2), env.phase, "fell", info["fell"],
          "yaw", round(np.degrees(env.yaw() - env.yaw0), 1), "caps", np.round(env.caps), "rooterr mm", np.round(1000 * env.err[:3]))
