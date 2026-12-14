import sys, numpy as np
from stable_baselines3 import PPO
from v4_env import V4LiftEnv
model = PPO.load(sys.argv[1], device="cpu"); env = V4LiftEnv(stage=1, evaluation=True); f = env.f; d = env.d
rows = []
for seed in range(9000, 9024):
    obs, _ = env.reset(seed=seed); done = False; td = None
    while not done:
        obs, r, te, tr, info = env.step(model.predict(obs, deterministic=True)[0]); done = te or tr
        if td is None and env.phase == "lower" and env.caps[1] >= 20.:
            yaw = env.yaw() - env.yaw0; c = d.geom_xpos[f.tip[0], :2]
            cz, sz = np.cos(yaw), np.sin(yaw); Rz = np.array([[cz, -sz], [sz, cz]])
            tgt_now = c + Rz @ (f.tip0[1, :2] - c)
            td = (1000 * env.landing_error(), 1000 * np.linalg.norm(d.geom_xpos[f.tip[1], :2] - tgt_now), np.degrees(env.psi), np.degrees(yaw))
    rows.append(td if td else (np.nan,) * 4)
r = np.array(rows)
print("touchdown err vs psi-target median", np.nanmedian(r[:, 0]).round(), "| vs yaw-at-touchdown target", np.nanmedian(r[:, 1]).round(),
      "| psi", np.nanmedian(np.abs(r[:, 2])).round(1), "yaw@td", np.nanmedian(np.abs(r[:, 3])).round(1), "| <30mm with yaw-td target:", int((r[:, 1] < 30).sum()), "/", len(r))
