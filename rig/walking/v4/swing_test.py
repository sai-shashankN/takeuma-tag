import numpy as np, v4_env as E
for ms in (.9, .97, .99):
    E.MIN_SHIFT = ms
    for st in (1, 2):
        env = E.V4LiftEnv(stage=st, evaluation=True); res = []
        for seed in range(9000, 9024):
            env.reset(seed=seed); done = False
            while not done:
                _, _, te, tr, info = env.step(np.zeros(env.m.nu)); done = te or tr
            res.append((info["success"], info["fell"], info["land_err_mm"], info["in_band_s"], info["max_yaw_deg"]))
        print("min_shift", ms, "stage", st, f"{sum(r[0] for r in res)}/24 falls {sum(r[1] for r in res)} land med {np.median([r[2] for r in res]):.0f} band {np.mean([r[3] for r in res]):.2f} yaw {np.mean([r[4] for r in res]):.1f}", flush=True)
