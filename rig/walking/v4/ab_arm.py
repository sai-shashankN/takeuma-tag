import numpy as np, v4_env as E
for ca in (True,):
    E.COMPLIANT_ARM = ca
    for st in (0, 1):
        env = E.V4LiftEnv(stage=st, evaluation=True); res = []
        for seed in range(9000, 9012):
            env.reset(seed=seed); done = False
            while not done:
                _, _, te, tr, info = env.step(np.zeros(env.m.nu)); done = te or tr
            res.append((info["success"], info["fell"], info["end_capR"], info["land_err_mm"], info["in_band_s"], info["max_yaw_deg"]))
        r = np.array(res, dtype=float)
        print("compliant", ca, "stage", st, f"{int(r[:,0].sum())}/12 falls {int(r[:,1].sum())} end capR {np.median(r[:,2]):.0f} land {np.median(r[:,3]):.0f} band {r[:,4].mean():.2f} yaw {r[:,5].mean():.1f}", flush=True)
