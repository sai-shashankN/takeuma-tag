import itertools, numpy as np, v4_lift as L, v4_env as E
for d0 in (0., .005):
    E.DELTA0 = d0
    for st in (0, 1):
        env = E.V4LiftEnv(stage=st, evaluation=True); res = []
        for seed in range(9000, 9012):
            env.reset(seed=seed); done = False
            while not done:
                _, _, te, tr, info = env.step(np.zeros(env.m.nu)); done = te or tr
            res.append((info["success"], info["fell"], env.s_lift, info["end_capR"], info["land_err_mm"], info["in_band_s"]))
        r = np.array(res, dtype=float)
        print("delta0", d0, "stage", st, f"{int(r[:,0].sum())}/12 falls {int(r[:,1].sum())} s_lift med {np.nanmedian(r[:,2]):.3f} end capR {np.median(r[:,3]):.0f} land {np.median(r[:,4]):.0f} band {r[:,5].mean():.2f}", flush=True)
