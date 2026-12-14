import itertools, numpy as np, v4_lift as L, v4_env as E
for lat, d0 in itertools.product(((150., 10.), (10., 1.)), (.006, .010)):
    L.SINGLE_LAT_W = lat; E.DELTA0 = d0; E.build_cache()
    for st in (0, 2):
        env = E.V4LiftEnv(stage=st, evaluation=True); res = []
        for seed in range(9000, 9012):
            env.reset(seed=seed); done = False
            while not done:
                _, _, te, tr, info = env.step(np.zeros(env.m.nu)); done = te or tr
            res.append((info["success"], info["fell"], info["gate"] is not None, info["end_capR"], info["land_err_mm"], info["in_band_s"]))
        r = np.array(res, dtype=float)
        print("lat", lat, "delta0", d0, "stage", st, f"{int(r[:,0].sum())}/12 falls {int(r[:,1].sum())} gated {int(r[:,2].sum())} end capR med {np.median(r[:,3]):.0f} land {np.median(r[:,4]):.0f} band {r[:,5].mean():.2f}", flush=True)
