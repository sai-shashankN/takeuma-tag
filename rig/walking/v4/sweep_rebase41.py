import sys, numpy as np
import v4_env as E
from pathlib import Path
E.CACHE = Path(sys.argv[1])
for rb in map(int, sys.argv[2:]):
    E.LIFT_REBASE = rb
    for st in (1,):
        env = E.V4LiftEnv(stage=st, evaluation=True); res = []
        for seed in range(9000, 9012):
            o, _ = env.reset(seed=seed); done = False
            while not done:
                o, r, te, tr, info = env.step(np.zeros(env.action_space.shape)); done = te or tr
            res.append(info)
        print(f"{E.CACHE.stem} rebase {rb} stage {st}: succ {sum(i['success'] for i in res)}/12 falls {sum(i['fell'] for i in res)} "
              f"band {np.mean([i['in_band_s'] for i in res]):.2f} yaw {np.mean([i['max_yaw_deg'] for i in res]):.1f} "
              f"land {np.median([i['land_err_mm'] for i in res]):.0f}mm capR {np.median([i['end_capR'] for i in res]):.0f}", flush=True)
