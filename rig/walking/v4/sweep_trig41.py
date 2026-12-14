"""Zero-residual stage-1 test of lift-trigger settings on a cache."""
import sys, numpy as np
import v4_env as E
from pathlib import Path
E.CACHE = Path(sys.argv[1])
for spec in sys.argv[2:]:
    ms, d0 = map(float, spec.split(","))
    E.MIN_SHIFT, E.DELTA0 = ms, d0
    env = E.V4LiftEnv(stage=1, evaluation=True); res = []; slift = []
    for seed in range(9000, 9012):
        o, _ = env.reset(seed=seed); done = False
        while not done:
            o, r, te, tr, info = env.step(np.zeros(env.action_space.shape)); done = te or tr
        res.append(info); slift.append(env.s_lift if env.s_lift is not None else -1)
    print(f"{E.CACHE.stem} min_shift {ms} delta0 {d0}: succ {sum(i['success'] for i in res)}/12 falls {sum(i['fell'] for i in res)} "
          f"band {np.mean([i['in_band_s'] for i in res]):.2f} yaw {np.mean([i['max_yaw_deg'] for i in res]):.1f} "
          f"land {np.median([i['land_err_mm'] for i in res]):.0f}mm s_lift {np.mean(slift):.3f}", flush=True)
