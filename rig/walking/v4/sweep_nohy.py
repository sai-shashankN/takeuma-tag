"""Zero-residual test on v4.1: hip yaw removed from LQR feedback (rows and/or columns zeroed) on a given cache."""
import sys, pickle, numpy as np
import review_v4 as RV, os
if os.environ.get("V41_MODEL"): RV.MODEL = RV.RIG / os.environ["V41_MODEL"]
import v4_env as E
from pathlib import Path
src, mode = sys.argv[1], sys.argv[2]
c = pickle.load(open(src, "rb"))
f = E.Ref(mount=(c["q0"], c["u0"])); m = f.m; nv = m.nv
rows = [m.actuator(s + "_hip_yaw").id for s in ("left", "right")]
dofs = [m.jnt_dofadr[m.joint(s + "_hip_yaw").id] for s in ("left", "right")]
cols = dofs + [nv + d for d in dofs]
for k, K in c["gains"].items():
    K = K.copy()
    if "r" in mode: K[rows, :] = 0.
    if "c" in mode: K[:, cols] = 0.
    c["gains"][k] = K
E.CACHE = Path(f"cache-nohy-{mode}-{Path(src).stem}.pkl")
pickle.dump(c, open(E.CACHE, "wb"))
for st in (0, 1, 2):
    env = E.V4LiftEnv(stage=st, evaluation=True); res = []
    for seed in range(9000, 9012):
        o, _ = env.reset(seed=seed); done = False
        while not done:
            o, r, te, tr, info = env.step(np.zeros(env.action_space.shape)); done = te or tr
        res.append(info)
    print(f"{Path(src).stem} {mode} stage {st}: succ {sum(i['success'] for i in res)}/12 falls {sum(i['fell'] for i in res)} "
          f"band {np.mean([i['in_band_s'] for i in res]):.2f} yaw {np.mean([i['max_yaw_deg'] for i in res]):.1f} "
          f"land {np.median([i['land_err_mm'] for i in res]):.0f}mm capR {np.median([i['end_capR'] for i in res]):.0f}", flush=True)
