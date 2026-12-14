"""Zero-residual sweep on v4.1: right cap xy weight (single stance) + right shoe seat weight (all stances); optional model."""
import sys, numpy as np
import review_v4 as R
if len(sys.argv) > 3: R.MODEL = R.RIG / sys.argv[3]
import v4_lift as L, v4_env as E
from pathlib import Path
capw, seatw = map(float, sys.argv[1:3])
src = open(L.__file__, encoding="utf-8").read()
code = src.replace("    R = np.eye(nu) * .4\n",
 "    Jt = ref.task_jac(knot['q']) if (CAPW or SEATW) else None\n"
 "    if not right_contact and CAPW:\n"
 "        Jc = Jt[5:7]; Q[:nv,:nv] += CAPW * Jc.T @ Jc; Q[nv:,nv:] += .02 * CAPW * Jc.T @ Jc\n"
 "    if SEATW:\n"
 "        Js = Jt[14:20]; Q[:nv,:nv] += SEATW * Js.T @ Js; Q[nv:,nv:] += .02 * SEATW * Js.T @ Js\n"
 "    R = np.eye(nu) * .4\n", 1)
exec(compile(code, L.__file__, "exec"), L.__dict__)
L.CAPW, L.SEATW = capw, seatw
tag = f"{capw:g}-{seatw:g}-{Path(R.MODEL).stem}"
E.CACHE = Path(__file__).parent / f"cache-seat-{tag}.pkl"
E.build_cache()
for st in (0, 1):
    env = E.V4LiftEnv(stage=st, evaluation=True); res = []
    for seed in range(9000, 9012):
        o, _ = env.reset(seed=seed); done = False
        while not done:
            o, r, te, tr, info = env.step(np.zeros(env.action_space.shape)); done = te or tr
        res.append(info)
    print(f"{tag} stage {st}: succ {sum(i['success'] for i in res)}/12 falls {sum(i['fell'] for i in res)} "
          f"band {np.mean([i['in_band_s'] for i in res]):.2f} yaw {np.mean([i['max_yaw_deg'] for i in res]):.1f} "
          f"land {np.median([i['land_err_mm'] for i in res]):.0f}mm capR {np.median([i['end_capR'] for i in res]):.0f}", flush=True)
