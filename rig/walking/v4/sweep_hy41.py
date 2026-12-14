"""Zero-residual sweep on v4.1: single-stance right cap xy weight + hip yaw (pos, vel, effort) weights in all stances."""
import sys, numpy as np
import v4_lift as L, v4_env as E
from pathlib import Path
capw, hyq, hyv, hyr = map(float, sys.argv[1:5])
src = open(L.__file__, encoding="utf-8").read()
code = src.replace("    R = np.eye(nu) * .4\n",
 "    if not right_contact:\n"
 "        Jc = ref.task_jac(knot['q'])[5:7]\n"
 "        Q[:nv,:nv] += CAPW * Jc.T @ Jc; Q[nv:,nv:] += .02 * CAPW * Jc.T @ Jc\n"
 "    R = np.eye(nu) * .4\n"
 "    for s in ('left','right'):\n"
 "        a = m.jnt_dofadr[m.joint(s+'_hip_yaw').id]; Q[a,a] = max(Q[a,a], HYQ); Q[nv+a,nv+a] = max(Q[nv+a,nv+a], HYV)\n"
 "        R[m.actuator(s+'_hip_yaw').id]*= HYR\n", 1)
exec(compile(code, L.__file__, "exec"), L.__dict__)
L.CAPW, L.HYQ, L.HYV, L.HYR = capw, hyq, hyv, hyr
tag = "-".join(f"{x:g}" for x in (capw, hyq, hyv, hyr))
E.CACHE = Path(__file__).parent / f"cache-hy-{tag}.pkl"
E.build_cache()
for st in (0, 1, 2):
    env = E.V4LiftEnv(stage=st, evaluation=True); res = []
    for seed in range(9000, 9012):
        o, _ = env.reset(seed=seed); done = False
        while not done:
            o, r, te, tr, info = env.step(np.zeros(env.action_space.shape)); done = te or tr
        res.append(info)
    print(f"{tag} stage {st}: succ {sum(i['success'] for i in res)}/12 falls {sum(i['fell'] for i in res)} "
          f"band {np.mean([i['in_band_s'] for i in res]):.2f} yaw {np.mean([i['max_yaw_deg'] for i in res]):.1f} "
          f"land {np.median([i['land_err_mm'] for i in res]):.0f}mm capR {np.median([i['end_capR'] for i in res]):.0f}", flush=True)
