"""Zero-residual sweep of single-stance yaw LQR weights on v4.1 (hip yaw joints)."""
import sys, numpy as np
import v4_lift as L, v4_env as E
orig = L.lqr_gain
def patched(ref, knot, right_contact=True):
    if right_contact:
        return orig(ref, knot, right_contact)
    # rebuild with yaw weight: wrap Q via temporary TASK hook
    return orig(ref, knot, right_contact)
yw, yv, hy = map(float, sys.argv[1:4])
src = open(L.__file__, encoding="utf-8").read()
# patch inside the single-stance block: set root yaw weights and hip-yaw weights
import types
code = src.replace("    R = np.eye(nu) * .4\n",
 "    if not right_contact:\n        Q[5,5], Q[nv+5,nv+5] = YW, YV\n"
 "        for s in ('left','right'):\n            a = m.jnt_dofadr[m.joint(s+'_hip_yaw').id]; Q[a,a] = HY\n"
 "    R = np.eye(nu) * .4\n", 1)
exec(compile(code, L.__file__, "exec"), L.__dict__)
L.YW, L.YV, L.HY = yw, yv, hy
E.build_cache()
for st in (0, 1):
    env = E.V4LiftEnv(stage=st, evaluation=True); res = []
    for seed in range(9000, 9012):
        o, _ = env.reset(seed=seed); done = False
        while not done:
            o, r, te, tr, info = env.step(np.zeros(env.action_space.shape)); done = te or tr
        res.append(info)
    print(f"yaw {yw}/{yv} hipyaw {hy} stage {st}: succ {sum(i['success'] for i in res)}/12 falls {sum(i['fell'] for i in res)} "
          f"band {np.mean([i['in_band_s'] for i in res]):.2f} yaw {np.mean([i['max_yaw_deg'] for i in res]):.1f} "
          f"land {np.median([i['land_err_mm'] for i in res]):.0f}mm capR {np.median([i['end_capR'] for i in res]):.0f}", flush=True)
