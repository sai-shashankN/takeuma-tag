import itertools, json, v4_lift as L
from v4_ref import Ref
f = Ref(); L.SHIFT_RATE = 2.2; L.TIMING["post"] = .2
for dt, ks, clip in itertools.product((.002, .004), (1., .5), (.15,)):
    L.LQR_DT = dt; L.SINGLE_K_SCALE = ks
    plan = L.Plan(f)
    log = []
    rows, ev = L.rollout_event(plan, clip=clip, min_shift=.9, log=log)
    rep = L.report(rows, plan)
    print(dt, ks, clip, json.dumps({k: round(v, 2) for k, v in {**rep, **ev}.items()}), "max yaw", max(abs(r[4]) for r in log), flush=True)
