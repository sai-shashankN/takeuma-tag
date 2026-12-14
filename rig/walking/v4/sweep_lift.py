import itertools, json, numpy as np, v4_lift as L
from v4_ref import Ref
f = Ref()
for shift_s, blend in itertools.product((1.2, 2.5), (20., 120.)):
    L.TIMING["shift"] = L.TIMING["back"] = shift_s; L.BLEND_N = blend
    plan = L.Plan(f)
    rows = L.rollout(plan)
    rep = L.report(rows, plan)
    i = np.argmax(rows[:, 4] < 5.)
    print(shift_s, blend, json.dumps({k: round(v, 2) for k, v in rep.items()}), "first unload t", round(rows[i, 0], 2), flush=True)
