import numpy as np, v4_lift as L
from v4_ref import Ref
plan = L.Plan(Ref())
for clip in (.3,):
    rows = L.rollout(plan, clip=clip)
    print("clip", clip, "survived", round(rows[-1, 0], 2))
    for r in rows[(rows[:, 0] > 1.0) & (rows[:, 0] < 1.75)][::4]:
        print(f"  t {r[0]:5.2f} shoe {r[1]:5.0f}/{r[2]:5.0f} cap {r[3]:5.0f}/{r[4]:5.0f} clear {r[5]:6.1f} tilt {r[6]:4.1f} rooterr {r[7]:5.1f}")
