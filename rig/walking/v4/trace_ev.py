import sys, numpy as np, v4_lift as L
from v4_ref import Ref
L.SHIFT_RATE = float(sys.argv[1]); clip = float(sys.argv[2])
plan = L.Plan(Ref()); rows, ev = L.rollout_event(plan, clip=clip, min_shift=.9)
print(ev)
for t in np.arange(1.6, rows[-1, 0], .1):
    r = rows[np.argmin(np.abs(rows[:, 0] - t))]
    print(f"ph {int(r[8])} t {r[0]:5.2f} shoe {r[1]:4.0f}/{r[2]:4.0f} cap {r[3]:4.0f}/{r[4]:4.0f} clear {r[5]:6.1f} tilt {r[6]:4.1f} rooterr {r[7]:5.1f}")
