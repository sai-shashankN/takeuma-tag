import numpy as np
from v4_ref import Ref
f = Ref(); m = f.m
print("weight", round(f.weight), "rider", round(f.rider_weight), "cap r", f.r)
q = f.q0.copy(); f._kin(q)
com0 = f.d.subtree_com[f.rider, :2].copy(); capL = f.tip0[0, :2]
print("com0", np.round(com0*1000,1), "capL", np.round(capL*1000,1))
for s in [0, .25, .5, .75, 1.]:
    q, err = f.ik(q, com0 + s * (capL - com0), 0.)
    rs = 286.5 + s * (30 - 286.5)
    st = f.statics(q, rs)
    tau = st["tau"]; worst = np.argsort(-np.abs(tau) / f.flim)[:3]
    print(f"s {s:.2f} ik {err*1000:.3f}mm  capL {np.round(st['cap0'])} capR {np.round(st['cap1'])} shoeN {st['shoe0'][2]:.0f}/{st['shoe1'][2]:.0f}"
          f" res {st['residual']:.1e}  worst", [(m.actuator(a).name, round(float(tau[a]))) for a in worst])
for h in [.004, .008]:
    q, err = f.ik(q, capL, h)
    st = f.statics(q, 30., right_cap=False)
    tau = st["tau"]; worst = np.argsort(-np.abs(tau) / f.flim)[:3]
    print(f"h {h*1000:.0f}mm ik {err*1000:.3f}mm capL {np.round(st['cap0'])} shoeN {st['shoe0'][2]:.0f}/{st['shoe1'][2]:.0f} shoe1 M {np.round(st['shoe1'][3:],1)} res {st['residual']:.1e} worst",
          [(m.actuator(a).name, round(float(tau[a]))) for a in worst])
np.save("ref_test_q.npy", q)
