import numpy as np, mujoco, v4_lift as L
from v4_ref import Ref
f = Ref(); plan = L.Plan(f)
import sys
for jw in (1.5, 15., 60.):
    def g(ref, knot, jw=jw):
        m, d = ref.m, mujoco.MjData(ref.m); d.qpos[:], d.ctrl[:] = knot["q"], knot["u"]; mujoco.mj_forward(m, d)
        nv, nu = m.nv, m.nu; A, B = np.empty((2*nv, 2*nv)), np.empty((2*nv, nu))
        mujoco.mjd_transitionFD(m, d, 1e-6, True, A, B, None, None)
        Z = np.vstack((np.hstack((A, B)), np.hstack((np.zeros((nu, 2*nv)), np.eye(nu)))))
        Z = np.linalg.matrix_power(Z, 6); A, B = Z[:2*nv, :2*nv], Z[:2*nv, 2*nv:]
        print("  open-loop spectral radius", round(max(abs(np.linalg.eigvals(A))), 4))
        Q = np.diag(np.r_[[150,150,350,100,100,45], np.full(nv-6, jw), [10,10,10,2,2,1], np.full(nv-6, .04)]); R = np.eye(nu)*.4; P = Q.copy()
        for _ in range(5000):
            K = np.linalg.solve(R + B.T@P@B, B.T@P@A); Pn = Q + A.T@P@(A-B@K)
            if np.max(np.abs(Pn-P)) < 1e-7*max(1, np.max(np.abs(P))): break
            P = (Pn+Pn.T)/2
        K = np.linalg.solve(R + B.T@P@B, B.T@P@A)
        print("  closed-loop spectral radius", round(max(abs(np.linalg.eigvals(A-B@K))), 4), "max |K|", round(np.abs(K).max(), 2))
        return K
    print("joint weight", jw)
    plan.lqr.clear(); L.lqr_gain = g
    rows = L.rollout(plan)
    print(" ", L.report(rows, plan))
