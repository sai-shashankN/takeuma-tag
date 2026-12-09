"""Minimum-kinetic-energy sway direction that shifts the CoM sideways while (to first order) the shoes stay put
on their blocks, palms stay on the grips and the caps neither slide nor lift. 2026-12-07."""
import numpy as np, mujoco
from seed_run import contact_residual


def sway_direction(rig, per_metre=.01, eps=1e-6, pole_weight=1e3):
    m = rig.model; s = mujoco.MjData(m)
    def jac(f):
        b = np.atleast_1d(f(rig.q0)); J = np.zeros((len(b), m.nv))
        for i in range(m.nv):
            q = rig.q0.copy(); st = np.zeros(m.nv); st[i] = eps; mujoco.mj_integratePos(m, q, st, 1.)
            J[:, i] = (np.atleast_1d(f(q)) - b) / eps
        return J
    def comy(q):
        s.qpos[:] = q; mujoco.mj_kinematics(m, s); mujoco.mj_comPos(m, s); return s.subtree_com[0, 1]
    J = jac(lambda q: contact_residual(rig, s, q)); Jc = jac(comy)
    _, S, Vt = np.linalg.svd(J); rank = int((S > S[0] * 1e-9).sum()); N = Vt[rank:].T
    s.qpos[:] = rig.q0; mujoco.mj_forward(m, s)
    M = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, s, M)
    W = np.eye(m.nv); W[22:, 22:] *= pole_weight   # poles moving is expensive (they are light, so KE alone favours swinging them)
    M = M + W
    A = N.T @ M @ N; g = (Jc @ N).ravel()
    z = np.linalg.solve(A, g); z /= g @ z
    return N @ z * per_metre


def sway_poses(rig, offsets, weights=None, iters=30, eps=1e-6):
    """Nonlinear IK: for each sideways CoM offset (m), the pose nearest q0 (weighted) with every contact held exactly
    (shoes on blocks, palms on grips, caps fixed). Returns (offsets, qpos table, CoM y achieved, contact error)."""
    m = rig.model; s = mujoco.MjData(m)
    if weights is None:
        weights = np.ones(m.nv); weights[:6] = 66.; weights[22:] = 1e3; weights[[11, 12, 13, 19, 20, 21]] = 10.
    Winv = np.diag(1. / weights)
    base_c = contact_residual(rig, s, rig.q0)
    def com(q):
        s.qpos[:] = q; mujoco.mj_kinematics(m, s); mujoco.mj_comPos(m, s); return s.subtree_com[0].copy()
    c0 = com(rig.q0)
    def f(q, a):   # contacts, CoM y target, keep CoM x (fore-aft) at its standing value
        c = com(q); return np.r_[contact_residual(rig, s, q) - base_c, c[1] - c0[1] - a, c[0] - c0[0]]
    table, ach, err = [], [], []
    q = rig.q0.copy()
    for a in offsets:
        q = rig.q0.copy() if abs(a) < 1e-12 else q
        for _ in range(iters):
            r0 = f(q, a); J = np.zeros((len(r0), m.nv))
            for i in range(m.nv):
                qq = q.copy(); st = np.zeros(m.nv); st[i] = eps; mujoco.mj_integratePos(m, qq, st, 1.); J[:, i] = (f(qq, a) - r0) / eps
            # minimise weighted step while solving J dq = -r (and pull gently back toward q0 in the null space)
            back = np.zeros(m.nv); mujoco.mj_differentiatePos(m, back, 1., q, rig.q0)
            JW = J @ Winv; step = Winv @ J.T @ np.linalg.solve(JW @ J.T + 1e-10 * np.eye(len(r0)), -r0 - J @ back) + back
            mujoco.mj_integratePos(m, q, step, 1.)
            if np.abs(r0).max() < 1e-7: break
        table.append(q.copy()); r = f(q, a); ach.append(com(q)[1] - c0[1]); err.append(np.abs(r[:-2]).max())
    return np.asarray(offsets), np.asarray(table), np.asarray(ach), np.asarray(err)
