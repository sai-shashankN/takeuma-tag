"""v4 scripted lift reference: kinematic IK pose table plus force-target feedforward.

Poses come from a smooth kinematic solve (caps pinned at their sphere centres, shoes seated on their pegs, CoM moved
over the left cap, then the right cap raised). Feedforward torques come from a static force balance with explicit
contact-force targets. The shoe-peg contact and the rigid hand-pole grip close a stiff loop, so torques computed
from contact penetration would be hypersensitive to sub-millimetre pose changes.
"""
import numpy as np
import mujoco

from v4_rig import mounted

SIDES = ("left", "right")


class Ref:
    def __init__(self, mount=None, *, model_path=None):
        if mount is None:
            self.rig, self.q0, self.u0, _ = mounted()
        else:                                   # reuse a saved mount fit (q0, u0)
            from v4_rig import V4Rig
            import review_v4
            self.rig = V4Rig(model_path)
            self.rig.m.opt.ls_iterations = review_v4.LS_ITERATIONS
            self.q0, self.u0 = np.array(mount[0]), np.array(mount[1])
        m = self.m = self.rig.m
        self.d = mujoco.MjData(m)
        # copy with the right cap-floor pair disabled (negative margin), for single-stance linearizations
        import review_v4
        self.m_single = mujoco.MjModel.from_xml_path(str(review_v4.MODEL if model_path is None else model_path))
        self.m_single.opt.ls_iterations = m.opt.ls_iterations
        right_tip = m.geom("right_tip").id
        for i in range(m.npair):
            if right_tip in (m.pair_geom1[i], m.pair_geom2[i]):
                self.m_single.pair_margin[i] = -1.
        self.tip = [m.geom(f"{s}_tip").id for s in SIDES]
        self.shoe = [m.geom(f"{s}_shoe").id for s in SIDES]
        self.peg = [m.geom(f"{s}_peg").id for s in SIDES]
        self.foot = [m.body(f"{s}_foot").id for s in SIDES]
        self.pole = [m.body(f"{s}_pole").id for s in SIDES]
        self.rider = m.body("rider").id
        self.r = float(m.geom_size[self.tip[0], 0])
        self.weight = float(m.body_subtreemass[self.rider] * 9.81)
        self.rider_weight = float(sum(m.body_mass[b] for b in range(1, m.nbody)
                                      if b not in self.pole) * 9.81)
        self.act_dof = self.rig.dofs
        self.kp = self.rig.kp
        self.flim = m.actuator_forcerange[:, 1].copy()
        self._kin(self.q0)
        self.tip0 = self.d.geom_xpos[self.tip].copy()
        self.rel0 = [self._rel(i) for i in range(2)]
        self.up0 = self.d.xmat[self.rider].reshape(3, 3)[:, 2].copy()

    # ---------- kinematics ----------
    def _kin(self, q):
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def _rel(self, i):
        d = self.d
        R = d.geom_xmat[self.peg[i]].reshape(3, 3)
        S = d.geom_xmat[self.shoe[i]].reshape(3, 3)
        return R.T @ (d.geom_xpos[self.shoe[i]] - d.geom_xpos[self.peg[i]]), R.T @ S

    def _hard(self, h):
        d, out = self.d, []
        out.append(d.geom_xpos[self.tip[0]] - self.tip0[0])
        right = d.geom_xpos[self.tip[1]] - self.tip0[1]
        if h > 0.:                       # lifted: absolute clearance of the cap's lowest point above the floor
            right[2] = d.geom_xpos[self.tip[1], 2] - self.r - h
        out.append(right)
        for i in range(2):
            p, R = self._rel(i)
            p0, R0 = self.rel0[i]
            E = R0.T @ R
            out += [p - p0, .5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])]
        return np.concatenate(out)

    def _soft(self, q, com_xy, q_prev):
        d = self.d
        up = d.xmat[self.rider].reshape(3, 3)[:, 2]
        err = np.empty(self.m.nv)
        mujoco.mj_differentiatePos(self.m, err, 1., q_prev, q)
        return np.r_[(d.subtree_com[self.rider, :2] - com_xy) / .0005, (up - self.up0)[:2] / .01, err / .5]

    def ik(self, q, com_xy, h, iters=40):
        """Pose with caps pinned (right cap raised by h), shoes seated, CoM at com_xy, torso upright."""
        m, q_prev = self.m, q.copy()

        def res(pose):
            self._kin(pose)
            return np.r_[self._hard(h) / 1e-5, self._soft(pose, com_xy, q_prev)]

        for _ in range(iters):
            r = res(q)
            J = np.empty((len(r), m.nv))
            for i in range(m.nv):
                a, b = q.copy(), q.copy()
                st = np.zeros(m.nv)
                st[i] = 1e-6
                mujoco.mj_integratePos(m, a, st, 1.)
                mujoco.mj_integratePos(m, b, -st, 1.)
                J[:, i] = (res(a) - res(b)) / 2e-6
            dq = np.linalg.lstsq(J, -r, rcond=None)[0]
            dq *= min(1., .05 / max(1e-12, np.abs(dq).max()))
            mujoco.mj_integratePos(m, q, dq, 1.)
            if np.abs(dq).max() < 1e-9:
                break
        self._kin(q)
        return q, float(np.abs(self._hard(h)).max())

    def task_jac(self, q):
        """Jacobian of [CoM xy, left cap, right cap, left shoe seat (pos, rot), right shoe seat] w.r.t. qvel."""
        m = self.m

        def feat(pose):
            self._kin(pose)
            return np.r_[self.d.subtree_com[self.rider, :2], self._hard(0.)]

        J = np.empty((20, m.nv))
        for i in range(m.nv):
            a, b = q.copy(), q.copy()
            st = np.zeros(m.nv)
            st[i] = 1e-6
            mujoco.mj_integratePos(m, a, st, 1.)
            mujoco.mj_integratePos(m, b, -st, 1.)
            J[:, i] = (feat(a) - feat(b)) / 2e-6
        return J

    # ---------- statics ----------
    def _jac_point(self, body, point):
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, self.d, jp, jr, point, body)
        return jp, jr

    def statics(self, q, right_shoe_N, right_cap=True, *, rcond=None, effort_weights=None):
        """Torques and contact wrenches holding q still, with the right shoe pressing right_shoe_N on its peg."""
        m, d = self.m, self.d
        d.qpos[:], d.qvel[:] = q, 0.
        mujoco.mj_forward(m, d)
        need = d.qfrc_bias - d.qfrc_passive
        cols, names = [], []
        sel = np.zeros((m.nv, m.nu))
        sel[self.act_dof, np.arange(m.nu)] = 1.
        cols.append(sel); names.append(("tau", m.nu))
        for i in range(2):
            if i == 1 and not right_cap:
                continue
            pt = d.geom_xpos[self.tip[i]] - [0., 0., self.r]
            jp, _ = self._jac_point(self.pole[i], pt)
            cols.append(jp.T); names.append((f"cap{i}", 3))
        for i in range(2):
            R = d.geom_xmat[self.peg[i]].reshape(3, 3)
            pt = d.geom_xpos[self.shoe[i]] - R[:, 2] * m.geom_size[self.shoe[i], 2]
            jpf, jrf = self._jac_point(self.foot[i], pt)
            jpp, jrp = self._jac_point(self.pole[i], pt)
            # wrench of peg on shoe, expressed in the peg frame
            cols.append(np.hstack(((jpf - jpp).T @ R, (jrf - jrp).T @ R))); names.append((f"shoe{i}", 6))
        A = np.hstack(cols)
        n = A.shape[1]
        # soft targets
        tgt, w = np.zeros(n), np.ones(n)
        off = 0
        for name, k in names:
            if name == "tau":
                w[off:off + k] = 1. / self.flim
                if effort_weights is not None:
                    w[off:off + k] *= effort_weights
            elif name.startswith("cap"):
                w[off:off + 2] = 1. / 50.
                w[off + 2] = 1e-4
            else:
                side = int(name[-1])
                fn = right_shoe_N if side == 1 else 573. - right_shoe_N
                tgt[off + 2], w[off + 2] = fn, 1. / 5.
                w[off:off + 2] = 1. / 50.
                w[off + 3:off + 6] = 1. / 5.
            off += k
        # min ||W(x - tgt)||  s.t.  A x = need
        if rcond is None:
            Wi = np.diag(1. / w ** 2)
            x = tgt + Wi @ A.T @ np.linalg.solve(A @ Wi @ A.T, need - A @ tgt)
        else:
            # Single-support moving references can require a wrench a point force
            # cannot supply. Return the bounded-rank least-squares fit and its residual.
            correction = np.linalg.lstsq(A / w, need - A @ tgt, rcond=rcond)[0]
            x = tgt + correction / w
        out, off = {}, 0
        for name, k in names:
            out[name] = x[off:off + k]
            off += k
        out["residual"] = float(np.abs(A @ x - need).max())
        return out

    def ctrl(self, q, tau):
        return np.clip(q[self.rig.qadr] + tau / self.kp, self.rig.lo, self.rig.hi)
