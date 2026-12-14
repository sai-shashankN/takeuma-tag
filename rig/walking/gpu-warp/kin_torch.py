"""Batched float64 forward kinematics and Jacobians in torch, matching C MuJoCo for free + hinge trees.

Everything takes q of shape (N, nq) on any torch device and returns world-frame quantities, so the batched IK and the
controller can work in double precision while the physics runs in Warp (float32).

    kin = Kin(mjm, device="cuda")
    st = kin.forward(q)                 # xpos/xmat/xipos/geom_xpos/geom_xmat/site_xpos/subtree_com (all bodies)
    J = kin.jac_point(st, body, p)      # (N, 3, nv) translational Jacobian of world point p fixed to body
    Jr = kin.jac_rot(st, body)          # (N, 3, nv) rotational Jacobian (world frame)
    Jc = kin.jac_com(st)                # (N, 3, nv) Jacobian of the whole-tree CoM (mj_jacSubtreeCom of body 1)
    q2 = kin.integrate(q, v, dt)        # mj_integratePos
    v = kin.difference(q1, q2, dt)      # mj_differentiatePos (v such that integrate(q1, v, dt) = q2)

Only joint types free and hinge are supported (the Takeuma rig uses nothing else); construction checks that.
"""

import mujoco
import numpy as np
import torch


# ------------------------------------------------------------------ quaternion / rotation helpers (w, x, y, z)
def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((aw*bw - ax*bx - ay*by - az*bz,
                        aw*bx + ax*bw + ay*bz - az*by,
                        aw*by - ax*bz + ay*bw + az*bx,
                        aw*bz + ax*by - ay*bx + az*bw), -1)


def quat_conj(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def quat_to_mat(q):
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack((
        1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y),
        2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x),
        2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)), -1).reshape(*q.shape[:-1], 3, 3)


def axis_angle_quat(axis, angle):
    """axis (..., 3) unit, angle (...) -> quaternion (..., 4)."""
    h = .5 * angle
    return torch.cat((torch.cos(h)[..., None], torch.sin(h)[..., None] * axis), -1)


def quat_exp(v):
    """Rotation vector (..., 3) -> quaternion, as mju_quatIntegrate uses (angle = |v|)."""
    angle = v.norm(dim=-1)
    small = angle < 1e-12
    axis = v / torch.where(small, torch.ones_like(angle), angle)[..., None]
    q = axis_angle_quat(axis, angle)
    unit = torch.cat((torch.ones_like(angle)[..., None], torch.zeros_like(v)), -1)
    return torch.where(small[..., None], unit, q)


def quat_log(q):
    """Unit quaternion -> rotation vector, shortest arc (as mju_quat2Vel with dt=1)."""
    q = q / q.norm(dim=-1, keepdim=True)
    w = q[..., 0]
    xyz = q[..., 1:]
    sin_half = xyz.norm(dim=-1)
    angle = 2. * torch.atan2(sin_half, w)
    angle = torch.where(angle > torch.pi, angle - 2. * torch.pi, angle)
    small = sin_half < 1e-12
    scale = torch.where(small, 2. * torch.ones_like(angle), angle / torch.where(small, torch.ones_like(sin_half), sin_half))
    return xyz * scale[..., None]


class Kin:
    def __init__(self, mjm: mujoco.MjModel, device="cuda", dtype=torch.float64):
        self.m = mjm
        self.device, self.dtype = device, dtype
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=dtype, device=device)
        ti = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.long, device=device)
        types = set(mjm.jnt_type.tolist())
        if not types <= {mujoco.mjtJoint.mjJNT_FREE, mujoco.mjtJoint.mjJNT_HINGE}:
            raise NotImplementedError("Kin supports free and hinge joints only")
        self.nq, self.nv, self.nbody = mjm.nq, mjm.nv, mjm.nbody
        self.parent = mjm.body_parentid.tolist()
        self.body_pos, self.body_quat = t(mjm.body_pos), t(mjm.body_quat)
        self.body_ipos, self.body_iquat = t(mjm.body_ipos), t(mjm.body_iquat)
        self.mass = t(mjm.body_mass)
        self.jnt = [list(range(mjm.body_jntadr[b], mjm.body_jntadr[b] + mjm.body_jntnum[b])) for b in range(mjm.nbody)]
        self.jnt_type = mjm.jnt_type.tolist()
        self.jnt_qadr, self.jnt_dadr = mjm.jnt_qposadr.tolist(), mjm.jnt_dofadr.tolist()
        self.jnt_axis, self.jnt_pos = t(mjm.jnt_axis), t(mjm.jnt_pos)
        self.qpos0 = t(mjm.qpos0)
        self.geom_body, self.geom_pos, self.geom_mat = ti(mjm.geom_bodyid), t(mjm.geom_pos), quat_to_mat(t(mjm.geom_quat))
        self.site_body, self.site_pos, self.site_mat = ti(mjm.site_bodyid), t(mjm.site_pos), quat_to_mat(t(mjm.site_quat))
        # ancestor mask: dof j moves body b iff dof's body is b or an ancestor of b
        anc = np.zeros((mjm.nbody, mjm.nv), bool)
        for b in range(mjm.nbody):
            a = b
            while a > 0:
                for j in self.jnt[a]:
                    n = 6 if self.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 1
                    anc[b, self.jnt_dadr[j]:self.jnt_dadr[j] + n] = True
                a = self.parent[a]
        self.anc = torch.as_tensor(anc, device=device)
        self.free_q = [self.jnt_qadr[j] for j in range(mjm.njnt) if self.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.free_d = [self.jnt_dadr[j] for j in range(mjm.njnt) if self.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        hq = [self.jnt_qadr[j] for j in range(mjm.njnt) if self.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        hd = [self.jnt_dadr[j] for j in range(mjm.njnt) if self.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self.hinge_q, self.hinge_d = ti(hq), ti(hd)
        self.total_mass = float(mjm.body_mass[1:].sum())
        mask = np.zeros(mjm.nv, bool)
        for da in self.free_d:
            mask[da:da + 3] = True
        self.free_lin_mask = torch.as_tensor(mask, device=device)
        self.unit_quat = torch.tensor([1., 0., 0., 0.], dtype=dtype, device=device)   # (no host copies in forward)

    # -------------------------------------------------------------- forward kinematics
    def forward(self, q):
        N = q.shape[0]
        I = torch.eye(3, dtype=self.dtype, device=self.device).expand(N, 3, 3)
        xpos = [torch.zeros(N, 3, dtype=self.dtype, device=self.device)]
        xquat = [self.unit_quat.expand(N, 4)]
        xmat = [I]
        # per dof: axis (world) and anchor (world) for the Jacobian
        dof_axis = q.new_zeros(N, self.nv, 3)
        dof_anchor = q.new_zeros(N, self.nv, 3)
        dof_free_lin = self.free_lin_mask
        for b in range(1, self.nbody):
            p = self.parent[b]
            pos = xpos[p] + (xmat[p] @ self.body_pos[b])
            quat = quat_mul(xquat[p], self.body_quat[b].expand(N, 4))
            for j in self.jnt[b]:
                qa, da = self.jnt_qadr[j], self.jnt_dadr[j]
                if self.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    pos = q[:, qa:qa + 3]
                    quat = q[:, qa + 3:qa + 7] / q[:, qa + 3:qa + 7].norm(dim=-1, keepdim=True)
                    R = quat_to_mat(quat)
                    for k in range(3):
                        dof_axis[:, da + k, k] = 1.
                        dof_axis[:, da + 3 + k] = R[:, :, k]
                        dof_anchor[:, da + 3 + k] = pos
                else:
                    R = quat_to_mat(quat)
                    anchor = pos + R @ self.jnt_pos[j]
                    axis = R @ self.jnt_axis[j]
                    dof_axis[:, da] = axis
                    dof_anchor[:, da] = anchor
                    quat = quat_mul(quat, axis_angle_quat(self.jnt_axis[j].expand(N, 3), q[:, qa] - self.qpos0[qa]))
                    pos = anchor - quat_to_mat(quat) @ self.jnt_pos[j]
            quat = quat / quat.norm(dim=-1, keepdim=True)
            xpos.append(pos)
            xquat.append(quat)
            xmat.append(quat_to_mat(quat))
        xpos, xquat, xmat = torch.stack(xpos, 1), torch.stack(xquat, 1), torch.stack(xmat, 1)
        xipos = xpos + (xmat @ self.body_ipos[None, :, :, None])[..., 0]
        gm = xmat[:, self.geom_body]
        geom_xpos = xpos[:, self.geom_body] + (gm @ self.geom_pos[None, :, :, None])[..., 0]
        geom_xmat = gm @ self.geom_mat[None]
        sm = xmat[:, self.site_body]
        site_xpos = xpos[:, self.site_body] + (sm @ self.site_pos[None, :, :, None])[..., 0]
        com = (self.mass[None, 1:, None] * xipos[:, 1:]).sum(1) / self.total_mass
        return dict(q=q, xpos=xpos, xquat=xquat, xmat=xmat, xipos=xipos, geom_xpos=geom_xpos, geom_xmat=geom_xmat,
                    site_xpos=site_xpos, com=com, dof_axis=dof_axis, dof_anchor=dof_anchor, dof_free_lin=dof_free_lin)

    # -------------------------------------------------------------- Jacobians (world-aligned, like mj_jac)
    def jac_point(self, st, body, p):
        """p (N, 3) world point rigidly attached to `body` (int). Returns (N, 3, nv)."""
        lin = torch.cross(st["dof_axis"], p[:, None, :] - st["dof_anchor"], dim=-1)
        lin = torch.where(st["dof_free_lin"][None, :, None], st["dof_axis"], lin)
        return (lin * self.anc[body][None, :, None]).transpose(1, 2)

    def jac_rot(self, st, body):
        rot = torch.where(st["dof_free_lin"][None, :, None], torch.zeros_like(st["dof_axis"]), st["dof_axis"])
        return (rot * self.anc[body][None, :, None]).transpose(1, 2)

    def jac_points_all(self, st, points):
        """points (N, nbody, 3), one per body -> (N, nbody, 3, nv)."""
        lin = torch.cross(st["dof_axis"][:, None], points[:, :, None, :] - st["dof_anchor"][:, None], dim=-1)
        lin = torch.where(st["dof_free_lin"][None, None, :, None], st["dof_axis"][:, None], lin)
        return (lin * self.anc[None, :, :, None]).transpose(2, 3)

    def jac_com(self, st):
        J = self.jac_points_all(st, st["xipos"])[:, 1:]                    # (N, nbody-1, 3, nv)
        return (self.mass[None, 1:, None, None] * J).sum(1) / self.total_mass

    def jac_geom(self, st, geom):
        return self.jac_point(st, int(self.m.geom_bodyid[geom]), st["geom_xpos"][:, geom])

    # -------------------------------------------------------------- configuration space
    def integrate(self, q, v, dt=1.):
        out = q.clone()
        out[:, self.hinge_q] = q[:, self.hinge_q] + dt * v[:, self.hinge_d]
        for qa, da in zip(self.free_q, self.free_d):
            out[:, qa:qa + 3] = q[:, qa:qa + 3] + dt * v[:, da:da + 3]
            quat = quat_mul(q[:, qa + 3:qa + 7], quat_exp(dt * v[:, da + 3:da + 6]))
            out[:, qa + 3:qa + 7] = quat / quat.norm(dim=-1, keepdim=True)
        return out

    def difference(self, q1, q2, dt=1.):
        v = q1.new_zeros(q1.shape[0], self.nv)
        v[:, self.hinge_d] = (q2[:, self.hinge_q] - q1[:, self.hinge_q]) / dt
        for qa, da in zip(self.free_q, self.free_d):
            v[:, da:da + 3] = (q2[:, qa:qa + 3] - q1[:, qa:qa + 3]) / dt
            n1 = q1[:, qa + 3:qa + 7] / q1[:, qa + 3:qa + 7].norm(dim=-1, keepdim=True)
            n2 = q2[:, qa + 3:qa + 7] / q2[:, qa + 3:qa + 7].norm(dim=-1, keepdim=True)
            v[:, da + 3:da + 6] = quat_log(quat_mul(quat_conj(n1), n2)) / dt
        return v


# ------------------------------------------------------------------ self-test against C MuJoCo
def _selftest(xml, n=64, seed=0):
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    kin = Kin(m, device="cuda")
    qs = []
    for _ in range(n):
        q = m.qpos0.copy()
        q[:3] = rng.normal(0, .3, 3)
        quat = rng.normal(size=4)
        q[3:7] = quat / np.linalg.norm(quat)
        lo, hi = m.jnt_range[1:].T
        q[7:] = rng.uniform(lo, hi)
        qs.append(q)
    qs = np.array(qs)
    Q = torch.as_tensor(qs, dtype=torch.float64, device="cuda")
    st = kin.forward(Q)
    Jc = kin.jac_com(st).cpu().numpy()
    err = {k: 0. for k in ("xpos", "xmat", "geom_xpos", "geom_xmat", "site_xpos", "com", "jac_point", "jac_rot",
                           "jac_com", "jac_geom", "integrate", "difference")}
    jp, jr = np.empty((3, m.nv)), np.empty((3, m.nv))
    for i, q in enumerate(qs):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        err["xpos"] = max(err["xpos"], np.abs(st["xpos"][i].cpu().numpy() - d.xpos).max())
        err["xmat"] = max(err["xmat"], np.abs(st["xmat"][i].cpu().numpy().reshape(-1, 9) - d.xmat).max())
        err["geom_xpos"] = max(err["geom_xpos"], np.abs(st["geom_xpos"][i].cpu().numpy() - d.geom_xpos).max())
        err["geom_xmat"] = max(err["geom_xmat"], np.abs(st["geom_xmat"][i].cpu().numpy().reshape(-1, 9) - d.geom_xmat).max())
        err["site_xpos"] = max(err["site_xpos"], np.abs(st["site_xpos"][i].cpu().numpy() - d.site_xpos).max())
        err["com"] = max(err["com"], np.abs(st["com"][i].cpu().numpy() - d.subtree_com[1]).max())
        for b in range(1, m.nbody):
            p = d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.array([.03, -.02, .05])
            mujoco.mj_jac(m, d, jp, jr, p, b)
            P = torch.as_tensor(p[None], dtype=torch.float64, device="cuda")
            sti = {k: (v[i:i + 1] if torch.is_tensor(v) and v.dim() and v.shape[0] == n else v) for k, v in st.items()}
            err["jac_point"] = max(err["jac_point"], np.abs(kin.jac_point(sti, b, P)[0].cpu().numpy() - jp).max())
            err["jac_rot"] = max(err["jac_rot"], np.abs(kin.jac_rot(sti, b)[0].cpu().numpy() - jr).max())
        mujoco.mj_jacSubtreeCom(m, d, jp, 1)
        err["jac_com"] = max(err["jac_com"], np.abs(Jc[i] - jp).max())
        g = m.geom("right_tip").id
        mujoco.mj_jacGeom(m, d, jp, None, g)
        sti = {k: (v[i:i + 1] if torch.is_tensor(v) and v.dim() and v.shape[0] == n else v) for k, v in st.items()}
        err["jac_geom"] = max(err["jac_geom"], np.abs(kin.jac_geom(sti, g)[0].cpu().numpy() - jp).max())
    V = rng.normal(0, .5, (n, m.nv))
    Q2 = kin.integrate(Q, torch.as_tensor(V, device="cuda"), .05).cpu().numpy()
    Vb = kin.difference(Q, torch.as_tensor(Q2, device="cuda"), .05).cpu().numpy()
    for i in range(n):
        q2 = qs[i].copy()
        mujoco.mj_integratePos(m, q2, V[i], .05)
        err["integrate"] = max(err["integrate"], np.abs(Q2[i] - q2).max())
        v = np.empty(m.nv)
        mujoco.mj_differentiatePos(m, v, .05, qs[i], q2)
        err["difference"] = max(err["difference"], np.abs(Vb[i] - v).max())
    return err


if __name__ == "__main__":
    import sys
    from pathlib import Path
    xml = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "takeuma_v4.2.xml"
    for k, v in _selftest(xml).items():
        print(f"{k:12s} max abs error {v:.2e}")
