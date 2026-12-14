"""Batched IK for the Takeuma event controller.

Matches Mink's [linear, angular] body-frame log residuals, task costs, damping,
hard cap and seat constraints, and ConfigurationLimit displacement bounds.
The velocity is unscaled; only the integrated configuration uses the 6 rad/s cap.
The normalized KKT solve regularizes the multiplier block and refines the result.
Inconsistent equalities, nonconverged active sets, and numerical failures hold q
and return zero velocity. Rank-deficient problems can differ from DAQP's
numerical rank and feasibility decisions.
"""

from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from kin_torch import Kin, quat_conj, quat_mul

TICK = 0.012
DAMPING = 3e-5
FEASIBILITY_TOL = 1e-8
EQUALITY_TOL = 1e-6   # the dual regularisation leaves ~1e-8..5e-8 on the equality rows
ACTIVE_SET_PASSES = 32
SOLVER = "warp"       # "warp" (default: one Warp thread per world, no host sync), "schur" or "lu" (torch);
                      # all three solve the same regularized KKT system with the same active-set rule


@dataclass(frozen=True)
class IKTargets:
    """World-frame targets, with every tensor on the solver device."""

    com_target: torch.Tensor       # (N, 3)
    torso_rotation: torch.Tensor   # (N, 3, 3)
    posture_q: torch.Tensor        # (N, nq)
    pole_rotations: torch.Tensor   # (N, 2, 3, 3), left then right
    cap_targets: torch.Tensor      # (N, 2, 3), left then right


def _skew(v):
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))


def _matrix_quat(r):
    # Use the largest quaternion component to avoid division near half turns.
    a, b, c, d, e, f, g, h, i = r.flatten(-2).unbind(-1)
    diagonal = torch.stack((1 + a + e + i, 1 + a - e - i,
                            1 - a + e - i, 1 - a - e + i), -1)
    candidates = torch.stack((
        torch.stack((diagonal[..., 0], h - f, c - g, d - b), -1),
        torch.stack((h - f, diagonal[..., 1], b + d, c + g), -1),
        torch.stack((c - g, b + d, diagonal[..., 2], f + h), -1),
        torch.stack((d - b, c + g, f + h, diagonal[..., 3]), -1),
    ), -2)
    index = diagonal.argmax(-1)[..., None, None]
    quat = candidates.gather(-2, index.expand(*index.shape[:-1], 4)).squeeze(-2)
    return quat / quat.norm(dim=-1, keepdim=True)


def _rotation_error(current, target):
    # Right-minus: log(current^-1 target), with the short quaternion arc.
    delta = quat_mul(quat_conj(current), target)
    delta = torch.where(delta[..., :1] < 0., -delta, delta)
    xyz = delta[..., 1:]
    sine = xyz.norm(dim=-1, keepdim=True)
    angle = 2. * torch.atan2(sine, delta[..., :1])
    return torch.where(sine > 0., angle / sine.clamp_min(torch.finfo(sine.dtype).tiny), 2.) * xyz


def _rotation_terms(phi, eye3):
    theta2 = phi.square().sum(-1)[..., None, None]
    small = theta2 < 0.01
    t2 = torch.where(small, 1., theta2)
    theta = t2.sqrt()
    half = theta * 0.5
    beta = torch.where(small, (1. + theta2 / 60. * (1. + theta2 / 42. *
                       (1. + theta2 / 40.))) / 12., (1. - half / half.tan()) / t2)
    w = _skew(phi)
    return w, eye3 - 0.5 * w + beta * (w @ w), theta2, small, t2, theta


def _seat_terms(phi, translation, jac_lin, jac_ang, eye3):
    w, jlog, theta2, small, t2, theta = _rotation_terms(phi, eye3)
    rho = (jlog @ translation[..., None])[..., 0]
    # Upper-right block of the SE(3) left Jacobian, then block inversion.
    sine, cosine = theta.sin(), theta.cos()
    b = torch.where(small, (1. - theta2 / 20. * (1. - theta2 / 42. *
                    (1. - theta2 / 72.))) / 6., (theta - sine) / (t2 * theta))
    c = torch.where(small, -(1. - theta2 / 30. * (1. - theta2 / 56. *
                    (1. - theta2 / 90.))) / 24., (1. - 0.5 * t2 - cosine) / t2.square())
    d = torch.where(small, (1. - theta2 / 21. * (1. - theta2 / 48. *
                    (1. - 2. * theta2 / 165.))) / 120.,
                    (2. * theta - 3. * sine + theta * cosine) / (2. * t2.square() * theta))
    v = _skew(rho)
    vw = v @ w
    wvw = vw.mT @ w
    vww = vw @ w
    coupling = (0.5 * v + b * (vw + vw.mT + wvw) - c * (vww - vww.mT - 3. * wvw)
                + d * (wvw @ w + w @ wvw))
    angular = jlog @ jac_ang
    linear = jlog @ (jac_lin - coupling @ angular)
    return torch.cat((rho, phi), -1), -torch.cat((linear, angular), -2)


class BatchIK:
    """Takeuma v4.2 IK, initialized with MuJoCo data at the reference mount."""

    def __init__(self, mjm, ref_data, device="cuda", dtype=torch.float64):
        self.kin = Kin(mjm, device=device, dtype=dtype)
        self.eye3 = torch.eye(3, device=device, dtype=dtype)
        self.eye = torch.eye(mjm.nv, device=device, dtype=dtype)
        self.rider = mjm.body("rider").id
        self.poles = [mjm.body(f"{side}_pole").id for side in ("left", "right")]
        self.caps = [mjm.geom(f"{side}_tip").id for side in ("left", "right")]
        self.shoes = [mjm.geom(f"{side}_shoe").id for side in ("left", "right")]
        self.pegs = [mjm.geom(f"{side}_peg").id for side in ("left", "right")]
        # device index tensors (list indexing would copy from the host, which CUDA-graph capture forbids)
        idx = lambda xs: torch.as_tensor(xs, dtype=torch.long, device=device)
        self.frames_t = idx([self.rider, *self.poles])
        self.caps_t, self.shoes_t, self.pegs_t = idx(self.caps), idx(self.shoes), idx(self.pegs)
        matrices = ref_data.geom_xmat.reshape(-1, 3, 3)
        peg_inverse = matrices[self.pegs].transpose(0, 2, 1)
        offsets = ref_data.geom_xpos[self.shoes] - ref_data.geom_xpos[self.pegs]
        self.seat_pos = self.eye.new_tensor((peg_inverse @ offsets[..., None])[..., 0])
        self.seat_rot = self.eye.new_tensor(peg_inverse @ matrices[self.shoes])

        limited = np.flatnonzero(mjm.jnt_limited & (mjm.jnt_type == mujoco.mjtJoint.mjJNT_HINGE))
        self.limit_q = torch.as_tensor(mjm.jnt_qposadr[limited], dtype=torch.long, device=device)
        self.limit_d = torch.as_tensor(mjm.jnt_dofadr[limited], dtype=torch.long, device=device)
        self.limit_range = self.eye.new_tensor(mjm.jnt_range[limited])
        self.limit_jac = self.eye[self.limit_d]

        # All controller tasks use gain 1 and zero per-task LM damping.
        self.com_cost = self.eye.new_tensor([43., 45., 20.])
        self.rot_cost = self.eye.new_tensor([[3., 5., 3.], [1.5, 8., 2.5], [1.5, 8., 2.5]])
        self.posture_rows = 0.45 * self.eye[self.kin.hinge_d]

    def _qp(self, q, targets):
        kin = self.kin
        st = kin.forward(q)
        frames = [self.rider, *self.poles]
        rotation = st["xmat"][:, self.frames_t]
        orientation_target = torch.cat((targets.torso_rotation[:, None], targets.pole_rotations), 1)
        phi = _rotation_error(st["xquat"][:, self.frames_t], _matrix_quat(orientation_target))
        _, jlog, *_ = _rotation_terms(phi, self.eye3)
        angular = torch.stack([kin.jac_rot(st, frame) for frame in frames], 1)
        rotation_jac = -jlog @ (rotation.mT @ angular)

        # PostureTask has zero rows for all free-joint degrees of freedom.
        w = torch.cat((self.com_cost[:, None] * kin.jac_com(st),
                       (self.rot_cost[..., None] * rotation_jac).flatten(1, 2),
                       self.posture_rows.expand(q.shape[0], -1, -1)), 1)
        weighted_error = torch.cat((self.com_cost * (targets.com_target - st["com"]),
                                    (-self.rot_cost * phi).flatten(1),
                                    0.45 * (targets.posture_q - q)[:, kin.hinge_q]), 1)
        hessian = w.mT @ w + DAMPING * self.eye
        rhs = (w.mT @ weighted_error[..., None])[..., 0]

        positions, rotations = st["geom_xpos"], st["geom_xmat"]
        cap_jac = torch.cat([kin.jac_geom(st, geom) for geom in self.caps], 1)
        cap_error = (positions[:, self.caps_t] - targets.cap_targets).flatten(1)
        shoe_r, peg_r = rotations[:, self.shoes_t], rotations[:, self.pegs_t]
        target_r = peg_r @ self.seat_rot
        phi = _rotation_error(_matrix_quat(shoe_r), _matrix_quat(target_r))
        offset = positions[:, self.shoes_t] - positions[:, self.pegs_t]
        translation = (shoe_r.mT @ (peg_r @ self.seat_pos[..., None] - offset[..., None]))[..., 0]
        shoe_lin = torch.stack([kin.jac_geom(st, geom) for geom in self.shoes], 1)
        peg_lin = torch.stack([kin.jac_geom(st, geom) for geom in self.pegs], 1)
        shoe_ang = torch.stack([kin.jac_rot(st, int(kin.m.geom_bodyid[g])) for g in self.shoes], 1)
        peg_ang = torch.stack([kin.jac_rot(st, int(kin.m.geom_bodyid[g])) for g in self.pegs], 1)
        # Shift the peg twist to the shoe origin, subtract it, and rotate into the shoe.
        jac_lin = shoe_r.mT @ (shoe_lin - peg_lin + _skew(offset) @ peg_ang)
        jac_ang = shoe_r.mT @ (shoe_ang - peg_ang)
        seat_error, seat_jac = _seat_terms(phi, translation, jac_lin, jac_ang, self.eye3)
        a = torch.cat((cap_jac, seat_jac.flatten(1, 2)), 1)
        b = -torch.cat((cap_error, seat_error.flatten(1)), 1)

        # Mink's default gain is .95, with zero margin and no dt factor.
        bounds = 0.95 * (self.limit_range - q[:, self.limit_q, None])   # limit_q is a device tensor
        return hessian, rhs, a, b, bounds[..., 0], bounds[..., 1]

    def _solve(self, hessian, rhs, a, b, lower, upper, active0=None):
        if SOLVER == "warp" and a.is_cuda:      # torch Schur on CPU tensors
            return self._solve_warp(hessian, rhs, a, b, lower, upper, active0)
        if SOLVER == "schur":
            return self._solve_schur(hessian, rhs, a, b, lower, upper, active0)
        return self._solve_lu(hessian, rhs, a, b, lower, upper, active0)

    def _solve_warp(self, hessian, rhs, a, b, lower, upper, active0=None):
        from ik_warp import WarpQP
        batch, equalities, nv = a.shape
        qp = getattr(self, "_warp_qp", None)
        if qp is None or qp.N != batch:
            qp = self._warp_qp = WarpQP(batch, nv, equalities, self.limit_d, device=a.device, dtype=a.dtype)
        feasibility_tol = 2e-6 if a.dtype == torch.float32 else FEASIBILITY_TOL
        equality_tol = 1e-5 if a.dtype == torch.float32 else EQUALITY_TOL
        dq, failed, active, equality_error, passes = qp.solve(hessian, rhs, a, b, lower, upper, active0,
                                                              ACTIVE_SET_PASSES, feasibility_tol, equality_tol)
        self.passes = passes            # per-world pass count (device tensor, no sync)
        return dq, failed, active, equality_error

    def _solve_schur(self, hessian, rhs, a, b, lower, upper, active0=None):
        """Same active-set iteration and regularized KKT as _solve_lu, solved by Schur complement.

        KKT [H Rᵀ; R D][x; λ] = [r; t] with R = diag(s) R_full (s = 1 on equality rows, the active sign on limit
        slots, 0 on inactive slots) and D the negative regularization diagonal. Then
        (diag(s) R_full H⁻¹ R_fullᵀ diag(s) - D) λ = s ⊙ (R_full H⁻¹ r) - t and x = H⁻¹ r - H⁻¹ R_fullᵀ (s ⊙ λ).
        H and R_full H⁻¹ R_fullᵀ are formed once per call; each pass costs one small Cholesky.
        """
        norm = a.norm(dim=-1).clamp_min(1e-12)
        batch, equalities, nv = a.shape
        limits = self.limit_d.numel()
        active = a.new_zeros(batch, limits) if active0 is None else active0.clone()
        self.passes = 0
        chol_h, info_h = torch.linalg.cholesky_ex(hessian)
        rows_full = torch.cat((a / norm[..., None], self.limit_jac.expand(batch, -1, -1)), 1)     # (B, m, nv)
        hinv_rt = torch.cholesky_solve(rows_full.mT, chol_h)                                     # (B, nv, m)
        s_full = rows_full @ hinv_rt                                                              # (B, m, m)
        hinv_r = torch.cholesky_solve(rhs[..., None], chol_h)[..., 0]                             # (B, nv)
        g_r = (rows_full @ hinv_r[..., None])[..., 0]                                             # (B, m)
        ones = a.new_ones(batch, equalities)
        m_rows = equalities + limits
        index = torch.arange(m_rows, device=a.device)

        def solve(chol_s, scale, r_part, t_part, hinv_r_part, g_part):
            lam = torch.cholesky_solve((scale * g_part - t_part)[..., None], chol_s)[..., 0]
            x = hinv_r_part - (hinv_rt @ (scale * lam)[..., None])[..., 0]
            return x, lam

        for pass_index in range(ACTIVE_SET_PASSES):
            self.passes = pass_index + 1
            scale = torch.cat((ones, active), 1)                                                  # s
            bound = torch.where(active > 0., upper, -lower)
            target = torch.cat((b / norm, active.abs() * bound), 1)
            diagonal = torch.cat((a.new_full((batch, equalities), -1e-9),
                                  torch.where(active == 0., -1., -1e-9)), 1)
            schur = scale[:, :, None] * s_full * scale[:, None, :]
            schur[:, index, index] -= diagonal
            chol_s, info_s = torch.linalg.cholesky_ex(schur)
            dq, lam = solve(chol_s, scale, rhs, target, hinv_r, g_r)
            for _ in range(2):          # same residual correction as the LU path: rhs [0; 1e-9 λ on δ rows]
                residual = torch.where(diagonal == -1e-9, 1e-9 * lam, 0.)
                cx, cl = solve(chol_s, scale, None, residual, torch.zeros_like(hinv_r), torch.zeros_like(g_r))
                dq, lam = dq - cx, lam - cl
            joint_delta = dq[:, self.limit_d]
            violation = torch.maximum(joint_delta - upper, lower - joint_delta)
            limit_lam = lam[:, equalities:]
            wrong_sign = (active != 0.) & (limit_lam < -FEASIBILITY_TOL)
            if not limits:
                break
            worst, add_index = violation.masked_fill(active != 0., -torch.inf).max(dim=1)
            add = worst > FEASIBILITY_TOL
            release = wrong_sign.any(1)
            if pass_index == ACTIVE_SET_PASSES - 1 or not (add | release).any():
                break
            release_index = limit_lam.masked_fill(~wrong_sign, torch.inf).argmin(1)
            add_sign = torch.where(joint_delta > upper, 1., -1.)
            slot = torch.arange(limits, device=a.device)
            active = torch.where(add[:, None] & ~release[:, None] & (slot == add_index[:, None]), add_sign, active)
            active = torch.where(release[:, None] & (slot == release_index[:, None]), 0., active)

        status = info_h + info_s
        equality_error = ((a @ dq[..., None])[..., 0] - b).abs().amax(1)
        failed = ((status != 0) | ~dq.isfinite().all(1) | (equality_error > EQUALITY_TOL)
                  | (violation > FEASIBILITY_TOL).any(1) | wrong_sign.any(1))
        return dq, failed, active, equality_error

    def _solve_lu(self, hessian, rhs, a, b, lower, upper, active0=None):
        norm = a.norm(dim=-1).clamp_min(1e-12)
        batch, equalities, nv = a.shape
        limits = self.limit_d.numel()
        # Warm start: the previous tick's active set (the QP is strictly convex, so the converged
        # solution does not depend on the starting set; only the number of passes does).
        active = a.new_zeros(batch, limits) if active0 is None else active0.clone()
        self.passes = 0
        multiplier_diagonal = torch.arange(equalities + limits, device=a.device)
        # Keep one padded slot per limited hinge. Inactive slots are decoupled.
        # Small negative dual diagonals support redundant equalities. Two residual
        # corrections reuse the factorization to remove bias on independent rows.
        for pass_index in range(ACTIVE_SET_PASSES):
            rows = torch.cat((a / norm[..., None], active[..., None] * self.limit_jac), 1)
            bound = torch.where(active > 0., upper, -lower)
            target = torch.cat((b / norm, active.abs() * bound), 1)
            bottom = a.new_zeros(batch, equalities + limits, equalities + limits)
            diagonal = torch.cat((a.new_full((batch, equalities), -1e-9),
                                  torch.where(active == 0., -1., -1e-9)), 1)
            bottom[:, multiplier_diagonal, multiplier_diagonal] = diagonal
            kkt = torch.cat((torch.cat((hessian, rows.mT), 2),
                             torch.cat((rows, bottom), 2)), 1)
            lu, pivots, status = torch.linalg.lu_factor_ex(kkt)
            solution = torch.linalg.lu_solve(lu, pivots, torch.cat((rhs, target), 1)[..., None])
            self.passes = pass_index + 1
            for _ in range(2):
                multipliers = solution[:, nv:]
                residual = torch.where(diagonal[..., None] == -1e-9, 1e-9 * multipliers, 0.)
                correction = torch.linalg.lu_solve(
                    lu, pivots, torch.cat((a.new_zeros(batch, nv, 1), residual), 1))
                solution = solution - correction

            dq = solution[:, :nv, 0]
            joint_delta = dq[:, self.limit_d]
            violation = torch.maximum(joint_delta - upper, lower - joint_delta)
            wrong_sign = (active != 0.) & (solution[:, nv + equalities:, 0] < -FEASIBILITY_TOL)
            if not limits:
                break
            worst, add_index = violation.masked_fill(active != 0., -torch.inf).max(dim=1)
            add = worst > FEASIBILITY_TOL
            release = wrong_sign.any(1)
            if pass_index == ACTIVE_SET_PASSES - 1 or not (add | release).any():
                break
            # Release an invalid multiplier before adding another bound. For each
            # world pivot one row so coupled limits need not remain pinned together.
            release_index = solution[:, nv + equalities:, 0].masked_fill(~wrong_sign, torch.inf).argmin(1)
            add_sign = torch.where(joint_delta > upper, 1., -1.)
            slot = torch.arange(limits, device=a.device)
            active = torch.where(add[:, None] & ~release[:, None] & (slot == add_index[:, None]),
                                 add_sign, active)
            active = torch.where(release[:, None] & (slot == release_index[:, None]), 0., active)

        equality_error = ((a @ dq[..., None])[..., 0] - b).abs().amax(1)
        failed = ((status != 0) | ~dq.isfinite().all(1) | (equality_error > EQUALITY_TOL)
                  | (violation > FEASIBILITY_TOL).any(1) | wrong_sign.any(1))
        return dq, failed, active, equality_error

    @torch.no_grad()
    def step(self, q, targets: IKTargets, active0=None):
        """Return (q_new, raw_velocity, failed_mask, info) for q shaped (N, nq).

        info['delta_q'] is the unscaled displacement. info['active_limits']
        records -1 for lower bounds and +1 for upper bounds in limit_d order.
        Failed worlds have zero displacement and retain their input configuration.
        """
        if q.dtype != self.eye.dtype or any(x.dtype != q.dtype or x.device != q.device
                                          for x in vars(targets).values()):
            raise ValueError("IK configurations and targets must use the solver precision and device")
        dq, failed, active, equality_error = self._solve(*self._qp(q, targets), active0=active0)
        dq = torch.where(failed[:, None], 0., dq)
        v = dq / TICK
        scale = (v[:, 6:].abs().amax(dim=1, keepdim=True) / 6.).clamp_min(1.)
        q_new = self.kin.integrate(q, v / scale, TICK)
        return torch.where(failed[:, None], q, q_new), v, failed, {
            "delta_q": dq,
            "active_limits": torch.where(failed[:, None], 0., active),
            "equality_error": equality_error,
        }
