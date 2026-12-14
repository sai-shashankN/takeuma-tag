"""Per-world active-set QP solve for batch_ik as one Warp kernel (one thread per world, selectable precision).

The active-set Schur solver keeps each world's working set local. Double precision
uses the original scaling and two corrections. Single precision equilibrates both
blocks, applies relative regularization, and corrects the constraint residual once.
World-last storage makes neighboring threads read neighboring addresses.
"""

import torch
import warp as wp


def make_qp_kernel(scalar, single):
    @wp.func
    def chol_inplace(Lm: wp.array3d(dtype=scalar), k: int, w: int) -> int:
        for j in range(k):
            s = Lm[j, j, w]
            for p in range(j):
                s = s - Lm[j, p, w] * Lm[j, p, w]
            if not (s > scalar(0.0)):
                return j + 1
            d = wp.sqrt(s)
            Lm[j, j, w] = d
            for i in range(j + 1, k):
                t = Lm[i, j, w]
                for p in range(j):
                    t = t - Lm[i, p, w] * Lm[j, p, w]
                Lm[i, j, w] = t / d
        return 0


    @wp.func
    def chol_solve(Lm: wp.array3d(dtype=scalar), k: int, X: wp.array2d(dtype=scalar), w: int):
        for i in range(k):
            t = X[i, w]
            for p in range(i):
                t = t - Lm[i, p, w] * X[p, w]
            X[i, w] = t / Lm[i, i, w]
        for ii in range(k):
            i = k - 1 - ii
            t = X[i, w]
            for p in range(i + 1, k):
                t = t - Lm[p, i, w] * X[p, w]
            X[i, w] = t / Lm[i, i, w]


    @wp.kernel
    def qp_kernel(H: wp.array3d(dtype=scalar), r: wp.array2d(dtype=scalar), A: wp.array3d(dtype=scalar),
                  b: wp.array2d(dtype=scalar), lower: wp.array2d(dtype=scalar), upper: wp.array2d(dtype=scalar),
                  active0: wp.array2d(dtype=scalar), limit_d: wp.array(dtype=int),
                  n: int, E: int, L: int, max_passes: int, feas_tol: scalar, eq_tol: scalar,
                  col: wp.array2d(dtype=scalar), dual: wp.array2d(dtype=scalar), target: wp.array2d(dtype=scalar),
                  Lh: wp.array3d(dtype=scalar), R: wp.array3d(dtype=scalar), HRt: wp.array3d(dtype=scalar),
                  Sf: wp.array3d(dtype=scalar), Ls: wp.array3d(dtype=scalar),
                  nrm: wp.array2d(dtype=scalar), vn: wp.array2d(dtype=scalar), hr: wp.array2d(dtype=scalar),
                  g: wp.array2d(dtype=scalar), sc: wp.array2d(dtype=scalar), dg: wp.array2d(dtype=scalar),
                  lam: wp.array2d(dtype=scalar), cl: wp.array2d(dtype=scalar),
                  act: wp.array2d(dtype=scalar), dq: wp.array2d(dtype=scalar),
                  failed: wp.array(dtype=wp.int32), eq_err: wp.array(dtype=scalar), passes: wp.array(dtype=wp.int32)):
        w = wp.tid()
        m = E + L
        zero = scalar(0.0)
        one = scalar(1.0)
        reg = scalar(1.0e-9)
        if wp.static(single):
            reg = scalar(3.0e-6)
        # Diagonal equilibration of the primal block. Solve for y with x = D y.
        for j in range(n):
            col[j, w] = one
            if wp.static(single):
                col[j, w] = one / wp.sqrt(wp.max(H[j, j, w], scalar(1.0e-8)))
        # normalized equality rows and unit limit rows
        for e in range(E):
            s = zero
            for j in range(n):
                s = s + (A[e, j, w] * col[j, w]) * (A[e, j, w] * col[j, w])
            nm = wp.max(wp.sqrt(s), scalar(1.0e-12))
            nrm[e, w] = nm
            for j in range(n):
                R[e, j, w] = A[e, j, w] * col[j, w] / nm
        for l in range(L):
            for j in range(n):
                R[E + l, j, w] = zero
            R[E + l, limit_d[l], w] = col[limit_d[l], w]
        # H = Lh Lhᵀ
        for i in range(n):
            for j in range(n):
                Lh[i, j, w] = H[i, j, w] * col[i, w] * col[j, w]
            if wp.static(single):
                Lh[i, i, w] = Lh[i, i, w] + scalar(3.0e-7)
        info_h = chol_inplace(Lh, n, w)
        # HRt = H⁻¹ Rᵀ (n, m), hr = H⁻¹ r
        for c in range(m):
            for j in range(n):
                vn[j, w] = R[c, j, w]
            chol_solve(Lh, n, vn, w)
            for j in range(n):
                HRt[j, c, w] = vn[j, w]
        for j in range(n):
            hr[j, w] = r[j, w] * col[j, w]
        chol_solve(Lh, n, hr, w)
        # Sf = R H⁻¹ Rᵀ (lower half used), g = R H⁻¹ r
        for i in range(m):
            s = zero
            for j in range(n):
                s = s + R[i, j, w] * hr[j, w]
            g[i, w] = s
            for c in range(i + 1):
                t = zero
                for j in range(n):
                    t = t + R[i, j, w] * HRt[j, c, w]
                Sf[i, c, w] = t
            dual[i, w] = one
            if wp.static(single):
                # Diagonal equilibration of the Schur block makes damping relative
                # to each constraint's contribution to the primal system.
                dual[i, w] = one / wp.sqrt(wp.max(Sf[i, i, w], scalar(1.0e-8)))
        for l in range(L):
            act[l, w] = active0[l, w]
        info_s = int(0)
        npass = int(0)
        any_violation = int(0)
        any_wrong = int(0)
        for pass_index in range(max_passes):
            npass = pass_index + 1
            # scale, target (into lam), regularization diagonal
            for i in range(m):
                if i < E:
                    sc[i, w] = dual[i, w]
                    dg[i, w] = -reg
                    target[i, w] = b[i, w] / nrm[i, w] * dual[i, w]
                    lam[i, w] = sc[i, w] * g[i, w] - target[i, w]
                else:
                    a_ = act[i - E, w]
                    sc[i, w] = a_ * dual[i, w]
                    bound = -lower[i - E, w]
                    if a_ > zero:
                        bound = upper[i - E, w]
                    dg[i, w] = -one
                    if a_ != zero:
                        dg[i, w] = -reg
                    target[i, w] = wp.abs(sc[i, w]) * bound
                    lam[i, w] = sc[i, w] * g[i, w] - target[i, w]
            for i in range(m):
                for c in range(i + 1):
                    Ls[i, c, w] = sc[i, w] * Sf[i, c, w] * sc[c, w]
                Ls[i, i, w] = Ls[i, i, w] - dg[i, w]
            info_s = chol_inplace(Ls, m, w)
            chol_solve(Ls, m, lam, w)
            for j in range(n):
                t = hr[j, w]
                for c in range(m):
                    t = t - HRt[j, c, w] * sc[c, w] * lam[c, w]
                dq[j, w] = t
            for _k in range(wp.static(1 if single else 2)):
                for i in range(m):
                    if wp.static(single):
                        value = zero
                        for j in range(n):
                            value = value + R[i, j, w] * dq[j, w]
                        cl[i, w] = target[i, w] - sc[i, w] * value
                    else:
                        v = zero
                        if dg[i, w] == -reg:
                            v = reg * lam[i, w]
                        cl[i, w] = -v
                chol_solve(Ls, m, cl, w)
                for j in range(n):
                    t = zero
                    for c in range(m):
                        t = t + HRt[j, c, w] * sc[c, w] * cl[c, w]
                    dq[j, w] = dq[j, w] + t        # dq - cx, cx = -HRt (s cl)
                for i in range(m):
                    lam[i, w] = lam[i, w] - cl[i, w]
            # active-set update
            worst = -scalar(1.0e30)
            add_index = int(-1)
            release_index = int(-1)
            release_val = scalar(1.0e30)
            any_violation = int(0)
            any_wrong = int(0)
            for l in range(L):
                jd = dq[limit_d[l], w] * col[limit_d[l], w]
                viol = wp.max(jd - upper[l, w], lower[l, w] - jd)
                if viol > feas_tol:
                    any_violation = int(1)
                a_ = act[l, w]
                if a_ == zero:
                    if viol > worst:
                        worst = viol
                        add_index = l
                else:
                    ll = lam[E + l, w]
                    if ll < -feas_tol:
                        any_wrong = int(1)
                        if ll < release_val:
                            release_val = ll
                            release_index = l
            add = worst > feas_tol
            if L == 0 or pass_index == max_passes - 1 or (not add and any_wrong == 0):
                break
            if any_wrong != 0:
                act[release_index, w] = zero
            else:
                jd = dq[limit_d[add_index], w] * col[limit_d[add_index], w]
                sign = -one
                if jd > upper[add_index, w]:
                    sign = one
                act[add_index, w] = sign
        # equality error and failure flags
        err = zero
        finite = int(1)
        for j in range(n):
            dq[j, w] = dq[j, w] * col[j, w]
            if not wp.isfinite(dq[j, w]):
                finite = int(0)
        for e in range(E):
            s = zero
            for j in range(n):
                s = s + A[e, j, w] * dq[j, w]
            err = wp.max(err, wp.abs(s - b[e, w]))
        eq_err[w] = err
        bad = int(0)
        if info_h != 0 or info_s != 0 or finite == 0 or not (err <= eq_tol) or any_violation != 0 or any_wrong != 0:
            bad = int(1)
        failed[w] = bad
        passes[w] = npass

    return qp_kernel


_KERNELS = {torch.float64: make_qp_kernel(wp.float64, False),
            torch.float32: make_qp_kernel(wp.float32, True)}


_STREAMS = {}


def warp_stream(torch_stream):
    """One cached wp.Stream per torch stream (a fresh wrapper per call unregisters the handle when it is freed)."""
    key = torch_stream.cuda_stream
    if key not in _STREAMS:
        dev = wp.get_cuda_device(torch_stream.device.index or 0)
        _STREAMS[key] = dev.stream if dev.stream.cuda_stream == key else wp.stream_from_torch(torch_stream)
    return _STREAMS[key]


class WarpQP:
    """Holds the world-last scratch arrays for one batch size."""

    def __init__(self, batch, n, E, limit_d, device="cuda", dtype=torch.float64):
        wp.init()
        device = str(device)
        self.N, self.n, self.E = batch, n, E
        self.L = int(limit_d.numel())
        m = E + self.L
        self.dev = device
        scalar = self.scalar = wp.float32 if dtype == torch.float32 else wp.float64
        self.kernel = _KERNELS[dtype]
        z3 = lambda a, b_: wp.zeros((a, b_, batch), dtype=scalar, device=device)
        z2 = lambda a: wp.zeros((a, batch), dtype=scalar, device=device)
        self.Lh, self.R, self.HRt, self.Sf, self.Ls = z3(n, n), z3(m, n), z3(n, m), z3(m, m), z3(m, m)
        self.nrm, self.vn, self.hr, self.g, self.sc, self.dg = z2(E), z2(n), z2(n), z2(m), z2(m), z2(m)
        self.lam, self.cl, self.act, self.dq = z2(m), z2(m), z2(self.L), z2(n)
        self.col, self.dual, self.target = z2(n), z2(m), z2(m)
        self.failed = wp.zeros(batch, dtype=wp.int32, device=device)
        self.eq_err = wp.zeros(batch, dtype=scalar, device=device)
        self.passes = wp.zeros(batch, dtype=wp.int32, device=device)
        self.limit_d = wp.from_torch(limit_d.to(torch.int32).contiguous())
        # world-last input buffers (torch views), filled by solve()
        t = lambda *s: torch.zeros(*s, batch, dtype=dtype, device=device)
        self.tH, self.tr, self.tA, self.tb = t(n, n), t(n), t(E, n), t(E)
        self.tlo, self.thi, self.tact0 = t(self.L), t(self.L), t(self.L)
        self.w_in = [wp.from_torch(x) for x in (self.tH, self.tr, self.tA, self.tb, self.tlo, self.thi, self.tact0)]
        T = wp.to_torch
        self.t_dq, self.t_act, self.t_failed = T(self.dq), T(self.act), T(self.failed)
        self.t_eq_err, self.t_passes = T(self.eq_err), T(self.passes)

    def solve(self, hessian, rhs, a, b, lower, upper, active0, max_passes, feas_tol, eq_tol):
        """Batch-first torch inputs; returns dq (N, n), failed (N,), active (N, L), eq_err (N,), passes (N,)."""
        self.tH.copy_(hessian.permute(1, 2, 0))
        self.tr.copy_(rhs.T)
        self.tA.copy_(a.permute(1, 2, 0))
        self.tb.copy_(b.T)
        self.tlo.copy_(lower.T)
        self.thi.copy_(upper.T)
        if active0 is None:
            self.tact0.zero_()
        else:
            self.tact0.copy_(active0.T)
        stream = warp_stream(torch.cuda.current_stream())
        wp.launch(self.kernel, dim=self.N, stream=stream,
                  inputs=[*self.w_in, self.limit_d, self.n, self.E, self.L, int(max_passes), self.scalar(feas_tol), self.scalar(eq_tol),
                          self.col, self.dual, self.target,
                          self.Lh, self.R, self.HRt, self.Sf, self.Ls, self.nrm, self.vn, self.hr, self.g, self.sc,
                          self.dg, self.lam, self.cl, self.act, self.dq, self.failed, self.eq_err, self.passes])
        return (self.t_dq.T, self.t_failed.bool(), self.t_act.T, self.t_eq_err, self.t_passes)
