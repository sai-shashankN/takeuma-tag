"""v4 rig for the lift refit: the review rig with the rider's x/y free in pose fits.

In v4 the poles are children of the hands, so the rider's free joint roots the whole tree. Freezing its world
x/y (harmless in v3.3, where the poles were free bodies) blocks the side-to-side sway over one pole.
"""
import numpy as np
import mujoco

import review_v4 as R


class V4Rig(R.ReviewRig):
    def solve_pose(self, q, residual, iterations):
        basis = np.eye(self.m.nv)

        def move(pose, delta):
            out = pose.copy()
            mujoco.mj_integratePos(self.m, out, basis @ delta, 1.)
            return out

        damping, eps = .01, 1e-6
        offsets = np.eye(basis.shape[1]) * eps
        for _ in range(iterations):
            r = residual(q)
            jac = np.column_stack([(residual(move(q, c)) - residual(move(q, -c))) / (2. * eps) for c in offsets])
            lhs, gradient = jac.T @ jac, jac.T @ r
            for _ in range(14):
                delta = np.linalg.solve(lhs + damping * np.eye(len(gradient)), -gradient)
                delta *= min(1., .045 / max(1e-12, np.max(np.abs(delta))))
                trial = move(q, delta)
                candidate = residual(trial)
                if candidate @ candidate < r @ r:
                    q, damping = trial, max(damping / 3., 1e-5)
                    break
                damping *= 8.
            else:
                break
            if np.linalg.norm(delta) < 1e-8:
                break
        return q


def mounted(rig=None):
    rig = rig or V4Rig()
    rig.m.opt.ls_iterations = R.LS_ITERATIONS
    seed = rig.seed_pose()
    rig.place(seed, seed[rig.qadr])
    q, u, cost = rig.fit(seed, rig.cap_points()[:, :2])
    return rig, q, u, cost
