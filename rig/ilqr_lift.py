"""iLQR over the whole transfer, lift and replant of the right pole (decision 14).

Everything scripted on top of the LQR either failed to clear the tip for long enough or fell (JOURNAL.md,
decisions 10-13): the rider cannot hold a one-stilt stance, so the lift has to be a short dynamic step. Here
the 16 position-actuator targets of every 12 ms tick are optimized directly over 3.6 s (300 ticks):

  start    the settled 0.125 rad shift at the push start (8.0 s), exactly as the scheduled controller gets there;
  seed     the motor commands of the clean push-0.02 replant (JOURNAL.md checkpoint), recorded tick by tick;
  state    pose (34 tangent directions), velocity (34) and the previous command (16), so command slew is costed;
  dynamics MuJoCo's own, finite-differenced over the six physics steps of each tick (tvlqr_lift.tick_dynamics);
  cost     sum over ticks of dt * weight * (normalized error)^2, Gauss-Newton on the residuals (weights and
           see COST for the scales), plus a terminal cost-to-go from the centred standing LQR;
  steps    Levenberg-style regularized backward pass, line search on full nonlinear rollouts; a step is accepted
           only if the rolled-out cost drops; budget 30 accepted or 10 consecutive rejected.

Playback: the scheduled controller up to 8.0 s, then u_k + K_k (x - x_k) for 300 ticks, then the standing
schedule at its centred knot (integrator and velocity filter restarted).

    python rig/ilqr_lift.py optimize --flight 5          # 5 ticks = 60 ms of required clearance
    python rig/ilqr_lift.py play --plan rig/walking/pole-lift/ilqr-plan.pkl [--kick 0.03] [--gif ...]

Use --init to start from a saved control tape without changing the seed cost reference. With --robust-kick-x,
the line search scores the actual capped feedback policy from nominal and two fore-aft velocity starts.
"""

import argparse
import json
import math
import pickle
import time as clock
from pathlib import Path

import mujoco
import numpy as np

from continuous_train import read, write
from contact_geometry import cap_floor_clearance
from pole_lift import FOLDER, PoleLift
from single_support import dare
from standing_lqr import HOLD, weights
from tvlqr_lift import tick_dynamics
from weight_transfer import ScheduledShift

CHECKPOINT = dict(clearance=.01, push=.02, extra=.02, release=.9, grip_follow=False, palm_latch=True, reverse=True,
                  leg_blend=True)
START, TICKS = 8.0, 300
# weight, scale (decision 14)
COST = {"clearance": (20., .003), "shoe": (20., .005), "drift": (10., .010), "tilt": (5., math.radians(10.)),
        "heading": (5., math.radians(10.)), "touchdown": (5., .05), "seed": (.5, .1), "slew": (1., .05)}


def filter_fore_aft(error, previous, nv, period, seconds):
    if seconds:
        axes = [nv, nv + 4]  # free rider's fore-aft and pitch velocities
        previous += period / (seconds + period) * (error[axes] - previous)
        error[axes] = previous


class Recorder(PoleLift):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.tape = []

    def targets(self, policy=None):
        super().targets(policy)
        d = self.data
        if d.time >= START - 1e-9 and len(self.tape) < TICKS:
            self.tape.append((d.time, d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.qacc_warmstart.copy()))


class Problem:
    def __init__(self, rig, design, seed, flight, terminal_q, terminal_p, pitch_weight=0., fore_aft_weight=0.,
                 pitch_rate_weight=0., replant_weight=0., settle_weight=0.):
        self.rig, self.m = rig, rig.model
        m = self.m
        self.nv, self.nu = m.nv, m.nu
        self.d = mujoco.MjData(m)
        self.scratch = mujoco.MjData(m)
        self.seed_u = np.array([s[3] for s in seed])
        t0, q0, v0, u0, w0 = seed[0]
        self.t0, self.q0, self.v0, self.w0 = t0, q0.copy(), v0.copy(), w0.copy()
        self.u_before = seed[0][3].copy()  # previous command at the start: the seed's first command
        self.flight = flight  # tick indices where >= 3 mm clearance is demanded
        self.clear_target = .003
        self.lo, self.hi = m.actuator_ctrlrange.T
        self.terminal_q, self.terminal_p = terminal_q, terminal_p
        dt = HOLD * m.opt.timestep
        self.pitch_scale = math.sqrt(dt * pitch_weight) / math.radians(10.)
        self.fore_aft_scale = math.sqrt(dt * fore_aft_weight) / .05
        self.pitch_rate_scale = math.sqrt(dt * pitch_rate_weight)
        self.replant_scale = math.sqrt(dt * replant_weight) / .003
        self.settle_scale = math.sqrt(dt * settle_weight)
        s = self.scratch
        s.qpos[:] = q0
        mujoco.mj_kinematics(m, s)
        self.rest_z = float(s.geom_xpos[rig.tips[1], 2])
        self.left0 = s.geom_xpos[rig.tips[0], :2].copy()
        self.seat = []
        for shoe, pad in zip(rig.shoe_ids, rig.pads):
            r_peg = s.geom_xmat[pad].reshape(3, 3)
            self.seat.append(r_peg.T @ (s.geom_xpos[shoe] - s.geom_xpos[pad]))
        self.poles = [m.body(f"{side}_pole").id for side in ("left", "right")]
        self.heading0 = [math.atan2(s.xmat[b, 3], s.xmat[b, 0]) for b in self.poles]
        self.jac = np.zeros((3, m.nv))

    # ----- dynamics -----
    def rollout(self, us, gains=None, xs_nom=None, alpha=1., du_ff=None, kick_x=0., feedback_cap=None,
                fore_aft_filter=0., kick_y=0., capture=None):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.time = self.q0, self.v0, self.w0, self.t0
        d.qvel[0] += kick_x
        d.qvel[1] += kick_y
        mujoco.mj_forward(m, d)
        xs, out_u, warms, prev = [], [], [], self.u_before.copy()
        dq = np.zeros(m.nv)
        filtered = np.zeros(2)
        if capture is not None:
            capture.reset()
        for k in range(TICKS):
            x = (d.qpos.copy(), d.qvel.copy(), prev.copy())
            xs.append(x)
            warms.append(d.qacc_warmstart.copy())
            u = us[k].copy()
            if gains is not None:
                mujoco.mj_differentiatePos(m, dq, 1., xs_nom[k][0], x[0])
                dx = np.r_[dq, x[1] - xs_nom[k][1], x[2] - xs_nom[k][2]]
                filter_fore_aft(dx, filtered, m.nv, HOLD * m.opt.timestep, fore_aft_filter)
                correction = gains[k] @ dx
                if feedback_cap is not None:
                    correction = np.clip(correction, -feedback_cap, feedback_cap)
                if du_ff is not None:
                    u += alpha * du_ff[k]
                u += correction
            if capture is not None:
                u = capture.correct(k, u, data=d)
            u = np.clip(u, self.lo, self.hi)
            d.ctrl[:] = u
            out_u.append(u)
            for _ in range(HOLD):
                mujoco.mj_step(m, d)
            prev = u
            if not np.isfinite(d.qpos).all():
                return None
        xs.append((d.qpos.copy(), d.qvel.copy(), prev.copy()))
        return xs, np.array(out_u), warms

    # ----- cost -----
    def residual(self, k, q, v, prev, u):
        m, s, rig = self.m, self.scratch, self.rig
        s.qpos[:], s.qvel[:] = q, v
        mujoco.mj_kinematics(m, s)
        mujoco.mj_comPos(m, s)
        dt = HOLD * m.opt.timestep
        w = lambda name: math.sqrt(dt * COST[name][0]) / COST[name][1]
        r = []
        z = float(s.geom_xpos[rig.tips[1], 2]) - self.rest_z
        # target above the *loaded* resting height: the soft contact sinks ~3 mm, so z - rest = 3 mm is only
        # just touching (run 1 stopped at 2.6 mm with the tip still loaded)
        r.append(w("clearance") * max(0., self.clear_target - z) if k in self.flight else 0.)
        if self.replant_scale:
            r.append(self.replant_scale * max(0., z - .002) if self.flight and k >= self.flight[-1] + 10 else 0.)
        for seat, shoe, pad in zip(self.seat, rig.shoe_ids, rig.pads):
            r_peg = s.geom_xmat[pad].reshape(3, 3)
            r.extend(w("shoe") * (r_peg.T @ (s.geom_xpos[shoe] - s.geom_xpos[pad]) - seat))
        r.extend(w("drift") * (s.geom_xpos[rig.tips[0], :2] - self.left0))
        r.extend(w("tilt") * s.xmat[rig.body].reshape(3, 3)[:2, 2])  # sin of the torso tilt, both directions
        if self.pitch_scale:
            up = s.xmat[rig.body].reshape(3, 3)[:, 2]
            r.append(self.pitch_scale * math.atan2(up[0], up[2]))
        if self.pitch_rate_scale:
            r.append(self.pitch_rate_scale * v[4])
        if self.fore_aft_scale:
            midpoint_x = float(s.geom_xpos[rig.tips, 0].mean())
            r.append(self.fore_aft_scale * (s.subtree_com[0, 0] - midpoint_x))
        if self.settle_scale:
            blend = max(0., (k - (TICKS - 50)) / 50)
            r.extend(self.settle_scale * blend * v[:2] / .08)
            r.extend(self.settle_scale * blend * v[3:5] / .35)
        for b, h0 in zip(self.poles, self.heading0):
            h = math.atan2(s.xmat[b, 3], s.xmat[b, 0])
            r.append(w("heading") * ((h - h0 + math.pi) % (2 * math.pi) - math.pi))
        if z < .006 and k > (self.flight[-1] if self.flight else 0):
            mujoco.mj_jacGeom(m, s, self.jac, None, rig.tips[1])
            r.append(w("touchdown") * max(0., -float(self.jac[2] @ v)))
        else:
            r.append(0.)
        r.extend(w("seed") * (u - self.seed_u[k]))
        r.extend(w("slew") * (u - prev))
        return np.asarray(r)

    def terminal(self, q, v):
        dq = np.zeros(self.nv)
        mujoco.mj_differentiatePos(self.m, dq, 1., self.terminal_q, q)
        e = np.r_[dq, v]
        return float(e @ self.terminal_p @ e), e

    def total(self, xs, us):
        c = sum(float(np.sum(self.residual(k, *xs[k], us[k]) ** 2)) for k in range(TICKS))
        return c + self.terminal(*xs[-1][:2])[0]

    def selection_cost(self, xs, us, gains, kick_x, fore_aft_filter=0.):
        nominal = self.total(xs, us)
        if not kick_x:
            return nominal
        costs = [nominal]
        for kick in (-kick_x, kick_x):
            response = self.rollout(us, gains, xs, kick_x=kick, feedback_cap=.3, fore_aft_filter=fore_aft_filter)
            costs.append(self.total(*response[:2]) if response is not None else math.inf)
        return .75 * float(np.mean(costs)) + .25 * max(costs)

    def shared_direction(self, xs, us, gains, ff, kick_x, fore_aft_filter, mu):
        """Include local update directions from both perturbed trajectories in the shared proposal."""
        directions = [np.asarray(ff)]
        for kick in (-kick_x, kick_x):
            response = self.rollout(us, gains, xs, kick_x=kick, feedback_cap=.3, fore_aft_filter=fore_aft_filter)
            if response is not None:
                update = self.backward(*response, mu)
                if update is not None:
                    directions.append(np.asarray(update[1]))
        return .5 * directions[0] + .5 * np.mean(directions, axis=0)

    def residual_jacobians(self, k, x, u):
        q, v, prev = x
        nv, nu = self.nv, self.nu
        r0 = self.residual(k, q, v, prev, u)
        jx, ju = np.zeros((r0.size, 2 * nv + nu)), np.zeros((r0.size, nu))
        eps = 1e-6
        for i in range(nv):
            dq = np.zeros(nv)
            dq[i] = eps
            q2 = q.copy()
            mujoco.mj_integratePos(self.m, q2, dq, 1.)
            jx[:, i] = (self.residual(k, q2, v, prev, u) - r0) / eps
        for i in range(nv):
            v2 = v.copy()
            v2[i] += eps
            jx[:, nv + i] = (self.residual(k, q, v2, prev, u) - r0) / eps
        # previous command and command enter linearly (seed and slew terms)
        dt = HOLD * self.m.opt.timestep
        ws = math.sqrt(dt * COST["slew"][0]) / COST["slew"][1]
        wd = math.sqrt(dt * COST["seed"][0]) / COST["seed"][1]
        n0 = r0.size - 2 * nu
        ju[n0:n0 + nu] = wd * np.eye(nu)
        ju[n0 + nu:] = ws * np.eye(nu)
        jx[n0 + nu:, 2 * nv:] = -ws * np.eye(nu)
        return r0, jx, ju

    # ----- one iLQR iteration -----
    def backward(self, xs, us, warms, mu):
        nv, nu = self.nv, self.nu
        n = 2 * nv + nu
        _, e = self.terminal(*xs[-1][:2])
        vx = np.zeros(n)
        vxx = np.zeros((n, n))
        vx[:2 * nv] = 2 * self.terminal_p @ e
        vxx[:2 * nv, :2 * nv] = 2 * self.terminal_p
        gains, ff = [None] * TICKS, [None] * TICKS
        for k in range(TICKS - 1, -1, -1):
            q, v, prev = xs[k]
            a, b = tick_dynamics(self.m, self.scratch, q, v, us[k], warms[k], self.t0 + k * HOLD * self.m.opt.timestep)
            fa = np.zeros((n, n))
            fa[:2 * nv, :2 * nv] = a
            fb = np.zeros((n, nu))
            fb[:2 * nv] = b
            fb[2 * nv:] = np.eye(nu)
            r, jx, ju = self.residual_jacobians(k, xs[k], us[k])
            qx = 2 * jx.T @ r + fa.T @ vx
            qu = 2 * ju.T @ r + fb.T @ vx
            qxx = 2 * jx.T @ jx + fa.T @ vxx @ fa
            qux = 2 * ju.T @ jx + fb.T @ vxx @ fa
            quu = 2 * ju.T @ ju + fb.T @ vxx @ fb
            quu_reg = quu + mu * np.eye(nu)
            try:
                kk = -np.linalg.solve(quu_reg, np.c_[qu, qux])
            except np.linalg.LinAlgError:
                return None
            ff[k], gains[k] = kk[:, 0], kk[:, 1:]
            vx = qx + gains[k].T @ quu @ ff[k] + gains[k].T @ qu + qux.T @ ff[k]
            vxx = qxx + gains[k].T @ quu @ gains[k] + gains[k].T @ qux + qux.T @ gains[k]
            vxx = .5 * (vxx + vxx.T)
        return gains, ff


def flight_ticks(tape, rest_z, rig, ticks):
    """Seed's first airborne tick, extended to `ticks` ticks."""
    m = rig.model
    s = mujoco.MjData(m)
    for k, (_, q, _, _, _) in enumerate(tape):
        s.qpos[:] = q
        mujoco.mj_kinematics(m, s)
        if s.geom_xpos[rig.tips[1], 2] - rest_z > .001:
            return list(range(k, k + ticks))
    return []


def setup(args):
    design, meta = read(args.controller), read(args.schedule)
    rig = Recorder(design, meta["knots"], **CHECKPOINT)
    rig.run(None, START + TICKS * HOLD * rig.model.opt.timestep + .05)
    knot = meta["knots"][0]
    from tvlqr_lift import cost as lqr_cost
    q_c, u_c = np.asarray(knot["qpos"]), np.asarray(knot["ctrl"])
    a, b = tick_dynamics(rig.model, mujoco.MjData(rig.model), q_c, np.zeros(rig.model.nv), u_c, np.zeros(rig.model.nv), 0.)
    qmat = lqr_cost(rig, q_c, design, meta["lateral_weight"], meta["com_sway_weight"])
    _, p = dare_p(a, b, qmat, np.eye(rig.model.nu) * design["effort_weight"])
    # scale so that a 1 degree torso tilt at the end costs like the running tilt term over 0.5 s
    p *= (COST["tilt"][0] * .5 / COST["tilt"][1] ** 2) / max(p[3, 3], 1e-9) * 1.
    return design, meta, rig, q_c, p


def dare_p(a, b, q, r, iterations=200000):
    p = q.copy()
    for _ in range(iterations):
        k = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
        new = q + a.T @ p @ (a - b @ k)
        new = .5 * (new + new.T)
        if np.max(np.abs(new - p)) < 1e-9 * max(1., np.max(np.abs(p))):
            return k, new
        p = new
    return k, p


def save_plan(args, problem, xs, us, gains, cost, history, extra=None):
    temporary = args.plan.with_suffix(".tmp")
    with temporary.open("wb") as f:
        pickle.dump({"start": problem.t0, "ticks": TICKS, "flight": problem.flight, "us": us,
                     "xs": xs, "gains": gains, "cost": cost, "history": history,
                     "args": {k: str(v) for k, v in vars(args).items()}, **(extra or {})}, f)
    for attempt in range(4):
        try:
            temporary.replace(args.plan)
            return
        except PermissionError:
            if attempt == 3:
                raise
            clock.sleep(.025 * (2 ** attempt))


def optimize(args):
    if args.init and args.init.resolve() == args.plan.resolve():
        raise ValueError("Warm-start input and output must be different files")
    if args.init and args.plan.exists():
        raise FileExistsError(f"Warm-start output already exists: {args.plan}")
    design, meta, rig, q_c, p = setup(args)
    tape = rig.tape
    print(f"seed recorded: {len(tape)} ticks from {tape[0][0]:.3f} s; checkpoint events {rig.events}", flush=True)
    problem = Problem(rig, design, tape, [], q_c, p, args.pitch_weight, args.fore_aft_weight,
                      args.pitch_rate_weight, args.replant_weight, args.settle_weight)
    problem.flight = flight_ticks(tape, problem.rest_z, rig, args.flight)
    problem.clear_target = args.clear_target
    COST["clearance"] = (args.clear_weight, COST["clearance"][1])
    print(f"clearance term: weight {args.clear_weight:g}, target {1000 * args.clear_target:.1f} mm above loaded rest", flush=True)
    print(f"flight window ticks {problem.flight[:1]}..{problem.flight[-1:]} "
          f"({problem.t0 + problem.flight[0] * .012:.3f} s)" if problem.flight else "no flight in seed", flush=True)
    us = problem.seed_u.copy()
    saved_gains = None
    if args.init:
        with args.init.open("rb") as f:
            initial = pickle.load(f)
        us = np.asarray(initial["us"], dtype=float)
        if (initial["ticks"] != TICKS or not math.isclose(initial["start"], problem.t0, abs_tol=1e-9)
                or us.shape != problem.seed_u.shape or not np.isfinite(us).all()):
            raise ValueError("Warm-start plan does not match the current horizon or actuators")
        print(f"warm start {args.init}; original tape retained for the seed cost", flush=True)
        saved_gains = initial.get("gains")
    roll = problem.rollout(us)
    xs, us, warms = roll
    if args.robust_kick_x and saved_gains is None:
        raise ValueError("Robust selection requires a warm start with playback gains")
    best = problem.selection_cost(xs, us, saved_gains, args.robust_kick_x, args.fore_aft_filter)
    gap = max(float(np.abs(xs[k][0] - tape[k][1]).max()) for k in range(len(tape)))
    objective = "initial robust selection cost" if args.robust_kick_x else "initial open-loop replay cost"
    print(f"{objective} {best:.4f}; max qpos gap to the recorded seed {gap:.2e}", flush=True)
    if args.dry:
        return
    mu, accepted, rejected, history = 1e-2, 0, 0, []
    while accepted < args.iterations and rejected < args.max_rejects:
        start = clock.time()
        feedback_floor = (args.feedback_mu or 0.) if args.robust_kick_x else 0.
        back = problem.backward(xs, us, warms, max(mu, feedback_floor))
        if back is None:
            mu *= 10
            rejected += 1
            continue
        gains, ff = back
        if args.robust_directions:
            ff = problem.shared_direction(xs, us, saved_gains, ff, args.robust_kick_x,
                                          args.fore_aft_filter, max(mu, feedback_floor))
        done = False
        for alpha in (1., .5, .25, .1, .05, .02):
            trial = problem.rollout(us, gains, xs, alpha, ff)
            if trial is None:
                continue
            c = problem.selection_cost(trial[0], trial[1], gains, args.robust_kick_x, args.fore_aft_filter)
            if c < best:
                xs, us, warms = trial
                improvement, best = best - c, c
                accepted += 1
                rejected = 0
                mu = max(mu / 3, 1e-6)
                done = True
                saved_gains = gains
                history.append({"iteration": accepted, "cost": round(best, 5), "alpha": alpha, "mu": mu})
                print(f"  accepted {accepted}: cost {best:.5f} (-{improvement:.5f}), alpha {alpha}, mu {mu:.1e}, "
                      f"{clock.time() - start:.0f} s", flush=True)
                break
        if not done:
            rejected += 1
            mu *= 10
            print(f"  rejected (mu -> {mu:.1e})", flush=True)
        if done:
            save_plan(args, problem, xs, us, saved_gains, best, history)
    if not args.robust_kick_x:
        # Refresh feedback at the final deterministic trajectory. Robust selection keeps the exact gains it evaluated.
        final = problem.backward(xs, us, warms, args.feedback_mu if args.feedback_mu is not None else mu)
        if final is not None:
            saved_gains, _ = final
    if saved_gains is None:
        raise RuntimeError("Optimization did not produce usable playback gains")
    save_plan(args, problem, xs, us, saved_gains, best, history)
    print(f"saved {args.plan}", flush=True)


class Player(ScheduledShift):
    """Scheduled shift until 8.0 s, the iLQR plan with its feedback gains for 300 ticks, then the schedule's
    centred knot (integrator and velocity filter restarted)."""

    def __init__(self, design, knots, plan, cap=.3, fore_aft_filter=0., handoff_blend=0.,
                 splice=False, splice_blend=.048, splice_gains=None, retime=False, capture=None,
                 handback=None, recovery_knee_cap=None):
        super().__init__(design, .125, knots, 5., 2., 3.)
        self.plan, self.cap = plan, cap
        self.feedback_xs = plan.get("feedback_xs", plan["xs"])
        self.retime = retime
        self.retime_ticks = 0
        self.retime_pitch_error = None
        self.plan_start = plan["start"]
        self.end = self.plan_start + plan["ticks"] * HOLD * self.model.opt.timestep
        self.dq = np.zeros(self.model.nv)
        self.fore_aft_filter = fore_aft_filter
        self.plan_filtered = np.zeros(2)
        self.handoff_blend = handoff_blend
        self.handoff_u = None
        self.capture_handoff = None
        self.prev, self.handed = None, False
        self.splice = splice
        if splice:
            self.splice_blend = splice_blend
            self.splice_velocity = np.zeros(self.model.nv)
            self.splice_integral = np.zeros(2)
            self.splice_fraction = 1.
            self.splice_previous = np.zeros(self.model.nu)
            self.prepare_splice(splice_gains)
        self.capture = None
        if capture is not None:
            from capture_placement import CapturePlacement
            reference = plan.get("capture_reference", plan)
            self.capture = CapturePlacement(self, reference, HOLD, **capture)
        self.handback = None
        if handback is not None:
            from lift_handback import LiftHandback
            self.handback = LiftHandback(self, handback)
        self.recovery_knee_cap = recovery_knee_cap
        if recovery_knee_cap is not None:
            self.recovery_knees = [self.model.actuator(f"{side}_knee").id for side in ("left", "right")]

    def prepare_splice(self, local_gains):
        m = self.model
        scratch = mujoco.MjData(m)

        def support_at(q):
            scratch.qpos[:] = q
            mujoco.mj_kinematics(m, scratch)
            mujoco.mj_comPos(m, scratch)
            tips = scratch.geom_xpos[self.tips].copy()
            return tips[:, :2].mean(axis=0), float(scratch.subtree_com[0, 1])

        knots = [support_at(q) for q in self.k_q]
        offsets = np.array([com_y - support[1] for support, com_y in knots])
        order = np.argsort(offsets)
        self.splice_supports, self.splice_schedule, self.splice_flight = [], [], []
        for k, (q, _, _) in enumerate(self.plan["xs"][:self.plan["ticks"]]):
            support, com_y = support_at(q)
            offset = com_y - support[1]
            high = min(len(order) - 1, int(np.searchsorted(offsets[order], offset)))
            low = max(0, high - 1)
            lo, hi = order[low], order[high]
            fraction = np.clip((offset - offsets[lo]) / max(offsets[hi] - offsets[lo], 1e-9), 0., 1.)
            gain = self.k_gain[lo] + fraction * (self.k_gain[hi] - self.k_gain[lo])
            if local_gains is not None and k in local_gains:
                gain = local_gains[k]
            self.splice_supports.append(support)
            self.splice_schedule.append(gain)
            self.splice_flight.append(any(cap_floor_clearance(m, scratch, tip, self.floor) > .001
                                          for tip in self.tips))
        next_flight = self.plan["ticks"] * 2
        self.ticks_to_flight = np.zeros(self.plan["ticks"], dtype=int)
        for k in range(self.plan["ticks"] - 1, -1, -1):
            if self.splice_flight[k]:
                next_flight = k
            self.ticks_to_flight[k] = next_flight - k

    def splice_correction(self, k, q, v):
        m, d = self.model, self.data
        dt = HOLD * m.opt.timestep
        _, tip_load, _ = self.loads()
        both = min(tip_load) > 30.
        approach = min(1., self.ticks_to_flight[k] * dt / self.splice_blend) if self.splice_blend else 1.
        desired = approach if both else 0.
        rate = min(1., dt / self.splice_blend) if self.splice_blend else 1.
        self.splice_fraction += float(np.clip(desired - self.splice_fraction, -rate, rate))
        goal = q.copy()
        shift = d.geom_xpos[self.tips, :2].mean(axis=0) - self.splice_supports[k]
        for adr in self.free:
            goal[adr:adr + 2] += shift
        mujoco.mj_differentiatePos(m, self.error, 1., goal, d.qpos)
        self.splice_velocity += dt / (dt + self.velocity_filter) * (d.qvel - v - self.splice_velocity)
        state = np.r_[self.error, self.splice_velocity]
        gain = self.splice_schedule[k]
        if gain.shape[1] > len(state):
            state = np.r_[state, self.splice_integral]
            if both:
                self.splice_integral += dt * self.splice_fraction * self.error[3:5]
            else:
                self.splice_integral[:] = 0.
        correction = np.clip(-gain @ state, -self.cap, self.cap)
        if self.slew:
            step = self.slew * dt
            correction = self.splice_previous + np.clip(correction - self.splice_previous, -step, step)
        self.splice_previous = correction
        return correction

    def theta(self, time):
        return 0. if time >= self.end - 1e-9 else super().theta(time)

    def setpoint(self, time):
        recovery = self.handback
        if recovery is not None and recovery.mode == "state" and recovery.start_time is not None:
            if time < recovery.start_time + recovery.duration:
                return recovery.setpoint(time)
        return super().setpoint(time)

    def targets(self, policy=None):
        d, m = self.data, self.model
        if d.time == 0.:
            self.prev, self.handed = None, False
            self.plan_filtered[:] = 0.
            self.handoff_u = None
            self.capture_handoff = None
            if self.capture is not None:
                self.capture.reset()
            if self.handback is not None:
                self.handback.reset()
            if self.retime:
                self.plan_start = self.plan["start"]
                self.end = self.plan_start + self.plan["ticks"] * HOLD * m.opt.timestep
                self.retime_ticks, self.retime_pitch_error = 0, None
            if self.splice:
                self.splice_velocity[:] = 0.
                self.splice_integral[:] = 0.
                self.splice_previous[:] = 0.
                self.splice_fraction = 1.
        dt = HOLD * m.opt.timestep
        k = int(round((d.time - self.plan_start) / dt))
        if self.retime and self.retime_pitch_error is None and k == 1:
            # One sample after the kick: its instantaneous change is translational, not pitch rate.
            self.retime_pitch_error = float(d.qvel[4] - self.feedback_xs[1][1][4])
            self.retime_ticks = max(-4, min(4, round(self.retime_pitch_error / .05)))
            self.plan_start += self.retime_ticks * dt
            self.end += self.retime_ticks * dt
            k -= self.retime_ticks
        if 0 <= k < self.plan["ticks"]:
            q_n, v_n, p_n = self.feedback_xs[k]
            prev = p_n if self.prev is None else self.prev
            mujoco.mj_differentiatePos(m, self.dq, 1., q_n, d.qpos)
            if self.handback is not None:
                self.handback.track_memory(self.dq)
            dx = np.r_[self.dq, d.qvel - v_n, prev - p_n]
            filter_fore_aft(dx, self.plan_filtered, m.nv, HOLD * m.opt.timestep, self.fore_aft_filter)
            correction = np.clip(self.plan["gains"][k] @ dx, -self.cap, self.cap)
            if self.splice:
                standing = self.splice_correction(k, q_n, v_n)
                mix = self.splice_fraction
                correction = (1. - mix) * correction + mix * standing
            if self.recovery_knee_cap is not None:
                # Start after nominal replant and seating, preserving the launch and swing commands.
                fraction = float(np.clip((k * dt - .60) / .12, 0., 1.))
                fraction = fraction * fraction * (3. - 2. * fraction)
                cap = (1. - fraction) * self.cap + fraction * self.recovery_knee_cap
                correction[self.recovery_knees] = np.clip(correction[self.recovery_knees], -cap, cap)
            u = self.plan["us"][k] + correction
            if self.capture is not None:
                u = self.capture.correct(k, u)
            d.ctrl[:] = np.clip(u, *m.actuator_ctrlrange.T)
            self.prev = d.ctrl.copy()
            return
        if k >= self.plan["ticks"] and not self.handed:
            self.handed = True
            self.handoff_u = d.ctrl.copy()
            if self.handback is None:
                self.integral = np.zeros(2)
                self.filtered = d.qvel.copy()
            else:
                self.handback.start(self.handoff_u)
            if self.capture is not None:
                capture_point, _ = self.capture.geometry(d.qpos, d.qvel)
                tip_x = d.geom_xpos[self.tips, 0]
                self.capture_handoff = {
                    "tip_stagger_x_mm": float((tip_x[1] - tip_x[0]) * 1000.),
                    "capture_x_from_tip_midpoint_mm": float((capture_point[0] - tip_x.mean()) * 1000.),
                }
        previous = d.ctrl.copy() if self.handed and self.handback is not None else None
        super().targets(policy)
        if previous is not None and self.handback.mode == "tvlqr":
            self.handback.blend_tvlqr(previous)
        if self.retime_ticks > 0 and self.plan["start"] <= d.time < self.plan_start:
            self.prev = d.ctrl.copy()
        if self.handed and self.handoff_blend:
            mix = min(1., max(0., (d.time - self.end) / self.handoff_blend))
            mix = mix * mix * (3. - 2. * mix)
            d.ctrl[:] = (1. - mix) * self.handoff_u + mix * d.ctrl


def play(args):
    design, meta = read(args.controller), read(args.schedule)
    with open(args.plan, "rb") as f:
        plan = pickle.load(f)
    if args.shift:
        # timing robustness: start the plan `shift` ticks later (+) or earlier (-) than recorded
        plan = dict(plan, start=plan["start"] + args.shift * HOLD * .002)
    fore_aft_filter = args.fore_aft_filter
    if fore_aft_filter is None:
        stored_filter = plan.get("args", {}).get("fore_aft_filter", 0.)
        fore_aft_filter = float(stored_filter) if stored_filter not in (None, "None") else 0.
    gains = None
    if args.splice_gains:
        cache = read(args.splice_gains)
        from manifest import digest
        if (cache["plan_sha256"], cache["controller_sha256"], cache["schedule_sha256"]) != (
                digest(args.plan), digest(args.controller), digest(args.schedule)):
            raise ValueError("Splice gain cache does not match the plan, controller, and schedule")
        gains = {int(k): np.asarray(gain) for k, gain in cache["gains"].items()}
    capture = plan.get("capture")
    if args.capture_gain is not None:
        capture = (dict(gain=args.capture_gain, limit_m=args.capture_cap_mm / 1000.,
                        lead_ticks=args.capture_lead_ticks) if args.capture_gain > 0. else None)
    handback = args.handback or plan.get("handback")
    rig = Player(design, meta["knots"], plan, fore_aft_filter=fore_aft_filter, handoff_blend=args.handoff_blend,
                 splice=args.splice, splice_blend=args.splice_blend, splice_gains=gains, retime=args.retime,
                 capture=capture, handback=handback, recovery_knee_cap=args.recovery_knee_cap)
    m, d = rig.model, rig.data
    rows = []
    rest = []
    right_tip_xy = []
    left_tip_xy = []
    trace = [] if args.trace else None
    trace_actuators = ("left_hip_pitch", "left_knee", "left_ankle_pitch", "left_elbow",
                       "right_hip_pitch", "right_knee", "right_ankle_pitch", "right_elbow")
    trace_ids = [m.actuator(name).id for name in trace_actuators] if trace is not None else []

    def watch(arena, sample):
        time, _, foot_l, foot_r, tip_l, tip_r = sample
        if not rest and time >= plan["start"]:
            rest.extend([float(d.geom_xpos[rig.tips[1], 2]), d.geom_xpos[rig.tips[0], :2].copy()])
        z = float(d.geom_xpos[rig.tips[1], 2]) - rest[0] if rest else 0.
        drift = float(np.linalg.norm(d.geom_xpos[rig.tips[0], :2] - rest[1])) if rest else 0.
        rows.append((time, foot_l, foot_r, tip_l, tip_r, z, drift, math.degrees(math.acos(min(1., d.xmat[rig.body, 8])))))
        right_tip_xy.append(d.geom_xpos[rig.tips[1], :2].copy())
        left_tip_xy.append(d.geom_xpos[rig.tips[0], :2].copy())
        if trace is not None:
            up = d.xmat[rig.body].reshape(3, 3)[:, 2]
            k = int(round((time - m.opt.timestep - rig.plan_start) / (HOLD * m.opt.timestep)))
            in_plan = 0 <= k < plan["ticks"]
            reference = plan["us"][k][trace_ids] if in_plan else None
            trace.append({"time_s": round(float(time), 6), "plan_tick": k if in_plan else None,
                          "pitch_deg": math.degrees(math.atan2(up[0], up[2])),
                          "pitch_rate_rad_s": float(d.qvel[4]), "root_vx_m_s": float(d.qvel[0]),
                          "pelvis_height_m": float(d.qpos[2]),
                          "roll_deg": math.degrees(math.atan2(-up[1], up[2])),
                          "com_x_m": float(d.subtree_com[0, 0]), "tip_left_N": float(tip_l),
                          "tip_right_N": float(tip_r), "right_tip_clearance_m": z,
                          "shoe_left_N": float(foot_l), "shoe_right_N": float(foot_r),
                          "joint_rad": d.qpos[rig.joints[trace_ids]].tolist(),
                          "ctrl_rad": d.ctrl[trace_ids].tolist(),
                          "plan_feedforward_rad": reference.tolist() if in_plan else None})
            if rig.splice:
                k = int(round((time - plan["start"]) / (HOLD * m.opt.timestep)))
                if 0 <= k < plan["ticks"]:
                    trace[-1]["schedule_fraction"] = rig.splice_fraction

    seconds = plan["start"] + plan["ticks"] * HOLD * m.opt.timestep + 2.5
    result = rig.run(None, seconds, perturb=(0., 0.), observer=None) if False else None
    # run with an optional lateral kick at the plan start
    mujoco.mj_resetData(m, d)
    d.qpos[:] = rig.initial
    mujoco.mj_forward(m, d)
    fell = False
    frames, next_frame, renderer = [], 0., None
    if args.gif:
        from PIL import Image, ImageDraw, ImageFont
        font, small = ImageFont.load_default(size=19), ImageFont.load_default(size=14)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = [.06, 0., .8]
        camera.distance, camera.azimuth, camera.elevation = 3.6, -150., -6.
        renderer = mujoco.Renderer(m, width=720, height=480)
    for tick in range(round(seconds / m.opt.timestep)):
        if tick % HOLD == 0:
            if (args.kick or args.kick_x) and abs(d.time - plan["start"]) < 1e-9:
                d.qvel[1] += args.kick
                d.qvel[0] += args.kick_x
            rig.targets(None)
        mujoco.mj_step(m, d)
        if tick % HOLD:
            continue
        feet, tips, grounded = rig.loads()
        watch(rig, (d.time, 0., *feet, *tips))
        if renderer is not None and d.time >= max(next_frame, args.gif_from):
            slow = plan["start"] + .1 <= d.time < plan["start"] + 1.
            next_frame = d.time + 1 / 24 / (4 if slow else 1)
            renderer.update_scene(d, camera=camera)
            frame = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(frame)
            row = rows[-1]
            draw.rectangle((0, 0, frame.width, 58), fill="#17221e")
            phase = ("iLQR plan" if plan["start"] <= d.time < plan["start"] + plan["ticks"] * HOLD * m.opt.timestep
                     else "standing LQR (schedule)")
            draw.text((14, 6), f"Right pole lift and replant, {phase}" + ("   slow motion x4" if slow else ""), font=font, fill="#edf0e7")
            draw.text((14, 32), f"{d.time:.2f} s   tips {row[3]:.0f} / {row[4]:.0f} N   right tip clearance "
                      f"{1000 * max(row[5], 0):.1f} mm   footrests {row[1]:.0f} / {row[2]:.0f} N", font=small, fill="#c0d4c6")
            total = max(row[3] + row[4], 1.)
            x0, y0, w = 14, frame.height - 30, frame.width - 28
            draw.rectangle((x0, y0, x0 + w, y0 + 14), fill="#2a3531")
            draw.rectangle((x0, y0, x0 + int(w * row[3] / total), y0 + 14), fill="#36a083")
            draw.line((x0 + w // 2, y0 - 4, x0 + w // 2, y0 + 18), fill="#edf0e7", width=2)
            draw.text((x0, y0 - 18), f"left {row[3] / total:.0%}", font=small, fill="#edf0e7")
            draw.text((x0 + w - 74, y0 - 18), f"right {row[4] / total:.0%}", font=small, fill="#edf0e7")
            frames.append(frame)
        lean = math.degrees(math.acos(min(1., d.xmat[rig.body, 8])))
        if grounded or lean > 38. or not np.isfinite(d.qpos).all():
            fell = True
            break
    if renderer is not None:
        renderer.close()
        frames[0].save(args.gif, save_all=True, append_images=frames[1:], duration=42, loop=0)
    r = np.asarray(rows)
    t = r[:, 0]
    dt = HOLD * m.opt.timestep
    window = (t >= min(plan["start"], rig.plan_start)) & (t < rig.end)
    best = run = 0
    for ok in window & (r[:, 4] < 1.) & (r[:, 5] >= .003):
        run = run + 1 if ok else 0
        best = max(best, run)
    off = window & (r[:, 4] < 1.)
    # liftoffs = number of separate airborne stretches of the right tip
    stretches = int(np.sum(np.diff(off.astype(int)) == 1))
    share = r[:, 3] / np.maximum(r[:, 3] + r[:, 4], 1.)
    tail = t >= t[-1] - 2.
    smooth = np.convolve(share, np.ones(8) / 8, mode="same")
    summary = {"kick_m_s": args.kick, "kick_x_m_s": args.kick_x, "shift_ticks": args.shift, "fell": fell, "seconds": round(float(t[-1]), 3),
               "clear_3mm_longest_s": round(best * dt, 3), "airborne_stretches": stretches,
               "airborne_s": round(float(off.sum() * dt), 3), "max_clearance_mm": round(1000 * float(r[window, 5].max()), 1),
               "shoes_min_N": [round(float(r[window, 1].min()), 1), round(float(r[window, 2].min()), 1)],
               "left_tip_drift_mm": round(1000 * float(r[window, 6].max()), 1), "lean_peak_deg": round(float(r[:, 7].max()), 1),
               "share_end_range": [round(float(smooth[tail][4:-4].min()), 3), round(float(smooth[tail][4:-4].max()), 3)]
               if not fell else None}
    low = window & (r[:, 2] < 1.)
    summary["right_shoe_zero_ticks"] = int(low.sum())
    if args.retime:
        summary.update(retime_ticks=rig.retime_ticks, retime_pitch_error_rad_s=rig.retime_pitch_error)
    summary["right_shoe_zero_times"] = [round(float(x), 3) for x in t[low][:6]]
    # Seated (after the 2 ms trace of iter-5 showed a single-sample contact-point switch with 4.6 mm
    # overlap): no shoe below 1 N for >= 2 consecutive ticks anywhere, and no dropout at all during the descent
    # and the first 150 ms after the replant.
    longest = run = 0
    for ok in window & ((r[:, 1] < 1.) | (r[:, 2] < 1.)):
        run = run + 1 if ok else 0
        longest = max(longest, run)
    landed = np.flatnonzero(window & (r[:, 4] >= 1.) & (np.cumsum(off) > 0))
    touchdown = float(t[landed[0]]) if landed.size else math.inf
    summary["touchdown_s"] = touchdown if landed.size else None
    summary["landing_tip_offset_mm"] = ((right_tip_xy[landed[0]] - right_tip_xy[np.flatnonzero(window)[0]])
                                         * 1000.).round(2).tolist() if landed.size else None
    summary["landing_stagger_x_mm"] = (round(float((right_tip_xy[landed[0]][0] - left_tip_xy[landed[0]][0])
                                                  * 1000.), 2) if landed.size else None)
    if rig.capture is not None:
        summary["capture"] = {**capture, "nominal_lift_tick": rig.capture.lift_tick,
                              "nominal_land_tick": rig.capture.land_tick, "samples": rig.capture.trace,
                              "handoff": rig.capture_handoff}
    flight_start = float(t[np.flatnonzero(off)[0]]) if off.any() else math.inf
    critical = (t >= flight_start) & (t < touchdown + .15)
    summary["shoe_dropout_longest_ticks"] = longest
    summary["shoe_dropout_critical"] = bool((critical & ((r[:, 1] < 1.) | (r[:, 2] < 1.))).any())
    seated = longest < 2 and not summary["shoe_dropout_critical"]
    summary["seated"] = bool(seated)
    summary["pass"] = bool(not fell and summary["clear_3mm_longest_s"] >= .05 and stretches == 1
                           and seated and summary["left_tip_drift_mm"] <= 10.
                           and summary["share_end_range"] and .45 <= summary["share_end_range"][0]
                           and summary["share_end_range"][1] <= .55)
    print(json.dumps(summary), flush=True)
    if args.report:
        write(args.report, summary)
    if trace is not None:
        write(args.trace, {"plan_start_s": plan["start"], "rider_weight_N": rig.weight,
                           "actuators": trace_actuators, "samples": trace})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("optimize", "play"))
    parser.add_argument("--controller", type=Path, default=FOLDER.parent / "standing-lqr-grip3" / "lqr-controller.json")
    parser.add_argument("--schedule", type=Path, default=FOLDER.parent / "weight-transfer" / "schedule-left-grip3-fine.json")
    parser.add_argument("--plan", type=Path, default=FOLDER / "ilqr-plan.pkl")
    parser.add_argument("--init", type=Path, help="optimize: warm-start controls from a saved plan")
    parser.add_argument("--flight", type=int, default=5, help="ticks of required >= 3 mm clearance")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--clear-weight", type=float, default=20.)
    parser.add_argument("--clear-target", type=float, default=.003, help="m above the loaded resting tip height")
    parser.add_argument("--pitch-weight", type=float, default=0., help="extra signed torso-pitch cost, scaled by 10 degrees")
    parser.add_argument("--fore-aft-weight", type=float, default=0., help="whole-rig CoM fore-aft cost relative to the tip midpoint, scaled by 50 mm")
    parser.add_argument("--pitch-rate-weight", type=float, default=0., help="rider pitch rate cost, scaled by 1 rad/s")
    parser.add_argument("--replant-weight", type=float, default=0.,
                        help="cost for right tip rising after replant, scaled by 3 mm")
    parser.add_argument("--settle-weight", type=float, default=0.,
                        help="penalize rider horizontal and angular velocity before handoff to standing")
    parser.add_argument("--feedback-mu", type=float,
                        help="regularization for final playback gains, or a regularization floor with robust selection")
    parser.add_argument("--robust-kick-x", type=float, default=0.,
                        help="score line-search candidates on nominal and both fore-aft starts of this magnitude")
    parser.add_argument("--robust-directions", action="store_true",
                        help="also propose shared updates using local directions from both perturbed starts")
    parser.add_argument("--max-rejects", type=int, default=10, help="stop after this many consecutive rejected iterations")
    parser.add_argument("--fore-aft-filter", type=float,
                        help="seconds of filtering on rider fore-aft and pitch velocity errors")
    parser.add_argument("--handoff-blend", type=float, default=0.,
                        help="play: seconds to blend from the last iLQR command into standing control")
    parser.add_argument("--handback", choices=("state", "tvlqr"), help="play: structured transition to centered standing")
    parser.add_argument("--recovery-knee-cap", type=float,
                        help="play: cap both knee feedback corrections starting 0.60 s into the plan")
    parser.add_argument("--kick", type=float, default=0.)
    parser.add_argument("--kick-x", type=float, default=0., help="fore-aft rider velocity added at the plan start")
    parser.add_argument("--shift", type=int, default=0, help="start the plan this many 12 ms ticks later (-: earlier)")
    parser.add_argument("--retime", action="store_true", help="play: choose a phase offset (up to four ticks) from early pitch-rate error")
    parser.add_argument("--capture-gain", type=float, help="play: capture-point swing placement gain (0 disables)")
    parser.add_argument("--capture-cap-mm", type=float, default=20., help="limit on the requested horizontal offset, mm")
    parser.add_argument("--capture-lead-ticks", type=int, default=0, help="start placement this many ticks before nominal flight")
    parser.add_argument("--dry", action="store_true", help="optimize: only check the seed replay")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--trace", type=Path, help="play: save per-tick posture and tip loads as JSON")
    parser.add_argument("--splice", action="store_true", help="play: blend in standing feedback in double support")
    parser.add_argument("--splice-blend", type=float, default=.048, help="play: splice ramp duration in seconds")
    parser.add_argument("--splice-gains", type=Path, help="play: use cached nominal-state gains in double support")
    parser.add_argument("--gif", type=Path)
    parser.add_argument("--gif-from", type=float, default=6.5, help="first rendered time, s")
    args = parser.parse_args()
    weights_to_check = (args.pitch_weight, args.fore_aft_weight, args.pitch_rate_weight,
                        args.replant_weight, args.settle_weight, args.robust_kick_x)
    if (args.iterations < 0 or args.max_rejects < 1
            or not all(math.isfinite(w) and w >= 0 for w in weights_to_check)
            or args.robust_directions and not args.robust_kick_x
            or not math.isfinite(args.splice_blend) or args.splice_blend < 0 or args.splice_gains and not args.splice
            or not math.isfinite(args.handoff_blend) or args.handoff_blend < 0
            or args.handback is not None and args.handoff_blend
            or args.recovery_knee_cap is not None and
            (not math.isfinite(args.recovery_knee_cap) or not 0. < args.recovery_knee_cap <= .3)
            or args.capture_gain is not None and (not math.isfinite(args.capture_gain) or args.capture_gain < 0.)
            or not math.isfinite(args.capture_cap_mm) or args.capture_cap_mm <= 0. or args.capture_lead_ticks < 0
            or args.fore_aft_filter is not None and (not math.isfinite(args.fore_aft_filter) or args.fore_aft_filter < 0)
            or args.feedback_mu is not None and (not math.isfinite(args.feedback_mu) or args.feedback_mu <= 0)):
        parser.error("invalid optimization iteration count, weight, or feedback regularization")
    (optimize if args.mode == "optimize" else play)(args)


if __name__ == "__main__":
    main()
