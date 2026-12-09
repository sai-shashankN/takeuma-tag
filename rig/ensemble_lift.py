"""Refine a warm-start lift's shared command tape through an ensemble of feedback rollouts."""

import argparse
import math
from pathlib import Path
import pickle
import time

import mujoco
import numpy as np

from ilqr_lift import COST, FOLDER, HOLD, Problem, TICKS, flight_ticks, save_plan, setup
from tvlqr_lift import tick_dynamics
from weight_transfer import ScheduledShift


def basis_for(ticks, stride):
    knots = np.r_[np.arange(0, ticks - 1, stride), ticks - 1]
    return np.column_stack([np.interp(np.arange(ticks), knots, unit) for unit in np.eye(len(knots))])


class RecoveryTail(ScheduledShift):
    def theta(self, time):
        return 0.

    def loss(self, state, commands, warm, start, seconds):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], _ = state
        d.ctrl[:], d.qacc_warmstart[:], d.time = commands, warm, start
        mujoco.mj_forward(m, d)
        self.integral, self.filtered, self.scheduled = np.zeros(2), d.qvel.copy(), True
        self.previous = np.zeros(m.nu)
        dt = HOLD * m.opt.timestep
        cost = 0.
        for tick in range(round(seconds / dt)):
            self.targets(None)
            for _ in range(HOLD):
                mujoco.mj_step(m, d)
            _, (left, right), _ = self.loads()
            up = np.clip(d.xmat[self.body, 8], -1., 1.)
            tilt = max(0., math.acos(up) - math.radians(8.)) / math.radians(10.)
            share = left / max(left + right, 1.)
            unbalanced = max(0., abs(share - .5) - .05) / .15
            cost += dt * (200. * tilt ** 2 + self.share_weight * unbalanced ** 2) * min(1., (tick + 1) / 8)
        return cost

    def gradient(self, state, commands, warm, start, seconds):
        m = self.model
        nv = m.nv
        q, v, prev = state
        residual = np.zeros(2 * nv)
        # Concentrate the recovery Jacobian on rider translation and attitude.
        for i in range(12):
            q1, q2, v1, v2 = q.copy(), q.copy(), v.copy(), v.copy()
            eps = 2e-4
            if i < 6:
                direction = np.zeros(nv)
                direction[i] = 1.
                mujoco.mj_integratePos(m, q1, direction, eps)
                mujoco.mj_integratePos(m, q2, direction, -eps)
                column = i
            else:
                v1[i - 6] += eps
                v2[i - 6] -= eps
                column = nv + i - 6
            a = self.loss((q1, v1, prev), commands, warm, start, seconds)
            b = self.loss((q2, v2, prev), commands, warm, start, seconds)
            residual[column] = (a - b) / (2 * eps)
        return residual


def rollout_cases(problem, tape, gains, reference, kicks, recovery=None, tail=0., capture=None):
    runs, costs = [], []
    for x, y in kicks:
        run = problem.rollout(tape, gains, reference, kick_x=x, kick_y=y, feedback_cap=.3, capture=capture)
        if run is None:
            return None, [math.inf]
        warm = problem.d.qacc_warmstart.copy()
        runs.append((*run, warm, capture.active_ticks.copy() if capture else ()))
        recovery_cost = recovery.loss(run[0][-1], run[1][-1], warm, problem.d.time, tail) if recovery else 0.
        costs.append(problem.total(*run[:2]) + recovery_cost)
    return runs, costs


def shared_gradient(problem, tape, gains, reference, runs, recovery=None, tail=0., capture=None):
    """Adjoint of the summed objective through each capped closed-loop rollout."""
    m = problem.m
    nv, nu, ticks = m.nv, m.nu, len(tape)
    dt = HOLD * m.opt.timestep
    scratch = mujoco.MjData(m)
    dx = np.zeros(nv)
    gradient = np.zeros_like(tape)
    for states, commands, warms, warm_end, capture_ticks in runs:
        _, terminal_error = problem.terminal(*states[-1][:2])
        terminal_gradient = 2 * problem.terminal_p @ terminal_error
        if recovery:
            terminal_gradient += recovery.gradient(states[-1], commands[-1], warm_end, problem.t0 + ticks * dt, tail)
        adjoint = np.r_[terminal_gradient, np.zeros(nu)]
        for k in range(ticks - 1, -1, -1):
            q, v, prev = states[k]
            q_ref, v_ref, prev_ref = reference[k]
            mujoco.mj_differentiatePos(m, dx, 1., q_ref, q)
            raw = gains[k] @ np.r_[dx, v - v_ref, prev - prev_ref]
            command = tape[k] + np.clip(raw, -.3, .3)
            active = (command > problem.lo) & (command < problem.hi)
            if k in capture_ticks:
                final_active = (commands[k] > problem.lo) & (commands[k] < problem.hi)
                active &= final_active
            feedback = ((np.abs(raw) < .3) & active)[:, None] * gains[k]
            if k in capture_ticks:
                indices = capture.indices
                feedback[indices, :2 * nv] += final_active[indices, None] * capture.derivative(k, q, v)
            a, b = tick_dynamics(m, scratch, q, v, commands[k], warms[k], problem.t0 + k * dt)
            r, jx, ju = problem.residual_jacobians(k, states[k], commands[k])
            u_grad = 2 * ju.T @ r + b.T @ adjoint[:2 * nv] + adjoint[2 * nv:]
            gradient[k] += active * u_grad
            adjoint = 2 * jx.T @ r + np.r_[a.T @ adjoint[:2 * nv], np.zeros(nu)] + feedback.T @ u_grad
    return gradient


def train(args):
    if args.plan.exists() or args.plan.resolve() == args.init.resolve():
        raise FileExistsError("Use a new output plan")
    design, schedule, rig, q_c, p = setup(args)
    with args.init.open("rb") as stream:
        seed = pickle.load(stream)
    problem = Problem(rig, design, rig.tape, [], q_c, p, pitch_weight=args.pitch_weight,
                      fore_aft_weight=args.fore_aft_weight)
    problem.flight = flight_ticks(rig.tape, problem.rest_z, rig, 5)
    problem.clear_target = .006
    COST["clearance"] = (2000., COST["clearance"][1])
    reference = seed.get("feedback_xs", seed["xs"])
    problem.u_before = reference[0][2].copy()
    gains = np.asarray(seed["gains"])
    base = np.asarray(seed["us"])
    if base.shape != problem.seed_u.shape or seed["start"] != problem.t0:
        raise ValueError("The warm start does not match the current recorded rig and schedule")
    extras = {}
    capture = None
    if args.capture_gain:
        from capture_placement import CapturePlacement
        config = dict(gain=args.capture_gain, limit_m=args.capture_cap_mm / 1000., lead_ticks=0)
        capture_reference = seed.get("capture_reference", {key: seed[key] for key in ("xs", "us", "start")})
        capture = CapturePlacement(rig, capture_reference, HOLD, **config, record=False)
        extras.update(capture=config, capture_reference=capture_reference)
    kicks = [(0., 0.), (-.01, 0.), (.01, 0.)]
    if args.diagonal:
        kicks.append((.01, .01))
    recovery = RecoveryTail(design, .125, schedule["knots"]) if args.tail else None
    if recovery:
        recovery.share_weight = args.tail_share_weight
    basis = basis_for(TICKS, args.stride)
    tape = base.copy()
    runs, costs = rollout_cases(problem, tape, gains, reference, kicks, recovery, args.tail, capture)
    if runs is None:
        raise ValueError("Warm start could not roll out all ensemble starts")
    history = []
    rejected, radius = 0, .035
    print(f"initial outcome {np.round(costs, 3)}, sum {sum(costs):.4f}", flush=True)
    while len(history) < args.iterations and rejected < 3:
        began = time.monotonic()
        grad = basis.T @ shared_gradient(problem, tape, gains, reference, runs, recovery, args.tail, capture)
        peak = np.max(np.abs(grad))
        if not np.isfinite(peak) or peak <= 0:
            print("No finite shared descent direction", flush=True)
            break
        step = -basis @ (grad / peak)
        for scale in (1., .5, .25, .1, .03, .01):
            target = np.clip(tape + radius * scale * step, problem.lo, problem.hi)
            candidate, trial_costs = rollout_cases(problem, target, gains, reference, kicks, recovery, args.tail, capture)
            if candidate is not None and sum(trial_costs) < sum(costs):
                tape, runs, costs = target, candidate, trial_costs
                history.append({"iteration": len(history) + 1, "cost": sum(costs), "cases": costs,
                                "step": radius * scale})
                rejected = 0
                print(f"accepted {len(history)}: {np.round(costs, 3)}, sum {sum(costs):.4f}, "
                      f"{time.monotonic() - began:.0f} s", flush=True)
                if capture:
                    snapshot = args.plan.with_stem(f"{args.plan.stem}-iter{len(history)}")
                    if snapshot.exists():
                        raise FileExistsError(snapshot)
                    saved_args = argparse.Namespace(**{**vars(args), "plan": snapshot})
                    save(saved_args, problem, runs[0][0], tape, gains, sum(costs), history, reference, kicks, extras)
                else:
                    save(args, problem, runs[0][0], tape, gains, sum(costs), history, reference, kicks, extras)
                break
        else:
            rejected += 1
            radius *= .35
            print(f"rejected {rejected}: radius {radius:g}, {time.monotonic() - began:.0f} s", flush=True)
    save(args, problem, runs[0][0], tape, gains, sum(costs), history, reference, kicks, extras)


def save(args, problem, states, tape, gains, total, history, reference, kicks, extras):
    save_plan(args, problem, states, tape, gains, total, history,
              extra={"feedback_xs": reference, "ensemble_kicks": kicks, **extras})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--controller", type=Path, default=FOLDER.parent / "standing-lqr-grip3" / "lqr-controller.json")
    parser.add_argument("--schedule", type=Path, default=FOLDER.parent / "weight-transfer" / "schedule-left-grip3-fine.json")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--stride", type=int, default=8, help="ticks between shared command update knots")
    parser.add_argument("--pitch-weight", type=float, default=25.)
    parser.add_argument("--fore-aft-weight", type=float, default=10.)
    parser.add_argument("--diagonal", action="store_true")
    parser.add_argument("--tail", type=float, default=0., help="include this many seconds of standing handback in the objective")
    parser.add_argument("--tail-share-weight", type=float, default=25., help="cost weight for uneven tip loads during handback")
    parser.add_argument("--capture-gain", type=float, default=0., help="include flight-only capture placement in rollouts")
    parser.add_argument("--capture-cap-mm", type=float, default=20.)
    args = parser.parse_args()
    if (not 0 <= args.iterations <= 20 or args.stride < 1
            or not all(math.isfinite(value) and value >= 0 for value in
                       (args.tail, args.tail_share_weight, args.capture_gain))
            or not math.isfinite(args.capture_cap_mm) or args.capture_cap_mm <= 0.):
        parser.error("Use 0–20 iterations, a positive stride and capture cap, and nonnegative finite weights")
    train(args)


if __name__ == "__main__":
    main()
