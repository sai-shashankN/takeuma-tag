"""Measured-state, short-horizon iLQR for the right-stilt lift."""

import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import mujoco
import numpy as np

import ilqr_lift
from ilqr_lift import FOLDER, HOLD, Player, Problem, dare_p
from tvlqr_lift import cost as standing_cost
from weight_transfer import ScheduledShift, smooth


DEFAULT_PLAN = FOLDER / "ilqr-lift-replant-01.pkl"
DEFAULT_CONTROLLER = FOLDER.parent / "standing-lqr-grip3/lqr-controller.json"
DEFAULT_SCHEDULE = FOLDER.parent / "weight-transfer/schedule-left-grip3-fine.json"


def tick_jacobian(model, data, qpos, qvel, control, warm, start):
    """Compose one-sided MuJoCo dynamics derivatives across the six actual substeps."""
    data.qpos[:], data.qvel[:], data.ctrl[:] = qpos, qvel, control
    data.qacc_warmstart[:], data.time = warm, start
    mujoco.mj_forward(model, data)
    n = 2 * model.nv
    f_x, f_u = np.eye(n), np.zeros((n, model.nu))
    a, b = np.empty_like(f_x), np.empty_like(f_u)
    for _ in range(HOLD):
        mujoco.mjd_transitionFD(model, data, 1e-6, False, a, b, None, None)
        f_x, f_u = a @ f_x, a @ f_u + b
        mujoco.mj_step(model, data)
    return f_x, f_u


def terminal_cost(rig, schedule):
    model = rig.model
    q, u = rig.k_q[0], rig.k_u[0]
    nv = model.nv
    scratch = mujoco.MjData(model)
    a, b = tick_jacobian(model, scratch, q, np.zeros(nv), u, np.zeros(nv), 0.)
    qmat = standing_cost(rig, q, schedule["design"], schedule["lateral_weight"],
                         schedule["com_sway_weight"])
    _, p = dare_p(a, b, qmat, np.eye(model.nu) * schedule["design"]["effort_weight"])
    # Match Run 2's terminal normalization.
    return p * (ilqr_lift.COST["tilt"][0] * .5 / ilqr_lift.COST["tilt"][1] ** 2) / max(p[3, 3], 1e-9)


class Horizon(Problem):
    def __init__(self, rig, schedule, plan, settings):
        model = rig.model
        cost_seed = [(plan["start"] + k * HOLD * model.opt.timestep, q, v, u, np.zeros(model.nv))
                     for k, ((q, v, _), u) in enumerate(zip(plan["xs"], plan["us"]))]
        super().__init__(rig, schedule["design"], cost_seed, plan["flight"], rig.k_q[0],
                         terminal_cost(rig, schedule))
        self.clear_target = .006
        self.limit = float(settings.feedback_cap)
        self.horizon, self.stride, self.iterations = settings.horizon, settings.stride, settings.iterations
        self.reuse = settings.reuse
        self.dt = HOLD * model.opt.timestep
        self.solve_count = 0
        self.cache = {}
        self.tape = None
        self.centred_control = rig.k_u[0]
        self.centre_tick = None

    def seed(self, first, last):
        stored = self.seed_u[first:last]
        extra = np.repeat(self.centred_control[None, :], last - first - len(stored), axis=0)
        commands = np.concatenate((stored, extra))
        if self.centre_tick is not None:
            blend = np.clip((np.arange(first, last) - self.centre_tick) * self.dt / .25, 0., 1.)
            blend = (blend * blend * (3. - 2. * blend))[:, None]
            commands += blend * (self.centred_control - commands)
        return commands

    def residual(self, k, q, v, prev, u):
        r = super().residual(min(k, len(self.seed_u) - 1), q, v, prev, u)
        if k >= len(self.seed_u) or self.centre_tick is not None and k > self.centre_tick:
            dtw = (self.dt * ilqr_lift.COST["seed"][0]) ** .5 / ilqr_lift.COST["seed"][1]
            r[-2 * self.nu:-self.nu] = dtw * (u - self.seed(k, k + 1)[0])
        return r

    def rollout_window(self, snapshot, tape, nominal=None, gains=None, step=None, alpha=0.):
        m, d = self.m, self.d
        q, v, prev, warm, start = snapshot
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.ctrl[:] = q, v, prev
        d.qacc_warmstart[:], d.time = warm, start
        mujoco.mj_forward(m, d)
        states, controls, warms = [], [], []
        score = 0.
        err = np.zeros(m.nv)
        for j, feedforward in enumerate(tape):
            x = (d.qpos.copy(), d.qvel.copy(), prev.copy())
            states.append(x)
            warms.append(d.qacc_warmstart.copy())
            u = feedforward.copy()
            if gains is not None:
                q_n, v_n, p_n = nominal[j]
                mujoco.mj_differentiatePos(m, err, 1., q_n, x[0])
                correction = gains[j] @ np.r_[err, x[1] - v_n, prev - p_n]
                u += alpha * step[j] + np.clip(correction, -self.limit, self.limit)
            u = np.clip(u, self.lo, self.hi)
            controls.append(u)
            residual = self.residual(self.k + j, *x, u)
            score += residual @ residual
            d.ctrl[:] = u
            for _ in range(HOLD):
                mujoco.mj_step(m, d)
            if not np.isfinite(d.qpos).all():
                raise RuntimeError("Nonfinite predicted trajectory")
            prev = u
        states.append((d.qpos.copy(), d.qvel.copy(), prev.copy()))
        score += self.terminal(*states[-1][:2])[0]
        return states, np.asarray(controls), warms, float(score)

    def sweep(self, rollout, start, refresh):
        states, commands, warms, _ = rollout
        nv, nu = self.nv, self.nu
        n = 2 * nv + nu
        _, endpoint_error = self.terminal(*states[-1][:2])
        vx = np.r_[2 * self.terminal_p @ endpoint_error, np.zeros(nu)]
        vxx = np.zeros((n, n))
        vxx[:2 * nv, :2 * nv] = 2 * self.terminal_p
        gains, step = [None] * self.horizon, [None] * self.horizon
        for j in range(self.horizon - 1, -1, -1):
            key = self.k + j
            q, v, _ = states[j]
            if refresh or key not in self.cache:
                self.cache[key] = tick_jacobian(self.m, self.scratch, q, v, commands[j], warms[j],
                                                start + j * self.dt)
            a, b = self.cache[key]
            f_x = np.zeros((n, n))
            f_x[:2 * nv, :2 * nv] = a
            f_u = np.vstack((b, np.eye(nu)))
            r, jx, ju = self.residual_jacobians(key, states[j], commands[j])
            qx = 2 * jx.T @ r + f_x.T @ vx
            qu = 2 * ju.T @ r + f_u.T @ vx
            qxx = 2 * jx.T @ jx + f_x.T @ vxx @ f_x
            qux = 2 * ju.T @ jx + f_u.T @ vxx @ f_x
            quu = 2 * ju.T @ ju + f_u.T @ vxx @ f_u
            fit = -np.linalg.solve(quu + .05 * np.eye(nu), np.c_[qu, qux])
            step[j], gain = fit[:, 0], fit[:, 1:]
            gains[j] = gain
            vx = qx + gain.T @ quu @ step[j] + gain.T @ qu + qux.T @ step[j]
            vxx = qxx + gain.T @ quu @ gain + gain.T @ qux + qux.T @ gain
            vxx = .5 * (vxx + vxx.T)
        return np.asarray(gains), np.asarray(step)

    def solve(self, k, data, previous):
        self.k = k
        begin = time.perf_counter()
        if self.tape is None:
            warm = self.seed(k, k + self.horizon)
        else:
            tail = self.seed(k + self.horizon - self.stride, k + self.horizon)
            warm = np.concatenate((self.tape[self.stride:], tail))
        snapshot = (data.qpos.copy(), data.qvel.copy(), previous.copy(),
                    data.qacc_warmstart.copy(), float(data.time))
        nominal = self.rollout_window(snapshot, warm)
        initial_cost = nominal[3]
        self.cache = {i: jac for i, jac in self.cache.items() if i >= k}
        for iteration in range(self.iterations):
            refresh = self.solve_count % self.reuse == 0 or iteration > 0
            gains, step = self.sweep(nominal, snapshot[-1], refresh)
            for alpha in (1., .5, .25, .1, .05, .02):
                trial = self.rollout_window(snapshot, nominal[1], nominal[0], gains, step, alpha)
                if trial[3] < nominal[3]:
                    nominal = trial
                    break
            else:
                break
        self.states, self.tape, _, final_cost = nominal
        self.gains = gains
        self.solve_count += 1
        return {"tick": k, "t_s": float(data.time), "initial_cost": initial_cost,
                "cost": final_cost, "wall_s": time.perf_counter() - begin}


class RecedingPlayer(Player):
    def __init__(self, design, knots, plan, schedule, settings):
        super().__init__(design, knots, plan)
        self.settings = settings
        self.events, self.solves = {}, []
        self.period = HOLD * self.model.opt.timestep
        self.mpc = Horizon(self, schedule, plan, settings)
        self.return_angle = 0.
        self.compensation = None
        self.return_started = False
        self.initial_z = None

    def theta(self, time):
        start = self.events.get("schedule_return")
        if start is not None:
            return self.return_angle * (1. - smooth((time - start) / 2.))
        return ScheduledShift.theta(self, time)

    def start_return(self, timestamp, tip_loads):
        self.events["schedule_return"] = timestamp
        share = tip_loads[0] / max(sum(tip_loads), 1.)
        shares = [float(k.get("left_tip_share", .5)) for k in self.knots]
        self.return_angle = -float(np.interp(share, shares, self.thetas))
        self.events["return_left_share"] = share
        self.events["return_theta_rad"] = self.return_angle
        previous = self.data.ctrl.copy()
        ScheduledShift.targets(self)
        self.compensation = previous - self.data.ctrl
        self.data.ctrl[:] = previous

    def targets(self, policy=None):
        d, m = self.data, self.model
        k = round((d.time - self.plan_start) / self.period)
        if k < 0:
            return ScheduledShift.targets(self, policy)

        _, tips, _ = self.loads()
        height = float(d.geom_xpos[self.tips[1], 2])
        if self.initial_z is None:
            self.initial_z = height
            self.last_command = d.ctrl.copy()
        if "liftoff" not in self.events and tips[1] < 1. and height - self.initial_z >= .003:
            self.events["liftoff"] = float(d.time)
        elif "liftoff" in self.events and "touchdown" not in self.events and tips[1] >= 30.:
            self.events["touchdown"] = float(d.time)
        touchdown = self.events.get("touchdown")
        if "schedule_return" in self.events:
            ScheduledShift.targets(self, policy)
            mix = 1. - smooth((d.time - self.events["schedule_return"]) / .25)
            d.ctrl[:] = np.clip(d.ctrl + mix * self.compensation, *m.actuator_ctrlrange.T)
            return
        centre_at = touchdown + self.settings.post_touchdown if touchdown is not None else float("inf")
        if self.settings.keep_centred and d.time >= centre_at - 1e-9 and self.mpc.centre_tick is None:
            self.mpc.centre_tick = k
            self.events["mpc_centered_reference"] = float(d.time)
        if d.time >= centre_at + self.settings.keep_centred - 1e-9 or touchdown is None and k >= self.plan["ticks"]:
            self.start_return(float(d.time), tips)
            return

        if k % self.settings.stride == 0:
            result = self.mpc.solve(k, d, self.last_command)
            self.solves.append(result)
            if len(self.solves) % 5 == 0:
                print(f"solve {len(self.solves)} at {d.time:.3f}s, objective {result['cost']:.3f}", flush=True)
        j = k - self.mpc.k
        q, v, previous = self.mpc.states[j]
        mujoco.mj_differentiatePos(m, self.dq, 1., q, d.qpos)
        error = np.r_[self.dq, d.qvel - v, self.last_command - previous]
        du = np.clip(self.mpc.gains[j] @ error, -self.mpc.limit, self.mpc.limit)
        d.ctrl[:] = np.clip(self.mpc.tape[j] + du, *m.actuator_ctrlrange.T)
        self.last_command = d.ctrl.copy()
        # Track velocity continuously during MPC before returning to the scheduled law.
        if self.velocity_filter:
            weight = self.period / (self.period + self.velocity_filter)
            self.filtered += weight * (d.qvel - self.filtered)


def settings_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    p.add_argument("--controller", type=Path, default=DEFAULT_CONTROLLER)
    p.add_argument("--schedule", type=Path, default=DEFAULT_SCHEDULE)
    p.add_argument("--horizon", type=int, choices=range(40, 61), default=40)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--iterations", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--reuse", type=int, choices=(1, 2), default=2)
    p.add_argument("--post-touchdown", type=float, default=.5)
    p.add_argument("--keep-centred", type=float, default=0., help="Seconds to retain MPC on knot zero after the shift")
    p.add_argument("--feedback-cap", type=float, default=.3)
    p.add_argument("--kick-x", type=float, default=0.)
    p.add_argument("--kick", type=float, default=0.)
    p.add_argument("--shift", type=int, default=0)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--gif", type=Path)
    return p


def main():
    parser = settings_parser()
    args = parser.parse_args()
    if (not 1 <= args.stride <= args.horizon or args.post_touchdown <= 0 or args.feedback_cap <= 0
            or args.keep_centred < 0):
        parser.error("Require a positive stride within the horizon, feedback cap, and post-touchdown duration")
    for file in (args.report, args.trace, args.gif):
        if file is not None and file.exists():
            parser.error(f"Refusing to overwrite {file}")
        if file is not None:
            file.parent.mkdir(parents=True, exist_ok=True)

    schedule = ilqr_lift.read(args.schedule)
    primary = args.report.with_name(args.report.stem + "-play.json")
    if primary.exists():
        parser.error(f"Refusing to overwrite {primary}")
    instance = None

    def build(design, knots, plan, **unused):
        nonlocal instance
        instance = RecedingPlayer(design, knots, plan, {**schedule, "design": design}, args)
        return instance

    raw_play = SimpleNamespace(**{**vars(args), "report": primary}, retime=False, handback=None,
                               fore_aft_filter=None, handoff_blend=0., splice=False, splice_blend=.048,
                               splice_gains=None, capture_gain=None, recovery_knee_cap=None, gif_from=7.9)
    before = time.perf_counter()
    old_player = ilqr_lift.Player
    old_clearance = ilqr_lift.COST["clearance"]
    try:
        ilqr_lift.Player = build
        ilqr_lift.COST["clearance"] = (2000., old_clearance[1])
        ilqr_lift.play(raw_play)
    finally:
        ilqr_lift.Player = old_player
        ilqr_lift.COST["clearance"] = old_clearance
    report = json.loads(primary.read_text(encoding="utf-8"))
    report.update(wall_s=round(time.perf_counter() - before, 3),
                  settings={k: getattr(args, k) for k in ("horizon", "stride", "iterations", "reuse",
                                                          "post_touchdown", "keep_centred", "feedback_cap")},
                  events=instance.events, solves=instance.solves)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
