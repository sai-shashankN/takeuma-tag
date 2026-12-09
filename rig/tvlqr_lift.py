"""Time-varying LQR along a recorded pole lift and replant (escalation step (a)).

The scripted lift (pole_lift.py) survived only one setting: push 0.02 rad, planned 30 mm. After the replant
the right tip unloaded again even with every reference held constant, so the post-replant state is not an
equilibrium that one gain can hold. Here that surviving rollout becomes the nominal trajectory:

1. record: run the surviving setting and store the full state and motor command at every control tick from
   the liftoff command until `after` seconds past the end of the release;
2. linearize: at every tick, finite-difference the dynamics over the six physics steps of that tick (exact
   composition along the recorded substeps, not a zero-order hold around one point);
3. Riccati backwards from the standing cost-to-go at the end of the window, with the standing LQR weights
   (plus the rider-vs-poles lateral and centre-of-mass sway terms at each tick's pose);
4. run: during the window, u = u_nominal(k) - K(k) * (x - x_nominal(k)), with k counted from this run's own
   liftoff command, so a different push or gate timing is tracked back onto the nominal.

    python rig/tvlqr_lift.py build
    python rig/tvlqr_lift.py test --push 0.015 0.02 0.025 0.03
"""

import argparse
import json
import math
import pickle
from pathlib import Path

import mujoco
import numpy as np

from continuous_train import read
from pole_lift import FOLDER, PoleLift, SHIFT_FOLDER, trial
from standing_lqr import FOLDER as LQR_FOLDER, HOLD, weights

NOMINAL = dict(amount=.125, clearance=.01, push=.02, extra=.02, release=.3, hold_after=0., grip_follow=False,
               pause_load=0., decay_from="settled_timer", push_fall=.6, done_needs_load=False)


class Recorder(PoleLift):
    def __init__(self, *a, after=.6, **kw):
        super().__init__(*a, **kw)
        self.after, self.tape = after, []

    def targets(self, policy=None):
        super().targets(policy)
        d = self.data
        end = self.lift_end + self.after if math.isfinite(self.lift_end) else math.inf
        if self.phase != "wait" and d.time < end:
            self.tape.append((d.time, d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.qacc_warmstart.copy()))


def tick_dynamics(m, scratch, qpos, qvel, ctrl, warm, time):
    """Discrete dynamics over one control tick (HOLD physics steps), composed along the actual substeps."""
    n = 2 * m.nv
    scratch.qpos[:], scratch.qvel[:], scratch.ctrl[:], scratch.qacc_warmstart[:] = qpos, qvel, ctrl, warm
    scratch.time = time
    mujoco.mj_forward(m, scratch)
    a_hold, b_hold = np.eye(n), np.zeros((n, m.nu))
    a, b = np.zeros((n, n)), np.zeros((n, m.nu))
    for _ in range(HOLD):
        mujoco.mjd_transitionFD(m, scratch, 1e-6, True, a, b, None, None)
        b_hold = a @ b_hold + b
        a_hold = a @ a_hold
        mujoco.mj_step(m, scratch)
    return a_hold, b_hold


def cost(rig, qpos, design, lateral, sway):
    m = rig.model
    q = weights(m, design["tilt_weight"])
    c = np.zeros(2 * m.nv)
    c[1], c[23], c[29] = 1., -.5, -.5  # rider vs mean pole base, lateral
    q += lateral * np.outer(c, c)
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    mujoco.mj_forward(m, d)
    jac_com, jac_tip, tips = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacSubtreeCom(m, d, jac_com, rig.body)
    for tip in rig.tips:
        mujoco.mj_jacGeom(m, d, jac_tip, None, tip)
        tips += .5 * jac_tip
    c = np.zeros(2 * m.nv)
    c[:m.nv] = (jac_com - tips)[1]
    q += sway * np.outer(c, c)
    return q


def build(design, knots, schedule_meta, path, after=.6, log=print):
    rig = Recorder(design, knots, after=after, **NOMINAL)
    result = rig.run(None, 14.)
    log(f"nominal run: fell={result['fell']} events={rig.events} ticks recorded={len(rig.tape)}")
    m = rig.model
    scratch = mujoco.MjData(m)
    lateral, sway = schedule_meta.get("lateral_weight", 0.), schedule_meta.get("com_sway_weight", 0.)
    r = np.eye(m.nu) * design["effort_weight"]
    dyn, costs = [], []
    for k, (time, qpos, qvel, ctrl, warm) in enumerate(rig.tape):
        dyn.append(tick_dynamics(m, scratch, qpos, qvel, ctrl, warm, time))
        costs.append(cost(rig, qpos, design, lateral, sway))
        if k % 20 == 0:
            log(f"  linearized tick {k}/{len(rig.tape)} at {time:.3f} s")
    # terminal cost-to-go: steady-state Riccati at the last tick
    a, b = dyn[-1]
    p = costs[-1].copy()
    for _ in range(20000):
        k_ = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
        new = costs[-1] + a.T @ p @ (a - b @ k_)
        if np.max(np.abs(new - p)) < 1e-9 * max(1., np.max(np.abs(p))):
            p = new
            break
        p = new
    gains = [None] * len(dyn)
    for k in range(len(dyn) - 1, -1, -1):
        a, b = dyn[k]
        gains[k] = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
        p = costs[k] + a.T @ p @ (a - b @ gains[k])
        p = .5 * (p + p.T)
    closed = [float(np.abs(np.linalg.eigvals(a - b @ g)).max()) for (a, b), g in zip(dyn, gains)]
    log(f"gains: max |K| {max(np.abs(g).max() for g in gains):.1f}; per-tick closed-loop max |eig| "
        f"min {min(closed):.3f} median {np.median(closed):.3f} max {max(closed):.3f}")
    with open(path, "wb") as f:
        pickle.dump({"nominal": NOMINAL, "events": rig.events, "start": rig.tape[0][0],
                     "tape": [(t, q, v, u) for t, q, v, u, _ in rig.tape], "gains": gains}, f)
    log(f"saved {path}")


class TrackedLift(PoleLift):
    """PoleLift whose motor commands during the recorded window come from the time-varying LQR."""

    def __init__(self, design, knots, plan, limit=.3, **kw):
        super().__init__(design, knots, **kw)
        self.plan, self.cap = plan, limit
        self.dq = np.zeros(self.model.nv)

    def targets(self, policy=None):
        super().targets(policy)  # phase machine, scripted references and the scheduled LQR (used outside the window)
        if self.phase == "wait" or self.gate_time is None:
            return
        d, m = self.data, self.model
        k = int(round((d.time - self.gate_time) / (HOLD * m.opt.timestep)))
        tape = self.plan["tape"]
        if k >= len(tape):
            return
        _, q_nom, v_nom, u_nom = tape[k]
        mujoco.mj_differentiatePos(m, self.dq, 1., q_nom, d.qpos)
        dx = np.r_[self.dq, d.qvel - v_nom]
        correction = np.clip(-self.plan["gains"][k] @ dx, -self.cap, self.cap)
        d.ctrl[:] = np.clip(u_nom + correction, *m.actuator_ctrlrange.T)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("build", "test"))
    parser.add_argument("--controller", type=Path, default=LQR_FOLDER / "lqr-controller.json")
    parser.add_argument("--schedule", type=Path, default=SHIFT_FOLDER / "schedule-left-sway1e6-fine.json")
    parser.add_argument("--plan", type=Path, default=FOLDER / "tvlqr-plan.pkl")
    parser.add_argument("--after", type=float, default=.6)
    parser.add_argument("--push", type=float, nargs="+", default=[.02])
    parser.add_argument("--extra", type=float, nargs="+", default=[.02])
    parser.add_argument("--gif", type=Path)
    args = parser.parse_args()
    design, meta = read(args.controller), read(args.schedule)
    FOLDER.mkdir(parents=True, exist_ok=True)
    if args.mode == "build":
        build(design, meta["knots"], meta, args.plan, args.after)
        return
    with open(args.plan, "rb") as f:
        plan = pickle.load(f)
    import pole_lift
    original = pole_lift.PoleLift
    for push in args.push:
        for extra in args.extra:
            kw = dict(NOMINAL, push=push, extra=extra)
            pole_lift.PoleLift = lambda design, knots, **k: TrackedLift(design, knots, plan, **k)
            try:
                if args.gif:
                    summary = pole_lift.render(design, meta["knots"], args.gif, **kw)
                else:
                    summary = trial(design, meta["knots"], **kw)[0]
            finally:
                pole_lift.PoleLift = original
            keys = ("events", "fell", "seconds", "airborne_s", "max_clearance_mm", "second_liftoff_s", "lean_peak_deg",
                    "left_tip_drift_mm", "share_end_range", "replant_ok")
            print(f"push {push} extra {extra}: " + json.dumps({k: summary[k] for k in keys}), flush=True)


if __name__ == "__main__":
    main()
