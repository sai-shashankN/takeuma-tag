"""Predict and track a capture-point intercept on the frozen v4.2 walker."""

import argparse
from dataclasses import dataclass
import json

import mujoco
import numpy as np
from scipy.optimize import brentq

from step_multistep_bandwidth import SNAPSHOT
from step_multistep_liveplant import FLIGHT, SWING
from step_multistep_reach2 import HERE, event, fp, ms

OUT = HERE / "step-part28"
CLEARANCE_BLEND = .030
MIN_FLIGHT = .096
FORECAST_HORIZON = .60
TIP_SPEED = 1.5
TIP_ACCEL = 12.


@dataclass(frozen=True)
class Intercept:
    start: float
    duration: float
    x_cap: float
    x_cmd: float
    body_vx: float
    reach_x: float
    predicted_tip_x: float
    crossing: bool

    @property
    def touchdown(self):
        return self.start + self.duration

    @property
    def unreachable(self):
        return self.x_cap > self.reach_x


def solve_intercept(t, com, v, stance, tip_x, tip_vx, reach_x, gravity):
    """Intersect the LIPM prediction with a measured-state tip travel estimate.

    The tip model accelerates up to its observed speed band and brakes to the
    predicted CoM speed. The acceleration and speed limits stay fixed when
    the capture point lies outside the reach bound.
    """
    omega = np.sqrt(gravity / max(com[2] - stance[2], .05))
    offset = com[0] - stance[0]
    capture_offset = offset + v[0] / omega
    tip_vx = float(np.clip(tip_vx, -TIP_SPEED, TIP_SPEED))

    def forecast(dt):
        capture = stance[0] + capture_offset * np.exp(omega * dt)
        body_vx = omega * offset * np.sinh(omega * dt) + v[0] * np.cosh(omega * dt)
        return float(capture), float(body_vx)

    def tip_at(dt):
        _, body_vx = forecast(dt)
        end_vx = np.clip(body_vx, -TIP_SPEED, TIP_SPEED)
        # Integrate the accelerate, cruise, and brake portions of the tip path.
        peak = min(TIP_SPEED, (tip_vx + end_vx + TIP_ACCEL * dt) / 2.)
        if peak < max(tip_vx, end_vx):
            return tip_x + dt * (tip_vx + np.sign(end_vx - tip_vx) * TIP_ACCEL * dt / 2.)
        accel = (peak - tip_vx) / TIP_ACCEL
        brake = (peak - end_vx) / TIP_ACCEL
        return float(tip_x + (tip_vx + peak) * accel / 2.
                     + peak * (dt - accel - brake) + (peak + end_vx) * brake / 2.)

    def gap(dt):
        return tip_at(dt) - forecast(dt)[0]

    times = np.linspace(MIN_FLIGHT, FORECAST_HORIZON, 253)
    gaps = np.array([gap(dt) for dt in times])
    brackets = np.flatnonzero(gaps[:-1] * gaps[1:] <= 0.)
    crossing = bool(gaps[0] >= 0. or brackets.size)
    if gaps[0] >= 0.:
        duration = MIN_FLIGHT
    elif brackets.size:
        i = brackets[0]
        duration = brentq(gap, times[i], times[i+1])
    else:
        # Keep the best intercept attempt in the prediction window and log
        # that the measured-state forecast had no intersection.
        duration = float(times[np.argmax(gaps)])
    capture, body_vx = forecast(duration)
    return Intercept(t, duration, capture, min(capture, reach_x), body_vx,
                     reach_x, tip_at(duration), crossing)


def horizontal_spline(u, dt, x0, vx0, x1, vx1):
    """Quintic with prescribed endpoints and velocities, zero end acceleration."""
    s = u**3 * (10. - 15.*u + 6.*u**2)
    h0 = u * (1. - u)**3 * (1. + 3.*u)
    h1 = u**3 * (1. - u) * (3.*u - 4.)
    ds = 30.*u**2 * (1. - u)**2
    dh0 = (1. - u)**2 * (1. + 2.*u - 15.*u**2)
    dh1 = u**2 * (-12. + 28.*u - 15.*u**2)
    return x0 + (x1 - x0)*s + dt*(vx0*h0 + vx1*h1), (x1 - x0)*ds/dt + vx0*dh0 + vx1*dh1


class InterceptWalker(ms.MultiStep):
    def __init__(self, ref, params, repaired, p, tracking, shaped):
        super().__init__(ref, params, repaired, p)
        self.tracking = tracking
        self.shaped = shaped
        self.plan = None
        self.plans = []
        self.touches = []
        self.transfers = []
        self.ticks = []
        self.jac = np.empty((3, self.m.nv))
        self.hip = [self.m.joint(f"{side}_hip_pitch").id for side in ("left", "right")]
        self.leg_reach = [
            sum(np.linalg.norm(self.m.body(f"{side}_{link}").pos) for link in ("shin", "foot"))
            for side in ("left", "right")
        ]

    def advance(self, d, com, v, tips, shoes, caps):
        phase = self.phase
        st = 0 if self.stance is None else self.stance
        sw = 1 - st
        t = float(d.time)
        self.now = t
        self.body_vx = float(v[0])
        count = len(self.steps)
        issued_x = float(self.cap_targets[sw, 0])
        super().advance(d, com, v, tips, shoes, caps)
        if phase not in FLIGHT and self.phase in SWING:
            if self.transfers:
                self.transfers[-1].update(end_s=t, stance_cap_N=float(caps[st]))
            self.sw = sw
            mujoco.mj_jacGeom(self.m, d, self.jac, None, self.ref.tip[sw])
            self.origin = tips[sw].copy()
            self.origin_vx = float(self.jac[0] @ d.qvel)
            reach_x = float(d.xanchor[self.hip[sw], 0] + .85 * self.leg_reach[sw])
            self.plan = solve_intercept(t, com, v, tips[st], self.origin[0], self.origin_vx,
                                        reach_x, -self.m.opt.gravity[2])
            self.attempt = dict(catch=count+1, attempt=self.attempts, solved_contact_s=self.plan.touchdown,
                                duration_s=self.plan.duration, x_cmd=self.plan.x_cmd, x_cap=self.plan.x_cap,
                                reach_x=reach_x, predicted_tip_x=self.plan.predicted_tip_x,
                                root_found=self.plan.crossing, at_solved_time=None,
                                message="capture point unreachable" if self.plan.unreachable else
                                ("no predicted intercept" if not self.plan.crossing else None))
            self.plans.append(self.attempt)
            self.airborne = self.in_contact = False
        if len(self.steps) > count:
            if self.plan is not None:
                recent = (self.touches and self.touches[-1]["attempt"] == self.attempts
                          and t - self.touches[-1]["t"] <= event.TICK + 1e-8)
                if recent:
                    self.touches[-1]["accepted"] = True
                else:
                    strike = self.sample(d, t, d.qvel, phase, accepted=True)
                    strike["issued_x"] = issued_x
                    self.touches.append(strike)
            self.transfers.append(dict(catch=count+1, end_s=None, stance_cap_N=None))
            self.plan = None

    def start_descent(self, t, progress, capture_x):
        return self.plan is not None and t >= self.plan.touchdown - CLEARANCE_BLEND - 1e-9

    def descent_allowed(self, age, swing_tip, stance_tip, clearance):
        return self.start_descent(self.now, 0., 0.)

    def contact_allowed(self, swing_frac):
        if self.plan is not None:
            swing_frac = (self.now - self.plan.start) / self.plan.duration
        return super().contact_allowed(swing_frac)

    def targets(self, t, com, v):
        share, pitch, angles, com_target = super().targets(t, com, v)
        if self.plan is None or self.phase not in FLIGHT:
            return share, pitch, angles, com_target
        sw, plan = self.sw, self.plan
        age = t - plan.start
        u = np.clip(age / plan.duration, 0., 1.)
        x, x_vel = horizontal_spline(u, plan.duration, self.origin[0], self.origin_vx,
                                     plan.x_cmd, plan.body_vx)
        ground = self.floor_z + self.ref.r
        step = np.clip(plan.x_cmd - self.origin[0], .20, .40)
        apex = .135 + np.interp(step, [.20, .40], [.050, .060])
        if self.shaped:
            palm = self.ref.rig.d.site(("left_palm", "right_palm")[sw]).xpos
            if age < 1e-8:
                pole = palm - self.origin
                dip = np.hypot(pole[0], pole[2]) - pole[2]
                self.apex = float(np.clip(dip + .050, .055, apex))
            apex = self.apex
        approach = plan.duration - CLEARANCE_BLEND
        up = np.clip(age/.040, 0., 1.)
        down = np.clip((age - .040)/(approach - .040), 0., 1.)
        rise = event.c2_move(up)
        settle = event.c2_move(down)
        final = np.clip((age - approach)/CLEARANCE_BLEND, 0., 1.)
        blend = event.c2_move(final)
        # Lower most of the arc before the terminal blend to keep descent soft.
        shoulder = .012
        z = (1. - blend)*rise*((1. - settle)*apex + settle*shoulder) - .002*blend
        vz = 0.
        if age >= approach:
            vz = -(shoulder + .002)*30.*final**2*(1. - final)**2/CLEARANCE_BLEND
        elif self.shaped:
            rise_rate = 30.*up**2*(1. - up)**2/.040
            settle_rate = 30.*down**2*(1. - down)**2/(approach - .040)
            vz = rise_rate*((1. - settle)*apex + settle*shoulder) + rise*settle_rate*(shoulder - apex)
        self.cap_targets[sw, 0] = min(x, plan.reach_x)
        self.cap_targets[sw, 2] = ground + z
        self.reference_velocity = np.array([x_vel, vz])
        axis = self.pole0_axis[sw]
        forward = np.deg2rad(3.) - np.arctan2(axis[0], axis[2])
        angle_blend = event.c2_move(u)
        angles[sw] = (1. - angle_blend)*self.measured_pole_angle(sw) + angle_blend*forward
        return share, pitch, angles, com_target

    def add_task_torque(self, d, requested):
        if self.stance is not None:
            super().add_task_torque(d, requested)
        if self.plan is None or self.phase not in FLIGHT:
            return
        sw = self.sw
        ref = self.ref
        mujoco.mj_jacGeom(self.m, d, self.jac, None, ref.tip[sw])
        jac = self.jac[[0, 2]]
        pos = d.geom_xpos[ref.tip[sw], [0, 2]]
        vel = jac @ d.qvel
        age = self.now - self.plan.start
        terminal = event.c2_move(np.clip(1. - (self.plan.duration - age)/CLEARANCE_BLEND, 0., 1.))
        target_v = self.reference_velocity.copy()
        target_v[0] = (1. - terminal)*target_v[0] + terminal*self.body_vx
        if self.shaped:
            # Give position tracking priority once the scheduled landing has passed.
            target_v[0] *= 1. - event.c2_move(np.clip((age - self.plan.duration)/CLEARANCE_BLEND, 0., 1.))
        if self.tracking:
            force = np.clip(np.array([1550., 1900.])*(self.cap_targets[sw, [0, 2]] - pos)
                            + np.array([110., 85.])*(target_v - vel), -220., 220.)
            force *= event.c2_move(np.clip(age/.036, 0., 1.))
        else:
            force = np.array([np.clip(300.*(target_v[0] - vel[0]), -160., 160.)*terminal, 0.])
        st = 1 - sw
        stance = event.point_jac(self.m, d, ref.pole[st], d.geom_xpos[ref.tip[st]] - [0., 0., ref.r])
        weld = d.efc_J.reshape(d.nefc, self.m.nv)[np.concatenate(event.strap_rows(ref, d))]
        fixed = np.vstack((weld, stance))
        projected = jac - np.linalg.solve(fixed @ fixed.T + 1e-5*np.eye(len(fixed)), fixed @ jac.T).T @ fixed
        extra = projected[:, ref.act_dof].T @ force
        requested += np.clip(extra, -ref.flim - requested, ref.flim - requested)

    def command(self, d, t, com, v):
        command = super().command(d, t, com, v)
        if self.plan is not None:
            sw = self.sw
            target = self.cap_targets[sw]
            self.ticks.append(dict(
                t=t, attempt=self.attempts, phase=self.phase, target_x=float(target[0]),
                target_z=float(target[2]), ik_x=float(self.cfg.data.geom_xpos[self.ref.tip[sw], 0]),
                ik_z=float(self.cfg.data.geom_xpos[self.ref.tip[sw], 2]),
                tip_xyz=d.geom_xpos[self.ref.tip[sw]].tolist()))
        return command

    def prepare_substep(self, d, dt):
        self.preimpact_qvel = d.qvel.copy()

    def sample(self, d, t, qvel, phase, accepted=False):
        sw, plan = self.sw, self.plan
        mujoco.mj_jacGeom(self.m, d, self.jac, None, self.ref.tip[sw])
        tip_vx, _, tip_vz = self.jac @ qvel
        com_jac = np.empty_like(self.jac)
        mujoco.mj_jacSubtreeCom(self.m, d, com_jac, self.ref.rider)
        body_vx = float(com_jac[0] @ qvel)
        tip = d.geom_xpos[self.ref.tip[sw]]
        current_cap = d.subtree_com[self.ref.rider]
        h = current_cap[2] - d.geom_xpos[self.ref.tip[1-sw], 2]
        live_capture = float(current_cap[0] + body_vx*np.sqrt(max(h, 0.)/-self.m.opt.gravity[2]))
        return dict(t=t, attempt=self.attempts, catch=self.attempt["catch"], phase=phase,
                    accepted=accepted, x_cmd=plan.x_cmd, x_act=float(tip[0]), x_cap=plan.x_cap,
                    body_vx=body_vx, tip_vx=float(tip_vx), tip_vz=float(tip_vz),
                    height_m=float(tip[2] - self.floor_z - self.ref.r),
                    issued_x=float(self.cap_targets[sw, 0]), live_capture_x=live_capture,
                    solved_contact_s=plan.touchdown, capture_unreachable=plan.unreachable)

    def observe_substep(self, d, dt):
        if self.plan is None:
            return
        geom = self.ref.tip[self.sw]
        floor = self.ref.rig.floor
        height = d.geom_xpos[geom, 2] - self.floor_z - self.ref.r
        contact = any(c.efc_address >= 0 and geom in c.geom and floor in c.geom for c in d.contact)
        self.airborne |= height > .002 and not contact
        t = float(d.time - dt)
        if self.airborne and contact and not self.in_contact:
            self.touches.append(self.sample(d, t, self.preimpact_qvel, self.phase))
        if self.attempt["at_solved_time"] is None and t >= self.plan.touchdown - 1e-8:
            self.attempt["at_solved_time"] = self.sample(d, t, self.preimpact_qvel, self.phase)
        self.in_contact = contact


def run_panel(ref, frozen, params, tracking, shaped):
    rows, best = [], None
    for seed in event.SEEDS:
        def factory(*args):
            nonlocal ctrl
            ctrl = InterceptWalker(*args, tracking=tracking, shaped=shaped)
            return ctrl

        ctrl = None
        result, trace = ms.run(ref, frozen, seed, params, record=True, controller=factory)
        assert ctrl.swing is None or ctrl.swing["vx_rise"] > 0.
        strikes = ctrl.touches
        loads = [s["stance_cap_N"] for s in ctrl.transfers if s["stance_cap_N"] is not None]
        missed = sum(p["at_solved_time"] is not None and p["at_solved_time"]["height_m"] >= .005
                     for p in ctrl.plans)
        row = dict(seed=seed, catches=result["n_steps"], tilt_fail=result["tilt_fail"],
                   end_s=result["end_s"], first_lean=ctrl.swing, touchdown=strikes,
                   placement=bool(strikes) and all(abs(s["x_act"] - s["x_cap"]) <= .020 for s in strikes),
                   velocity=bool(strikes) and all(abs(s["tip_vx"] - s["body_vx"]) <= .10 for s in strikes),
                   vertical=bool(strikes) and missed == 0 and
                   all(s["height_m"] < .005 and abs(s["tip_vz"]) < .05 for s in strikes),
                   missed_high=missed, transfer_load=bool(loads) and min(loads) >= 150.,
                   transfers=ctrl.transfers, plans=ctrl.plans, ticks=ctrl.ticks)
        rows.append(row)
        key = (row["catches"], not row["tilt_fail"], row["end_s"])
        if best is None or key > best[0]:
            best = key, row, trace
        print(seed, row["catches"], row["tilt_fail"],
              [tuple(round(s[k], 3) for k in ("x_cmd", "x_act", "x_cap", "body_vx", "tip_vx")) for s in strikes],
              [p["message"] for p in ctrl.plans if p["message"]], flush=True)

    totals = dict(two_catches=sum(r["catches"] >= 2 for r in rows),
                  tilt_trips=sum(r["tilt_fail"] for r in rows),
                  placement=sum(r["placement"] for r in rows), velocity=sum(r["velocity"] for r in rows),
                  vertical=sum(r["vertical"] for r in rows), missed_high=sum(r["missed_high"] for r in rows),
                  transfer_load=sum(r["transfer_load"] for r in rows),
                  unreachable=sum(p["message"] == "capture point unreachable" for r in rows for p in r["plans"]),
                  no_root=sum(not p["root_found"] for r in rows for p in r["plans"]))
    n = len(rows)
    passed = (totals["two_catches"] >= 8 and totals["tilt_trips"] == 0 and
              all(totals[k] == n for k in ("placement", "velocity", "vertical", "transfer_load")))
    return dict(passed=passed, totals=totals, seeds=rows), best[1:]


def main():
    variants = {"intercept": (False, False), "intercept-pd": (True, False),
                "intercept-arc-pd": (True, True)}
    labels = {"intercept": "with the solved swing timing",
              "intercept-pd": "with solved timing and swing-tip feedback",
              "intercept-arc-pd": "with a clearance arc set by the starting pole angle"}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", nargs="*", metavar="panel")
    args = parser.parse_args()
    if set(args.panel) - variants.keys():
        parser.error("unknown panel: " + ", ".join(set(args.panel) - variants.keys()))
    snapshot = json.loads(SNAPSHOT.read_text())
    ref, frozen = fp.load_inputs()
    assert ref.model_path.name == "takeuma_v4.2.xml"
    OUT.mkdir(exist_ok=True)
    event.OUT = OUT
    for name in args.panel or variants:
        tracking, shaped = variants[name]
        panel, (row, trace) = run_panel(ref, frozen, snapshot["params"], tracking, shaped)
        panel.update(source_round=snapshot["round"], swing_tip_pd=tracking, measured_arc=shaped)
        event.write_json(OUT / f"{name}.json", panel)
        print(name, panel["totals"], flush=True)
        event.publish(ref, name, trace, f"The walker {labels[name]} makes {row['catches']} catches "
                      f"on seed {row['seed']} before the run ends at {row['end_s']:.2f} seconds.")


if __name__ == "__main__":
    main()
