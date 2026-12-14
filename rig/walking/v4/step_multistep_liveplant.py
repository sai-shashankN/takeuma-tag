"""Live capture-point placement on the frozen v4.2 walker."""
import json

import mujoco
import numpy as np

from step_multistep_bandwidth import SNAPSHOT, progress
from step_multistep_reach2 import HERE, event, fp, ms

OUT = HERE / "step-part27"
LEAD_S = .108
TERMINAL_S = .060
SWING = ("swing", "ms_swing")
PLANT = ("plant", "ms_plant")
FLIGHT = SWING + PLANT


class LivePlant(ms.MultiStep):
    def __init__(self, *args):
        super().__init__(*args)
        self.ticks = []
        self.touches = []
        self.floor_strikes = []
        self.transfers = []
        self.sw = None
        self.started = None
        self.origin_x = None
        self.airborne = False
        self.floor_contact = False
        self.second_early_clearance = None
        self.first_descent_z = None
        self.capture_x = None
        self.body_vx = None
        self.tangent_active = False
        self.tip_jac = np.empty((3, self.m.nv))

    def live_capture(self, com, v, tips, stance):
        height = float(com[2] - tips[stance, 2])
        return float(com[0] + v[0] * np.sqrt(max(0., height) / -self.m.opt.gravity[2])), height

    def advance(self, d, com, v, tips, shoes, caps):
        t = float(d.time)
        phase = self.phase
        st = 0 if self.stance is None else self.stance
        sw = 1 - st
        count = len(self.steps)
        self.capture_x, height = self.live_capture(com, v, tips, st)
        self.body_vx = float(v[0])
        previously_issued = self.cap_targets[sw].copy()
        super().advance(d, com, v, tips, shoes, caps)
        if phase == "swing" and self.phase == "plant":
            self.first_descent_z = float(previously_issued[2])
        if phase not in FLIGHT and self.phase in SWING:
            if self.transfers:
                self.transfers[-1].update(end_s=t, stance_cap_N=float(caps[st]))
            self.sw = sw
            self.started = t
            self.origin_x = float(tips[sw, 0])
            self.airborne = self.floor_contact = False
        accepted = len(self.steps) > count
        if accepted:
            self.transfers.append(dict(catch=count + 1, started_s=t, end_s=None, stance_cap_N=None))
        if self.sw is None or (self.phase not in FLIGHT and not accepted):
            return
        sample = self.sample(d, com, v, tips, st, sw)
        sample.update(t=t, swing_age_s=t - self.started, attempt=self.attempts,
                      catch=count + 1, phase=phase, next_phase=self.phase, hbar_m=height,
                      accepted=accepted, commanded_x=float(previously_issued[0]),
                      commanded_height_m=float(previously_issued[2] - self.floor_z - self.ref.r))
        self.ticks.append(sample)
        if accepted:
            self.touches.append(sample)
            self.sw = None

    def sample(self, d, com, v, tips, st, sw):
        cp, _ = self.live_capture(com, v, tips, st)
        mujoco.mj_jacGeom(self.m, d, self.tip_jac, None, self.ref.tip[sw])
        vx = float(self.tip_jac[0] @ d.qvel)
        ground = self.floor_z + self.ref.r
        return dict(tip_x=float(tips[sw, 0]), capture_x=cp,
                    vx_foot=vx, vx_body=float(v[0]), x_foot_minus_cp_m=float(tips[sw, 0] - cp),
                    v_foot_minus_body_mps=vx - float(v[0]),
                    commanded_x=float(self.cap_targets[sw, 0]),
                    commanded_height_m=float(self.cap_targets[sw, 2] - ground),
                    achieved_height_m=float(tips[sw, 2] - ground))

    def prepare_substep(self, d, dt):
        self.preimpact_qvel = d.qvel.copy()

    def observe_substep(self, d, dt):
        if self.sw is None:
            return
        sw = self.sw
        geom = self.ref.tip[sw]
        tips = d.geom_xpos[self.ref.tip]
        height = float(tips[sw, 2] - self.floor_z - self.ref.r)
        if len(self.steps) == 1 and d.time - dt - self.started <= .080 + 1e-8:
            previous = self.second_early_clearance
            self.second_early_clearance = height if previous is None else max(previous, height)
        floor = self.ref.rig.floor
        contact = any(c.efc_address >= 0 and geom in c.geom and floor in c.geom for c in d.contact)
        if height > .002 and not contact:
            self.airborne = True
        if self.airborne and contact and not self.floor_contact:
            com = d.subtree_com[self.ref.rider].copy()
            jac = np.empty((3, self.m.nv))
            mujoco.mj_jacSubtreeCom(self.m, d, jac, self.ref.rider)
            v = jac @ self.preimpact_qvel
            st = 1 - sw
            sample = self.sample(d, com, v, tips, st, sw)
            vx = float(self.tip_jac[0] @ self.preimpact_qvel)
            sample.update(t=float(d.time - dt), attempt=self.attempts, catch=len(self.steps) + 1,
                          phase=self.phase, scuff=self.phase in SWING, vx_foot=vx,
                          v_foot_minus_body_mps=vx - float(v[0]))
            self.floor_strikes.append(sample)
        self.floor_contact = contact

    def targets(self, t, com, v):
        share, pitch, angles, com_target = super().targets(t, com, v)
        self.tangent_active = False
        if self.sw is None or self.phase not in FLIGHT:
            return share, pitch, angles, com_target
        sw = self.sw
        first = self.stance is None
        duration = .20 if first else self.p["swing_s"]
        age = t - self.started
        ground = self.floor_z + self.ref.r
        # Use the Part 6b length band to scale lift. The live endpoint itself
        # remains the measured capture point even when it lies outside the band.
        step = np.clip(self.capture_x - self.origin_x, .20, .40)
        apex_raise = float(np.interp(step, [.20, .40], [.050, .060]))
        self.tangent_active = self.phase in PLANT or age >= duration - TERMINAL_S
        if self.phase in SWING:
            u = np.clip(age / duration, 0., 1.)
            blend = event.c2_move(np.clip(age / .080, 0., 1.))
            led_u = np.clip((age + LEAD_S * blend) / duration, 0., 1.)
            f = progress(led_u)
            tangent = led_u**2 * (led_u - 1.) * duration * self.body_vx
            self.cap_targets[sw, 0] = self.origin_x + f * (self.capture_x - self.origin_x) + tangent
            rise = event.c2_move(np.clip(age / .040, 0., 1.))
            settle = event.c2_move(np.clip((u - .63) / .37, 0., 1.))
            self.cap_targets[sw, 2] = ground + rise * ((.135 + apex_raise) * (1. - settle) + .035 * settle)
        else:
            self.cap_targets[sw, 0] = self.capture_x
            descent = self.descent_s if first else self.plant_descent_s
            f = event.c2_move(np.clip((t - self.enter if first else t - self.ms_enter) / descent, 0., 1.))
            start_z = self.first_descent_z if first else self.descent_from[2]
            self.cap_targets[sw, 2] = (1. - f) * start_z + f * (ground + .001)
        if self.tangent_active:
            axis = self.pole0_axis[sw]
            angles[sw] = np.deg2rad(3.) - np.arctan2(axis[0], axis[2])
        return share, pitch, angles, com_target

    def command(self, d, t, com, v):
        command = super().command(d, t, com, v)
        if self.sw is not None and self.phase in FLIGHT:
            x, _, z = self.cap_targets[self.sw]
            self.ticks[-1].update(target_x=float(x), target_height_m=float(z - self.floor_z - self.ref.r),
                                  target_vx_mps=self.body_vx if self.tangent_active else None)
        return command

    def add_task_torque(self, d, requested):
        # Keep the stance recovery torque. Use body velocity as the terminal
        # tangent, with the correction projected away from stance and weld constraints.
        if self.stance is not None:
            super().add_task_torque(d, requested)
        if not self.tangent_active:
            return
        st = 1 - self.sw
        ref = self.ref
        mujoco.mj_jacGeom(self.m, d, self.tip_jac, None, ref.tip[self.sw])
        tangent = self.tip_jac[0]
        err = self.body_vx - tangent @ d.qvel
        stance = event.point_jac(self.m, d, ref.pole[st], d.geom_xpos[ref.tip[st]] - [0., 0., ref.r])
        weld = d.efc_J.reshape(d.nefc, self.m.nv)[np.concatenate(event.strap_rows(ref, d))]
        fixed = np.vstack((weld, stance))
        projected = tangent - fixed.T @ np.linalg.solve(fixed @ fixed.T + 1e-5*np.eye(len(fixed)), fixed @ tangent)
        extra = projected[ref.act_dof] * np.clip(300. * err, -160., 160.)
        spare = np.maximum(0., ref.flim - np.abs(requested))
        requested += np.clip(extra, -spare, spare)


def evaluate(result, ctrl):
    strikes = [dict(s, accepted=False) for s in ctrl.floor_strikes]
    for accepted in ctrl.touches:
        nearby = [s for s in strikes if s["attempt"] == accepted["attempt"]
                  and -1e-8 <= accepted["t"] - s["t"] <= event.TICK + 1e-8]
        if nearby:
            nearby[-1]["accepted"] = True
        else:
            strikes.append(dict(accepted, scuff=accepted["phase"] in SWING))
    strikes.sort(key=lambda s: s["t"])
    x_pass = bool(strikes) and all(abs(s["x_foot_minus_cp_m"]) <= .020 for s in strikes)
    v_pass = bool(strikes) and all(abs(s["v_foot_minus_body_mps"]) <= .10 for s in strikes)
    scuffs = [s for s in strikes if s["scuff"]]
    completed = [s for s in ctrl.transfers if s["stance_cap_N"] is not None]
    load_pass = bool(completed) and all(s["stance_cap_N"] >= 150. for s in completed)
    return dict(seed=result["seed"], catches=result["n_steps"], end_s=result["end_s"],
                tilt_fail=result["tilt_fail"], back_tilt_deg=result["back_tilt_deg"],
                x_pass=x_pass, velocity_pass=v_pass, transfer_load_pass=load_pass,
                scuff_free=not scuffs and bool(strikes), early_second_clearance_m=ctrl.second_early_clearance,
                first_lean=ctrl.swing, touchdown=strikes,
                transfers=ctrl.transfers, ticks=ctrl.ticks)


def main():
    snapshot = json.loads(SNAPSHOT.read_text())
    ref, frozen = fp.load_inputs()
    assert ref.model_path.name == "takeuma_v4.2.xml"
    OUT.mkdir(exist_ok=True)
    rows, best = [], None
    for seed in event.SEEDS:
        ctrl = None

        def factory(*args):
            nonlocal ctrl
            ctrl = LivePlant(*args)
            return ctrl

        result, trace = ms.run(ref, frozen, seed, snapshot["params"], record=True, controller=factory)
        row = evaluate(result, ctrl)
        assert row["first_lean"] is None or row["first_lean"]["vx_rise"] > 0.
        rows.append(row)
        key = (row["catches"], not row["tilt_fail"], row["end_s"])
        if best is None or key > best[0]:
            best = key, row, trace
        print(seed, row["catches"], round(row["end_s"], 3), row["tilt_fail"],
              [(round(s["vx_foot"], 3), round(s["vx_body"], 3), round(1000*s["x_foot_minus_cp_m"]),
                round(s["v_foot_minus_body_mps"], 3)) for s in row["touchdown"]],
              [round(s["stance_cap_N"]) for s in row["transfers"] if s["stance_cap_N"] is not None], flush=True)
    totals = dict(two_catches=sum(r["catches"] >= 2 for r in rows), four_catches=sum(r["catches"] >= 4 for r in rows),
                  placement=sum(r["x_pass"] for r in rows), velocity=sum(r["velocity_pass"] for r in rows),
                  scuff_free=sum(r["scuff_free"] for r in rows), tilt_trips=sum(r["tilt_fail"] for r in rows),
                  transfer_load=sum(r["transfer_load_pass"] for r in rows))
    n = len(rows)
    passed = (totals["four_catches"] >= 9 and totals["tilt_trips"] == 0 and
              all(totals[k] == n for k in ("two_catches", "placement", "velocity", "scuff_free", "transfer_load")))
    event.write_json(OUT / "gate.json", dict(source_round=snapshot["round"], lead_s=LEAD_S, passed=passed,
                                            totals=totals, seeds=rows))
    print(totals, flush=True)
    _, row, trace = best
    event.OUT = OUT
    event.publish(ref, "best", trace, f"The live capture-point controller makes {row['catches']} catches "
                  f"on seed {row['seed']} before the run ends at {row['end_s']:.2f} seconds.")


if __name__ == "__main__":
    main()
