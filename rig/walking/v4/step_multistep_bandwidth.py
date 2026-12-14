"""Swing clearance, horizontal trajectory and spline-lead comparison."""
import argparse
import json

import mujoco
import numpy as np

from step_multistep_reach2 import HERE, SWING_PHASES, ReachTrace, event, fp, publish_best, run_panel

OUT = HERE / "step-part26"
SNAPSHOT = HERE / "step-part25" / "input.json"
PANELS = ("baseline", "clearance", "shape", "lead", "lift-assist")


def progress(u):
    """C2 arrival at u=1, with 85% of horizontal travel at u=.60."""
    u = np.clip(u, 0., 1.)
    a = 1. - (1. - u)**4 * (1. + 4.*u + 10.*u*u)
    b = 1. - (1. - u)**5 * (1. + 5.*u + 15.*u*u)
    return a + (b - a) * ((.85 - .8208) / (.903744 - .8208))


class BandwidthTrace(ReachTrace):
    def __init__(self, ref, params, repaired, options, panel, lead_s):
        super().__init__(ref, params, repaired, options)
        self.panel = panel
        self.lead_s = lead_s
        self.native = []
        self.first_ticks = []
        self.jac = np.empty((3, self.m.nv))
        self.leg = [[i for i, name in enumerate(self.act_names)
                     if name.startswith(side + "_") and not self.arm_mask[i]]
                    for side in ("left", "right")]

    def cap_pairs(self, d, side):
        tip = self.ref.tip[side]
        return [[self.m.geom(int(i)).name for i in c.geom]
                for c in d.contact if c.efc_address >= 0 and tip in c.geom]

    def advance(self, d, com, v, tips, shoes, caps):
        stance, phase, n = self.stance, self.phase, len(self.swing_ticks)
        side = 1 if stance is None else 1 - stance
        issued = self.cap_targets[side].copy()
        super().advance(d, com, v, tips, shoes, caps)
        first = stance is None and (phase in ("pull", "swing", "plant") or self.phase == "pull")
        if not first and len(self.swing_ticks) == n:
            return
        mujoco.mj_jacGeom(self.m, d, self.jac, None, self.ref.tip[side])
        fields = dict(actual_xyz=tips[side].tolist(), previous_target_xyz=issued.tolist(),
                      com_x=float(com[0]), tip_velocity=(self.jac @ d.qvel).tolist(),
                      error_xyz=(issued - tips[side]).tolist(), contacts=self.cap_pairs(d, side))
        if first:
            self.first_ticks.append(dict(t=float(d.time), phase=phase, accepted=self.stance is not None, **fields))
        else:
            self.swing_ticks[-1].update(fields)

    def command(self, d, t, com, v):
        command = super().command(d, t, com, v)
        if self.phase in SWING_PHASES:
            side = 1 - self.stance
            ids = self.leg[side]
            names = [self.act_names[i] for i in ids]
            # Back out the commanded effort after the position-control clamp.
            torque = self.ref.kp[ids] * (command[ids] - d.qpos[self.ref.rig.qadr[ids]])
            torque += self.m.actuator_biasprm[ids, 2] * d.qvel[self.ref.act_dof[ids]]
            self.swing_ticks[-1].update(
                target_xyz=self.cap_targets[side].tolist(),
                requested_Nm=dict(zip(names, self.requested_torque[ids].tolist())),
                command_Nm=dict(zip(names, torque.tolist())),
                limit_Nm=dict(zip(names, self.ref.flim[ids].tolist())),
            )
        elif self.stance is None and self.phase in ("pull", "swing", "plant"):
            self.first_ticks[-1]["target_xyz"] = self.cap_targets[1].tolist()
        return command

    def observe_substep(self, d, dt):
        if self.phase not in SWING_PHASES:
            return
        side = 1 - self.stance
        self.native.append(dict(
            t=float(d.time - dt), attempt=self.attempts, catch=len(self.steps) + 1, phase=self.phase,
            clearance_m=float(d.geom_xpos[self.ref.tip[side], 2] - self.ref.r - self.floor_z),
            contacts=self.cap_pairs(d, side),
            delivered_Nm={self.act_names[i]: float(d.actuator_force[i]) for i in self.leg[side]},
        ))

    def targets(self, t, com, v):
        targets = super().targets(t, com, v)
        if self.panel == "baseline" or self.phase != "ms_swing":
            return targets
        side = 1 - self.stance
        age = t - self.ms_enter
        duration = self.p["swing_s"]
        u = np.clip(age / duration, 0., 1.)
        rise = event.c2_move(np.clip(age / .048, 0., 1.))
        settle = event.c2_move(np.clip((u - .65) / .35, 0., 1.))
        clearance = rise * (.135 - .065 * settle)
        self.cap_targets[side, 2] = max(self.cap_targets[side, 2], self.floor_z + self.ref.r + clearance)
        if self.panel in ("shape", "lead", "lift-assist"):
            blend = event.c2_move(np.clip(age / .080, 0., 1.))
            f = progress((age + self.lead_s * blend) / duration)
            self.cap_targets[side, 0] = self.swing_start[0] + f * (self.goal[0] - self.swing_start[0])
        return targets

    def add_task_torque(self, d, requested):
        super().add_task_torque(d, requested)
        if self.panel != "lift-assist" or self.phase != "ms_swing":
            return
        age = float(d.time) - self.ms_enter
        if age >= .100:
            return
        side = ("left", "right")[1 - self.stance]
        palm = d.site(f"{side}_palm").xpos
        jac = event.point_jac(self.m, d, self.m.body(f"{side}_hand").id, palm)
        arm = self.arm_mask & np.array([name.startswith(side + "_") for name in self.act_names])
        pulse = 135. * (1. - event.c2_move(np.clip((age - .060) / .040, 0., 1.)))
        extra = pulse * jac[2, self.ref.act_dof[arm]]
        limit = self.ref.flim[arm]
        spare = np.maximum(0., limit - np.abs(requested[arm]))
        requested[arm] += np.clip(extra, -spare, spare)


def estimate_lead(rows):
    """Fit a time shift to the rising, CoM-relative catch-2 command."""
    errors = {ticks: [] for ticks in range(11)}
    for row in rows:
        samples = [s for s in row["swing_ticks"] if s["catch"] == 2 and s["next_phase"] == "ms_swing"
                   and "target_xyz" in s]
        commanded = np.array([s["target_xyz"][0] - s["com_x"] for s in samples])
        actual = np.array([s["actual_xyz"][0] - s["com_x"] for s in samples])
        for ticks, values in errors.items():
            for i in range(10, min(19, len(samples))):
                values.append((actual[i] - commanded[i - ticks])**2)
    rms = {ticks: float(np.sqrt(np.mean(values))) for ticks, values in errors.items() if values}
    best = min(rms, key=rms.get) if rms else 5
    return best * event.TICK, rms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS, help="replay one panel using saved prerequisite data")
    args = parser.parse_args()
    source = json.loads(SNAPSHOT.read_text())
    assert source["round"] == 127
    ref, frozen = fp.load_inputs()
    assert ref.model_path.name == "takeuma_v4.2.xml"
    OUT.mkdir(exist_ok=True)
    event.OUT = OUT
    outcomes = {}
    lead = 0.
    for panel in (args.panel,) if args.panel else PANELS:
        if panel in ("lead", "lift-assist"):
            shape = outcomes.get("shape") or json.loads((OUT / "shape.json").read_text())
            lead, rms = estimate_lead(shape)
            event.write_json(OUT / "lead-fit.json", dict(lead_s=lead, rms_body_frame_error_m=rms))
        controllers = []

        def factory(*args):
            controller = BandwidthTrace(*args, panel, lead)
            controllers.append(controller)
            return controller

        rows, traces = run_panel(ref, frozen, source["params"], factory)
        for row, ctrl in zip(rows, controllers):
            row.update(native=ctrl.native, first_ticks=ctrl.first_ticks)
        if panel != "baseline":
            baseline = outcomes.get("baseline") or json.loads((OUT / "baseline.json").read_text())
            for original, trial in zip(baseline, rows):
                assert original["first_lean"] == trial["first_lean"]
                assert list(map(tuple, original["steps"][:1])) == list(map(tuple, trial["steps"][:1]))
        event.write_json(OUT / f"{panel}.json", rows)
        outcomes[panel] = rows
        publish_best(ref, rows, traces, panel, {
            "baseline": "Original swing",
            "clearance": "Early swing clearance",
            "shape": "Early clearance and front-loaded forward travel",
            "lead": "Early clearance and forward travel with tracking lead",
            "lift-assist": "Tracking lead with an early upward hand assist",
        }[panel])


if __name__ == "__main__":
    main()
