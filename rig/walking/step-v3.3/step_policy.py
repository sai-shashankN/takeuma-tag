"""v11b forward carry driven by the frozen, right-pole v8i lift actor."""

from dataclasses import replace
from math import ceil

import mujoco
import numpy as np

from contact_geometry import cap_floor_clearance
from forward_step import ForwardStep, MARGIN_M, STABLE_S, Step, smooth
from lift_task_v8 import LiftTaskV8, window_time
from lift_v8g import oracle_action


def policy_defaults():
    # Match the archived script exactly for the approach; these fields only change the carry.
    from lift_task import BASELINE
    import json

    x = json.loads(BASELINE.read_text(encoding="utf-8"))["best_x"]
    return replace(Step(), shift_mm=x["shift_mm"], shift_lead_s=x["shift_lead_s"],
                   pull_N=x["pull_N"], onset_s=x["pull_lead_s"], rise_s=.15, carry_s=.108,
                   descent_s=.132, lift_mm=7.4)


class PolicyStep(LiftTaskV8):
    def __init__(self, bias, predict, geometry=None):
        super().__init__(bias_profile=bias, shoe_gap_ticks=1)
        self.geometry = geometry if geometry is not None else ForwardStep()
        self.geometry.d = self.d
        self.predict = predict
        self.nominal = self.baseline.copy()
        self.ready_q = self.d.qpos.copy()
        self.zero = np.zeros(self.m.nv)

    def configure(self, params, distance):
        self.params, self.distance = params, distance
        self.baseline = self.nominal.copy()
        self.baseline[[0, 1, 3, 4]] = [params.shift_mm, params.shift_lead_s, params.pull_N, params.onset_s]
        self.delay = params.rise_s
        self.build_shift_table()
        self.start_carry = None
        self.last_offset = self.zero.copy()
        self.planned_gap = None

    def stage(self, t):
        if self.start_carry is None:
            return "approach" if t < 0. else "lift"
        elapsed = t - self.start_carry
        if elapsed < self.params.carry_s - 1e-9:
            return "carry"
        if elapsed < self.params.carry_s + self.params.descent_s - 1e-9:
            return "place"
        return "transfer"

    def adjust_reference(self, tick_offset, q_ref, v_ref, u_ref):
        super().adjust_reference(tick_offset, q_ref, v_ref, u_ref)
        self.ready_q = q_ref.copy()
        if self.start_carry is not None:
            self.project_carry(tick_offset, q_ref, v_ref, u_ref)

    def project_carry(self, tick_offset, q_ref, v_ref, u_ref, strength=1.):
        g, p, m = self.geometry, self.params, self.m
        d = g.ref
        t = window_time(self, tick_offset) - self.start_carry
        progress = smooth(t / p.carry_s)
        place = smooth((t - p.carry_s) / p.descent_s)
        blend = smooth(t / min(.040, p.carry_s / 2))
        transfer = smooth((t - p.carry_s - p.descent_s) / .35)
        d.qpos[:] = q_ref
        lateral = self.rig.dq_at(-p.transfer_mm / 1000.) * transfer * strength
        lateral[0] += self.distance * (.12 * progress + .28 * transfer)
        mujoco.mj_integratePos(m, d.qpos, lateral, 1.)
        mujoco.mj_kinematics(m, d)
        base = g.points(d)
        targets = base.copy()
        target_x = self.carry_origin[0] + (self.goal[0] - self.carry_origin[0]) * progress
        target_y = self.carry_origin[1] + (self.goal[1] - self.carry_origin[1]) * progress
        target_y += p.toe_lead_mm / 1000. * np.sin(np.pi * progress)
        targets[0, :2] += strength * transfer * (self.anchors[0, :2] - base[0, :2])
        carry_xy = strength * (np.array([target_x, target_y]) - base[1, :2])
        # Keep the commanded forward reach even when the support and replant corrections are small.
        carry_xy[0] += (1. - strength) * self.distance * progress
        targets[1, :2] += blend * carry_xy
        length = max(.1, np.linalg.norm(d.site_xpos[g.grips[1]] - base[1]))
        arc = self.distance ** 2 / (8. * length)
        floor = d.geom_xpos[self.rig.floor, 2]
        lift_z = max(base[1, 2], floor + max(MARGIN_M, p.lift_mm / 1000.) + arc)
        # Use the native loaded reference height after place; carry adds clearance only when necessary.
        targets[1, 2] += strength * blend * (1. - place) * (lift_z - base[1, 2])
        old_pos = [d.qpos[j:j+3].copy() for j in self.rig.poles]
        old_rot = [d.xmat[m.geom_bodyid[pad]].reshape(3, 3).copy() for pad in self.rig.pads]
        feet = [d.geom_xpos[shoe].copy() for shoe in self.rig.shoes]
        soles = [d.geom_xmat[shoe].reshape(3, 3).copy() for shoe in self.rig.shoes]
        palm_gaps = [d.site_xpos[palm] - d.site_xpos[grip] for palm, grip in zip(g.palms, g.grips)]
        pitch = p.tilt_scale * (self.distance / length) * (.5 - progress) * blend * (1. - place)
        rot = np.empty(4)
        mujoco.mju_axisAngle2Quat(rot, np.array([0., 1., 0.]), pitch)
        j = self.rig.poles[1] + 3
        mujoco.mju_mulQuat(d.qpos[j:j+4], rot, d.qpos[j:j+4].copy())
        mujoco.mj_kinematics(m, d)
        for j, delta in zip(self.rig.poles, targets - g.points(d)):
            d.qpos[j:j+3] += delta
        mujoco.mj_kinematics(m, d)
        goals = []
        for i, j in enumerate(self.rig.poles):
            body = m.geom_bodyid[self.rig.pads[i]]
            rot = d.xmat[body].reshape(3, 3) @ old_rot[i].T
            goals.append((d.qpos[j:j+3] + rot @ (feet[i] - old_pos[i]),
                          rot @ soles[i], d.site_xpos[g.grips[i]] + rot @ palm_gaps[i]))
        self.planned_gap = cap_floor_clearance(m, d, self.rig.tips[1], self.rig.floor)
        g.solve_limbs(goals)
        delta = np.empty(m.nv)
        mujoco.mj_differentiatePos(m, delta, 1., q_ref, d.qpos)
        u_ref += delta[g.dofs]
        v_ref += (delta - self.last_offset) / self.period
        q_ref[:] = d.qpos
        self.ready_q = q_ref.copy()
        self.last_offset = delta

    def run(self, params, seed, distance=.060, *, overlay=True, observer=None):
        self.configure(params, distance)
        obs, _ = self.reset(np.random.default_rng(seed))
        g, d = self.geometry, self.d
        self.anchors = g.points(d)
        self.goal = self.anchors[1, :2] + [distance, 0.]
        rows = []
        planned, carry = [], []
        min_gap, scuffs, dip, max_dip, stable_ticks = float("inf"), 0, 0, 0, 0
        drift, landing, first_unload = 0., None, None
        carry_active = False
        last_callback = mujoco.get_mjcb_control()

        def measure(model, data):
            nonlocal min_gap, scuffs
            if last_callback is not None:
                last_callback(model, data)
            if carry_active:
                min_gap = min(min_gap, cap_floor_clearance(model, data, self.rig.tips[1], self.rig.floor))
                if any({c.geom1, c.geom2} == {self.rig.tips[1], self.rig.floor} for c in data.contact):
                    scuffs += 1

        mujoco.set_mjcb_control(measure)
        try:
            for _ in range(self.end_tick):
                t = window_time(self, self.k - self.peak_tick)
                gap = cap_floor_clearance(self.m, d, self.rig.tips[1], self.rig.floor)
                seated_lift = self.caps[1] < 5. and gap >= .003 and self.shoes[1] >= 20.
                if seated_lift and t >= 0. and first_unload is None:
                    first_unload = t
                if (overlay and self.start_carry is None and seated_lift
                        and params.policy_carry_at_s <= t <= .52):
                    self.start_carry = t
                    self.carry_origin = g.points(d)[1, :2]
                phase = self.stage(t)
                carry_active = phase == "carry"
                assert obs.shape == self.observation_shape and np.isfinite(obs).all()
                action = np.asarray(self.predict(obs), dtype=np.float32)
                if action.shape != self.action_shape or not np.isfinite(action).all():
                    raise ValueError("v8i prediction has the wrong shape or contains nonfinite actions")
                obs, _, done, _, info = self.step(oracle_action(self, action))
                points = g.points(d)
                gap = info["clearance_mm"] / 1000.
                drift = max(drift, np.linalg.norm(points[0, :2] - self.anchors[0, :2]))
                error = float(np.linalg.norm(points[1, :2] - self.goal))
                row = {"tick": self.k, "window_s": t, "phase": phase, "cap_N": float(self.caps[1]),
                       "shoe_N": float(self.shoes[1]), "gap_mm": 1000. * gap,
                       "forward_mm": 1000. * float(points[1, 0] - self.anchors[1, 0]),
                       "planned_gap_mm": None if self.planned_gap is None else 1000. * self.planned_gap}
                rows.append(row)
                if carry_active:
                    carry.append(row)
                    planned.append(self.planned_gap)
                    dip = dip + 1 if self.shoes[1] < 20. else 0
                    max_dip = max(max_dip, dip)
                if phase in ("place", "transfer") and self.caps[1] > 20. and landing is None:
                    landing = error
                stable = (phase == "transfer" and min(self.caps) > 20. and min(self.shoes) > 20.
                          and d.xmat[self.rig.body, 8] > np.cos(np.deg2rad(15.))
                          and np.linalg.norm(d.qvel[3:6]) < 1.)
                stable_ticks = stable_ticks + 1 if stable else 0
                if observer is not None:
                    observer(g, self.k - 1, phase, self.caps, self.shoes, gap, row["forward_mm"] / 1000.)
                if done:
                    break
        finally:
            mujoco.set_mjcb_control(last_callback)
        fell = bool(info["fell"])
        readiness, cp, lean, pelvis = g.readiness(self.ready_q, points, 1)
        actual_tilt, ref_tilt = g.torso_angles()
        min_gap = min_gap if carry else -.030
        passed = (not fell and landing is not None and max(landing, error) <= .015 and min_gap >= .003
                  and not scuffs and max_dip <= 1 and drift <= .010 and stable_ticks >= ceil(STABLE_S / self.period))
        shoes = np.array([r["shoe_N"] for r in carry] or [0.])
        caps = np.array([r["cap_N"] for r in carry] or [300.])
        loss = np.mean(np.maximum(20. - shoes, 0.) + .35 * np.maximum(shoes - 40., 0.))
        cost = (75. * fell + 22. * (landing is None) + 240. * min(.25, error if landing is None else max(error, landing))
                + 1100. * max(0., .003 - min_gap) + 9. * scuffs / max(1, len(carry) * round(self.period / self.m.opt.timestep))
                + .026 * caps.mean() + .12 * loss + 2. * max(0, max_dip - 1) + 800. * max(0., drift - .010)
                + 24. * max(0., STABLE_S - stable_ticks * self.period) + 5. * (1. - readiness) - 20. * passed)
        carry_travel = ((carry[-1]["forward_mm"] - 1000. * (self.carry_origin[0] - self.anchors[1, 0])) / 1000.
                        if carry else 0.)
        return dict(seed=seed, passed=bool(passed), fell=fell, cost=float(cost), first_seated_unload_s=first_unload,
                    carry_started_s=self.start_carry, carry_s=len(carry) * self.period,
                    carry_forward_m=float(carry_travel), forward_m=rows[-1]["forward_mm"] / 1000.,
                    landing_error_m=landing, final_error_m=error,
                    min_clearance_m=float(min_gap), planned_min_clearance_m=min(planned, default=None),
                    min_carry_cap_N=float(caps.min()), mean_swing_cap_N=float(caps.mean()),
                    mean_shoe_N=float(shoes.mean()), max_shoe_dip_ticks=max_dip, scuff_substeps=scuffs,
                    stable_loaded_s=stable_ticks * self.period, stance_drift_m=float(drift),
                    ready_score=readiness, capture_error_m=cp, torso_error_deg=lean, pelvis_error_m=pelvis,
                    torso_actual_tilt_deg=actual_tilt, torso_reference_tilt_deg=ref_tilt), rows


def load_actor(path):
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    policy = PPO.load(path, device="cpu")
    policy.policy.set_training_mode(False)
    return policy
