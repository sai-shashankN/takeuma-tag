"""Continuous alternating steps (owner): the next step catches the fall, no stopping on one pole.

Step 1 is part 7c / iteration 4's capture-point-aimed right step. From its touchdown on, a generic alternating machine runs:
  ms_load  - brief load-up of the new stance pole (share ramps onto it)
  ms_swing - the trailing pole is picked up (lift in the first ~0.1 s) and swung forward along an arc, re-aimed every tick at the
             predicted touchdown capture point about the stance tip:  x_st + (xi - x_st) * exp(OMEGA * T_remaining) + margin
  ms_plant - final descent; touchdown is a clearance crossing on the swing cap. Then stance and swing swap.
Mid-stance pose (owner's sketch): body leaning forward, stance knee bent (CoM target lowered), the swing pole landing near vertical.

python step_multistep.py            # four-seed corrected and short-start panels
"""
import json
import sys

import mujoco
import numpy as np

import step_event as event
import step_frozen_plant as fp
import step_cp_plant as cp
from step_capture import OMEGA

OUT = event.HERE / "step-part9"
P = dict(arc_clear=.03, arc_gain=1.4, soft_s=.10, soft_gap=.001, margin=.04, load_s=.02, load_share=.45, press=.004, hand_pull=60., min_swing_frac=.6, swing_s=.30, descent_s=.06, lift_m=.08, min_step=.10, max_step=.35, back_tilt_max=6.0,
         land_pitch=-.17, knee_drop=.03, body_lean=1.0, lateral=.012,
         horizon_s=4.0, v_ref=.40, v_gain=.25, lean_gain=1.5, catch_fix=True, short_start=False, catch_gain=2., rear_soft=0., catch_cancel=2.,
         reach_lift_m=0., reach_descent_s=0.)


BACK_HOLD_DEG, BACK_HOLD_S = 2.0, .15


class MultiStep(cp.CapturePlant):
    def __init__(self, ref, params, repaired, p=None):
        super().__init__(ref, params, repaired)
        self.p = dict(P, **(p or {}))
        self.transfer_timeout = 99.
        self.horizon_s = float(self.p["horizon_s"])
        self.stance = None
        self.steps = []          # (time, side, x of the tip, x error to predicted capture point)
        self.protected_shortfalls = []
        self.catch_com_x = []
        self.initial_com_xy = None
        self.last_com_xy = None
        self.attempts = 0
        self.ms_enter = None
        self.swing_start = None
        self.goal = None
        self.prev_clear = None
        self.xi_pred = None
        self.support_ticks = 0
        self.ready_ticks = 0
        self.catch_anchor = None
        self.catch_com = None
        self.release_log = []
        self.rejected_contacts = []
        self.reach_events = []
        self.scuff_count = 0
        self.reach_sample = None
        self.reach_age_start = None
        self.reach_fraction = 0.
        self.plant_descent_s = self.p["descent_s"]
        self.first_origin = self.cap0[1,0]
        self.first_height = self.height
        if self.p["short_start"]:
            self.lean *= .80
            self.vmin *= .85
            self.dmin *= .65

    # -- state machine -------------------------------------------------------------------------------------------------
    def observe_reach(self, t, side, tip, goal, prediction, com, v, descent, crossing=None, phase=None):
        clearance = float(tip[2] - self.ref.r - self.floor_z)
        x_tip = float(tip[0])
        x_cp = float(com[0] + v[0] / OMEGA)
        previous = self.reach_sample
        self.reach_sample = (t, x_tip, x_cp, clearance)
        if crossing is None:
            crossing = previous is not None and previous[3] > 0. >= clearance
        if not (crossing or descent):
            return
        stage = phase or self.phase
        goal_gap = float(goal - x_tip)
        scuff = crossing and (stage in ("pull", "swing", "ms_swing") or goal_gap > .04)
        self.scuff_count += int(scuff)
        dt = t - previous[0] if previous is not None else 0.
        self.reach_events.append(dict(
            t=t, side=side, phase=stage, swing_s=t-self.reach_age_start,
            crossing=bool(crossing), planned_descent=descent, scuff=bool(scuff),
            tip_x=x_tip, goal_x=float(goal), capture_x=x_cp,
            predicted_capture_x=prediction, clearance_m=clearance,
            shortfall_m=x_cp-x_tip, goal_gap_m=goal_gap,
            tip_vx=(x_tip-previous[1])/dt if dt > 0. else None,
            capture_vx=(x_cp-previous[2])/dt if dt > 0. else None,
        ))

    def advance(self, d, com, v, tips, shoes, caps):
        t = float(d.time)
        self.last_com_xy = com[:2].copy()
        if self.initial_com_xy is None:
            self.initial_com_xy = self.last_com_xy
        if self.stance is None:
            phase_before = self.phase
            goal_before = float(self.right_goal[0])
            super().advance(d, com, v, tips, shoes, caps)
            self.attempts += int(phase_before == "lean" and self.phase == "pull")
            if self.phase == "transfer":                       # step 1 has touched down
                prediction = self.aim_log[-1][2] if self.aim_log else None
                self.steps.append((t, 1, float(tips[1, 0]),
                                   float(tips[1, 0]-prediction) if prediction is not None else None))
                self.protected_shortfalls.append(float(com[0] + max(v[0], .20) / OMEGA - tips[1, 0]))
                self.catch_com_x.append(float(com[0]))
                self.stance = 1
                self.cap_targets[1] = tips[1].copy()
                self.cap_targets[1, 2] = self.cap0[1, 2] - self.p["press"]
                self.phase, self.ms_enter = "ms_load", t
                self.init_catch(d,com,tips)
            elif self.p["short_start"] and self.phase in ("pull","swing"):
                age = t-self.enter
                remaining = ((max(self.arm_lead-age,0.)+.20) if self.phase == "pull"
                             else max(.20-age,0.))+self.descent_s
                left = float(tips[0,0])
                xi = float(com[0]+v[0]/OMEGA)
                forecast = left+(xi-left)*np.exp(OMEGA*remaining)
                self.right_goal[0] = np.clip(forecast+self.p["margin"],self.first_origin+.10,self.first_origin+.18)
                self.aim_log[-1] = (t,xi,float(forecast),float(self.right_goal[0]))
                self.step = self.right_goal[0]-self.first_origin
                self.height = self.first_height*self.step/.237
                self.planned_x = float(self.right_goal[0])
            if self.swing is not None and (self.stance is None or self.phase == "ms_load"):
                self.reach_age_start = self.swing["t"]
                touchdown = self.stance is not None
                self.observe_reach(
                    t, 1, tips[1], goal_before if touchdown else self.right_goal[0],
                    self.aim_log[-1][2] if self.aim_log else None, com, v,
                    phase_before == "swing" and self.phase == "plant", phase=phase_before,
                )
            return
        st, sw = self.stance, 1 - self.stance
        clearance = float(tips[sw, 2] - self.ref.r - self.floor_z)
        loaded = caps[st] >= self.p["load_share"]*self.ref.weight
        if self.phase == "ms_load":
            self.support_ticks = self.support_ticks+1 if loaded else 0
            safe = loaded and caps[sw] < 50.
            self.ready_ticks = self.ready_ticks+1 if safe else 0
        if (self.p["catch_fix"] and self.phase == "ms_load" and self.pickup_support_ready()
                and self.pickup_allowed(com,tips[st])):
            self.phase,self.ms_enter = "ms_pickup",t
        if self.phase == "ms_pickup" and t > self.ms_enter:
            self.ready_ticks = self.ready_ticks+1 if loaded and caps[sw]<50. else 0
        release = (self.phase == "ms_pickup" and self.ready_ticks >= 2 and caps[sw] < 50.
                   and self.hand_ready(t) and self.pickup_allowed(com,tips[st])
                   if self.p["catch_fix"] else self.phase == "ms_load"
                   and t-self.ms_enter >= self.p["load_s"]-1e-9 and loaded)
        if release:
            self.attempts += 1
            self.release_log.append(dict(t=t,stance=st,stance_N=float(caps[st]),trailing_N=float(caps[sw])))

            self.phase, self.ms_enter = "ms_swing", t
            self.swing_start = tips[sw].copy()
            self.goal = tips[sw].copy()
            self.swing_t0 = t
            self.reach_age_start = t
            self.reach_sample = None
            # Pendulum about the hand (owner's sketch): the tip dips by L(1 - cos theta) as a pole tilted theta back
            # passes vertical, so the lift has to grow with how far back the trailing pole starts.
            hand = d.site(("left_palm", "right_palm")[sw]).xpos
            reach = float(np.linalg.norm(hand - tips[sw]))
            back = abs(float(np.arctan2(hand[0] - tips[sw, 0], hand[2] - tips[sw, 2])))
            self.arc_lift = self.p["arc_gain"] * reach * (1. - np.cos(back)) + self.p["arc_clear"]
            self.arc_log = getattr(self, "arc_log", []) + [(round(t, 3), sw, round(np.degrees(back), 1),
                                                            round(reach, 3), round(self.arc_lift, 3))]
        if self.phase in ("ms_swing", "ms_plant"):
            phase_before = self.phase
            age = t - self.ms_enter
            remaining = (max(self.p["swing_s"] - age, 0.) + self.p["descent_s"]) if self.phase == "ms_swing" \
                else max(self.plant_descent_s - age, 0.)
            x_st = float(tips[st, 0])
            xi = float(com[0] + v[0] / OMEGA)
            self.xi_pred = x_st + (xi - x_st) * np.exp(OMEGA * remaining)
            if self.phase == "ms_swing":
                # speed regulator (owner: steer by step length): step past the capture point when too fast, short of it when slow
                dv = float(v[0]) - self.p["v_ref"]
                self.goal[0] = float(np.clip(self.xi_pred + self.p["margin"] + self.p["v_gain"] * dv, x_st + self.p["min_step"],
                                             x_st + self.p["max_step"]))
                self.reach_fraction = float(np.clip((self.goal[0] - tips[sw, 0]) / .10, 0., 1.))
                if self.descent_allowed(age,tips[sw],tips[st],clearance):
                    self.phase, self.ms_enter = "ms_plant", t
                    self.descent_from = self.cap_targets[sw].copy()
                    self.plant_descent_s = self.p["descent_s"] + self.p["reach_descent_s"] * self.reach_fraction
            swing_frac = (t - self.swing_t0) / (self.p["swing_s"] + self.p["descent_s"])
            descending_contact = self.prev_clear is not None and self.prev_clear > 0. >= clearance
            self.observe_reach(t, sw, tips[sw], self.goal[0], float(self.xi_pred), com, v,
                               phase_before == "ms_swing" and self.phase == "ms_plant", descending_contact,
                               phase_before)
            if descending_contact and self.contact_allowed(swing_frac):
                advance = float(tips[sw,0]-tips[st,0])
                if self.p["catch_fix"] and advance <= .03:
                    self.rejected_contacts.append(dict(t=t,side=sw,advance_m=advance))
                    self.prev_clear = clearance
                    return
                self.steps.append((t, sw, float(tips[sw, 0]), float(tips[sw, 0] - self.xi_pred)))
                self.protected_shortfalls.append(float(com[0] + max(v[0], .20) / OMEGA - tips[sw, 0]))
                self.catch_com_x.append(float(com[0]))
                self.cap_targets[sw] = tips[sw].copy()
                self.cap_targets[sw, 2] = self.cap0[sw, 2] - self.p["press"]
                self.stance = sw
                self.phase, self.ms_enter = "ms_load", t
                self.init_catch(d,com,tips)
        self.prev_clear = clearance

    def pickup_support_ready(self):
        return self.support_ticks >= 2

    def pickup_allowed(self,com,stance_tip):
        return True

    def hand_ready(self,t):
        return t-self.ms_enter >= .036-1e-9

    def rear_effort(self):
        return self.p["rear_soft"]

    def descent_allowed(self,age,swing_tip,stance_tip,clearance):
        return age >= self.p["swing_s"]-1e-9

    def contact_allowed(self,swing_frac):
        return swing_frac >= self.p["min_swing_frac"]

    def start_descent(self,t,progress,capture_x):
        if self.p["short_start"]:
            return t-self.enter >= .20-1e-9
        return super().start_descent(t,progress,capture_x)

    def init_catch(self,d,com,tips):
        if not self.p["catch_fix"]:
            return
        self.support_ticks = self.ready_ticks = 0
        self.catch_time = float(d.time)
        self.catch_anchor = tips.copy()
        self.catch_anchor[:,2] = self.floor_z+self.ref.r-.0015
        self.catch_com = com.copy()
        self.cfg.update(d.qpos)
        self.q = d.qpos.copy()
        self.previous_v = None
        self.acc[:] = 0.

    def add_task_torque(self,d,requested):
        if not self.p["catch_fix"] or self.stance is None:
            return super().add_task_torque(d,requested)
        if self.phase not in ("ms_load","ms_pickup","ms_swing","ms_plant"):
            return
        f,m = self.ref,self.m
        st = self.stance
        sw = 1-st
        # Suppress trailing-leg extension while the new support is taking load.
        is_rear_leg = np.array([n.startswith(("left_","right_")[sw]) for n in self.act_names]) & ~self.arm_mask
        if self.phase in ("ms_load","ms_pickup"):
            requested[is_rear_leg] *= self.rear_effort()

        # Predict the stance cap's vertical response to actuator torque with
        # both rigid foot loops eliminated; include horizontal stance friction.
        jac = np.empty((3,m.nv))
        mujoco.mj_jacGeom(m,d,jac,None,f.tip[st])
        vel_z = float(jac[2]@d.qvel)
        weld = d.efc_J.reshape(d.nefc,m.nv)[np.concatenate(event.strap_rows(f,d))]
        C = np.vstack((weld,jac[:2]))
        mass = np.empty((m.nv,m.nv))
        mujoco.mj_fullM(m,d,mass)
        inv_j = np.linalg.solve(mass,C.T)
        raw = np.linalg.solve(mass,jac[2])
        response = raw-inv_j@np.linalg.solve(C@inv_j+.003*np.eye(len(C)),C@raw)
        gain = self.p["catch_gain"]
        z = d.geom_xpos[f.tip[st],2]
        goal_z = self.catch_anchor[st,2]
        # Hold support at the floor, with a fast velocity brake to prevent the
        # rebound from becoming a second liftoff.
        desired = gain*np.clip(1700.*(goal_z-z)-65.*vel_z,-80.,0.)
        effect = response[f.act_dof]
        stance_joints = np.array([n.startswith(("left_","right_")[st]) for n in self.act_names])
        effect = effect*stance_joints
        if self.phase in ("ms_load","ms_pickup"):
            stance_leg = stance_joints & ~self.arm_mask
            upward = float(effect[stance_leg]@requested[stance_leg])
            desired -= self.p["catch_cancel"]*max(0.,upward)
        requested += np.clip(effect*desired/(effect@effect+.004),-.48*f.flim,.48*f.flim)

    # -- targets ---------------------------------------------------------------------------------------------------------
    def targets(self, t, com, v):
        if self.stance is None:
            out = super().targets(t, com, v)
            if self.phase == "swing" and self.p["short_start"]:
                f = event.c2_move(np.clip((t-self.enter)/.20,0.,1.))
                self.cap_targets[1,0] = self.first_origin+f*self.step
            if self.phase == "plant" and self.p["soft_s"]:
                # soft catch: ease down to just above the floor so contact happens at ~zero vertical speed
                f = event.c2_move(np.clip((t - self.enter) / self.p["soft_s"], 0., 1.))
                ground = self.floor_z + self.ref.r + self.p["soft_gap"]
                self.cap_targets[1, 2] = (1. - f) * self.descent_xyz[2] + f * ground
            return out
        st, sw = self.stance, 1 - self.stance
        p = self.p
        age = t - self.ms_enter
        lean = np.deg2rad(self.lean)
        lean_scale = float(np.clip(1. - p["lean_gain"] * (float(v[0]) - p["v_ref"]), 0., 1.5))   # less lean when fast
        body_pitch = p["body_lean"] * lean_scale * lean * (1. - .48 * self.split)
        share_st = 1.
        if p["catch_fix"]:
            self.cap_targets[st] = self.catch_anchor[st]
        if self.phase in ("ms_load","ms_pickup"):
            if p["catch_fix"]:
                share_st = .70+.30*event.c2_move(np.clip((t-self.catch_time)/.084,0.,1.))
                self.cap_targets[sw] = self.catch_anchor[sw]
            else:
                share_st = .5+.5*event.c2_move(np.clip(age/p["load_s"],0.,1.))
        elif self.phase == "ms_swing":
            f = event.c2_move(np.clip(age / p["swing_s"], 0., 1.))
            up = event.c2_move(np.clip(age / .10, 0., 1.))
            self.cap_targets[sw, :2] = self.swing_start[:2] + f * (self.goal[:2] - self.swing_start[:2])
            arc = self.arc_lift * np.sin(np.pi * np.clip(f / .9, 0., 1.)) if hasattr(self, "arc_lift") else 0.
            self.cap_targets[sw, 2] = self.cap0[sw, 2] + max(p["lift_m"] * up * (1. - .5 * f), arc)
            self.cap_targets[sw, 2] += p["reach_lift_m"] * self.reach_fraction * up
        else:                                                                    # ms_plant
            g = event.c2_move(np.clip(age / p["descent_s"], 0., 1.))
            target = self.goal.copy()
            target[2] = self.floor_z + self.ref.r + self.p["soft_gap"]
            self.cap_targets[sw] = (1. - g) * self.descent_from + g * target
            gz = event.c2_move(np.clip(age / self.plant_descent_s, 0., 1.))
            self.cap_targets[sw, 2] = (1. - gz) * self.descent_from[2] + gz * target[2]
        share = share_st if st == 1 else 1. - share_st
        # stance pole free to roll: target its current angle; swing pole heads to near vertical
        angles = [0., 0.]
        angles[st] = self.measured_pole_angle(st)
        f_land = 1. if self.phase == "ms_plant" else (event.c2_move(np.clip(age / p["swing_s"], 0., 1.))
                                                       if self.phase == "ms_swing" else 0.)
        angles[sw] = (1. - f_land) * self.measured_pole_angle(sw) + f_land * p["land_pitch"]
        com_target = self.com0.copy()
        com_target[2] -= .025 + p["knee_drop"]
        com_target[0] = com[0] + .012 + max(float(v[0]), 0.) * event.TICK
        centre = .5 * (self.cap0[0, 1] + self.cap0[1, 1])
        y_st = self.cap_targets[st, 1]
        com_target[1] = y_st + p["lateral"] * np.sign(centre - y_st)
        if p["catch_fix"]:
            blend = event.c2_move(np.clip((t-self.catch_time)/.14,0.,1.))
            centre_x = self.catch_anchor[st,0]
            # Continue forward from the catch while limiting additional lean
            # when the capture point already leads the stance cap.
            error = centre_x-(com[0]+v[0]/OMEGA)
            com_target[0] = com[0]+np.clip(.35*error,-.030,.020)
            com_target[1] = (1.-blend)*self.catch_com[1]+blend*com_target[1]
            com_target[2] = (1.-blend)*self.catch_com[2]+blend*com_target[2]
        self.load_share = float(share)
        return float(share), body_pitch, angles, com_target

    def measured_pole_angle(self, side):
        """Pole pitch relative to its mounted orientation (the IK pole task's convention)."""
        d = self.ref.rig.d
        body = self.ref.pole[side]
        ax = d.xmat[body].reshape(3, 3)[:, 2]
        now = np.arctan2(ax[0], ax[2])
        ax0 = self.pole0_axis[side]
        return float(now - np.arctan2(ax0[0], ax0[2]))

    def allow_rear_lift(self):
        return False

    def hand_pull(self, d, t):
        if self.stance is None:
            return super().hand_pull(d, t)
        self.arm_pull_N = 0.
        if self.phase not in ("ms_pickup","ms_swing"):
            return np.zeros(len(self.ref.act_dof))
        sw = 1 - self.stance
        age = t - self.ms_enter
        rise = np.clip((age + event.TICK) / .036, 0., 1.)
        fade = 1. - event.c2_move(np.clip((age - .12) / .14, 0., 1.))
        self.arm_pull_N = float(self.p["hand_pull"] * rise * fade)
        side = ("left", "right")[sw]
        palm = d.site(f"{side}_palm").xpos
        jac = event.point_jac(self.m, d, self.ref.m.body(f"{side}_hand").id, palm)
        mask = self.arm_mask & np.array([n.startswith(side + "_") for n in self.act_names])
        return mask * jac[2, self.ref.act_dof] * self.arm_pull_N


def run(ref, frozen, seed, p=None, record=False, *, controller=MultiStep):
    params = np.r_[frozen, cp.DESCENT, 0., P["margin"] if not p or "margin" not in p else p["margin"]]
    ctrl = controller(ref, params, True, p)
    ctrl.initial_goal_x = float(ctrl.right_goal[0])
    m = ref.m
    d0 = mujoco.MjData(m)
    d0.qpos[:] = ref.q0
    mujoco.mj_kinematics(m, d0)
    ctrl.pole0_axis = [d0.xmat[b].reshape(3, 3)[:, 2].copy() for b in ref.pole]
    slip = np.zeros(2)
    observe = getattr(ctrl,"observe_substep",None)
    ctrl.max_back_tilt = 0.
    ctrl.tilt_fail = False
    tilt_limit = float(ctrl.p.get("back_tilt_max", P["back_tilt_max"]))
    back_timer = np.zeros(2)
    def sample_slip(data,dt):
        if observe is not None:
            observe(data,dt)
        # Owner's rule, relaxed (the owner's own landing pose has the stilt ~3 deg back): a planted stilt may land
        # leaning back up to BACK_TILT_MAX (6 deg) while the body vaults over it, but it is a fall if it leans back
        # more than that, or stays more than BACK_HOLD_DEG (2 deg) back for longer than BACK_HOLD_S (150 ms).
        for side in range(2):
            if data.geom_xpos[ref.tip[side]][2] < .03:
                ax = data.xmat[ref.pole[side]].reshape(3, 3)[:, 2]
                back = float(np.degrees(np.arctan2(-ax[0], ax[2])))
                ctrl.max_back_tilt = max(ctrl.max_back_tilt, back)
                back_timer[side] = back_timer[side] + dt if back > BACK_HOLD_DEG else 0.
                if back > tilt_limit or back_timer[side] > BACK_HOLD_S:
                    ctrl.tilt_fail = True
            else:
                back_timer[side] = 0.
        if not ctrl.steps:
            return
        _,loads,_ = ref.rig.loads()
        for side in np.flatnonzero(loads>=20.):
            point = data.geom_xpos[ref.tip[side]]-[0.,0.,ref.r]
            jac = event.point_jac(m,data,ref.pole[side],point)
            slip[side] += dt*np.linalg.norm((jac@data.qvel)[:2])
    case, trace = event.simulate(ref, params[:-1], seed, record=True, controller_factory=lambda *_: ctrl,
                                 step_observer=sample_slip)
    vx = [r["com_vx"] for r in trace if "com_vx" in r]
    walking_vx = [r["com_vx"] for r in trace if ctrl.steps and r["t"] >= ctrl.steps[0][0] and "com_vx" in r]
    capture_error = [abs(e) for _,_,_,e in ctrl.steps if e is not None]
    common = (not case["fell"] and walking_vx and min(walking_vx) >= .20 and max(walking_vx) <= .60
              and np.max(slip)<=.020)
    strict = {f"gate_{n}":bool(common and len(capture_error)>=n and max(capture_error[:n])<=.030)
              for n in (2,4)}
    out = dict(seed=seed, fell=bool(case["fell"]), end_s=case["end_s"], n_steps=len(ctrl.steps),
               forward_fall=bool(case["fell"] and ref.rig.d.xmat[ref.rider, 2] > 0.),
               scuff_count=ctrl.scuff_count, reach_events=ctrl.reach_events,
               attempts=ctrl.attempts, protected_shortfalls=ctrl.protected_shortfalls,
               catch_com_x=ctrl.catch_com_x, com_displacement_xy=(ctrl.last_com_xy-ctrl.initial_com_xy).tolist(),
               back_tilt_deg=round(ctrl.max_back_tilt, 2), tilt_fail=bool(ctrl.tilt_fail),
               steps=[(round(a, 3), b, round(c, 3), None if e is None else round(1000 * e)) for a, b, c, e in ctrl.steps],
               peak_vx=max(vx) if vx else None, peak_strap_N=float(max(case.get("peak_strap_tension_N") or [0.])),
               phase_end=ctrl.phase, arcs=getattr(ctrl, "arc_log", []), releases=ctrl.release_log,
               rejected_contacts=ctrl.rejected_contacts, slip_mm=(1000*slip).tolist(),
               walk_vx_range=[min(walking_vx),max(walking_vx)] if walking_vx else None, **strict)
    return out, (trace if record else None)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    event.OUT = OUT
    ref, frozen = fp.load_inputs()
    panels = {}
    for label, options in (("corrected", {}), ("short-start", {"short_start":True})):
        runs = [run(ref,frozen,seed,options,record=True) for seed in range(4)]
        best,trace = max(runs,key=lambda item:(item[0]["n_steps"],-item[0]["peak_vx"],item[0]["end_s"]))
        end = "falls" if best["fell"] else "stays upright"
        event.publish(ref,f"{label}-best",trace,
                      f'The {label.replace("-"," ")} controller records {best["n_steps"]} alternating catches and {end}.')
        panels[label] = dict(params=dict(P,**options),rows=[row for row,_ in runs],best_seed=best["seed"])
        print(label,[(r["seed"],r["n_steps"],r["fell"],round(r["peak_vx"],2),r["gate_2"],r["gate_4"])
                     for r,_ in runs],flush=True)
    event.write_json(OUT/"panel.json",panels)


if __name__ == "__main__":
    main()
