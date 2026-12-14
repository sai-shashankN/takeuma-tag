"""Batched GPU version of the multi-step walker (rig/walking/v4/step_multistep.MultiStep and its run()).

One world per (parameter vector, seed). Physics in MuJoCo Warp, controller + IK in torch (float32 by default), one
CUDA graph per tick (gpu_step.Rollout._capture). Every option of the CPU walker is a per-world parameter, so a
population of different parameter vectors runs in one batch:

  step 1     StrappedController (repaired) lean -> pull -> swing -> plant, with FrozenPlant's clearance-crossing
             touchdown and plant brake, CapturePlant's re-aim at the predicted capture point, and MultiStep's
             short_start half step (re-aimed 10-18 cm, 0.20 s swing) and soft catch;
  then       ms_load -> (ms_pickup) -> ms_swing -> ms_plant, alternating stance on swing-tip touchdown; each swing is
             re-aimed every tick at the predicted capture point about the stance tip + margin + v_gain (vx - v_ref),
             lifted on the arc 1.4 L (1 - cos theta) + clearance (arc_gain, arc_clear), with the catch torque
             (catch_gain, catch_cancel, rear_soft), the hand pull and the lean_gain speed regulator;
  horizon    horizon_s per world (up to any length; the batch runs until every world has ended).

Phase codes: 0 lean, 1 pull, 2 swing, 3 plant, 4 transfer (never persists), 5 roll (unused),
6 ms_load, 7 ms_pickup, 8 ms_swing, 9 ms_plant.

    roll = MultiStepRollout(n_worlds, dr=None or DomainRandomization(), model=..., mount=...)
    res = roll.run(params_matrix([dict, ...]), seeds)
    rows = [gpu_row(res, i) for i in range(n_worlds)]      # step_multistep.run() style dicts

The model is a parameter (default takeuma_v4.2-warp.xml, the foot welded to its footrest).
"""
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp

import gpu_step as G
from gpu_step import (ARM_LEAD, DT, LEAN, LEAN_TIMEOUT, OMEGA, PLANT, PULL, SUBSTEPS, SWING, TICK, TRANSFER, c2c,
                      spd_solve)

HERE = Path(__file__).resolve().parent
RIG = HERE.parents[1]
V4 = RIG / "walking" / "v4"
# model name -> (Warp XML, mount pose); pass a (xml, mount) pair for any other strapped model with full-pose foot welds
MODELS = {"v4.2": (HERE / "takeuma_v4.2-warp.xml", HERE / "spec" / "mount-v4.2.json")}
MS_LOAD, MS_PICKUP, MS_SWING, MS_PLANT = 6, 7, 8, 9
PHASES = ("lean", "pull", "swing", "plant", "transfer", "roll", "ms_load", "ms_pickup", "ms_swing", "ms_plant")
# step_multistep.P keys in parameter-matrix order (after the 10 step-1 parameters, gpu_step.NAMES)
MS_KEYS = ("arc_clear", "arc_gain", "soft_s", "soft_gap", "margin", "load_s", "load_share", "press", "hand_pull",
           "min_swing_frac", "swing_s", "descent_s", "lift_m", "min_step", "max_step", "land_pitch", "knee_drop",
           "body_lean", "lateral", "horizon_s", "v_ref", "v_gain", "lean_gain", "catch_fix", "short_start",
           "catch_gain", "rear_soft", "catch_cancel", "back_tilt_max", "reach_lift_m", "reach_descent_s")
FIRST_SWING_S = .30          # step_frozen_plant.SWING_S
FIRST_DESCENT_S = .06        # step_cp_plant.DESCENT (the CPU walker's step-1 descent_s)
MAX_CATCHES = 64


def defaults():
    """step_multistep.P (read-only import of the CPU walker)."""
    import step_multistep as ms
    return dict(ms.P)


def frozen_step1():
    """The 10 frozen step-1 parameters the CPU walker uses (step_frozen_plant.load_inputs)."""
    p = json.loads((V4 / "step-part7" / "validation.json").read_text())["params"]
    return np.array([p[n] for n in G.NAMES])


def params_matrix(dicts, base=None):
    """List of step_multistep option dicts -> (N, 10 + len(MS_KEYS)) float matrix."""
    P0 = defaults() if base is None else base
    frozen = frozen_step1()
    rows = []
    for d in dicts:
        p = dict(P0, **d)
        rows.append(np.r_[frozen, [float(p[k]) for k in MS_KEYS]])
    return np.array(rows)


def score(r, strap_penalty=False):
    """Use the CPU search score. Keep the legacy keyword for callers."""
    import step_search_multistep as S
    return S.score(r)


class MultiStepRollout(G.Rollout):
    n_params = len(G.NAMES) + len(MS_KEYS)

    def __init__(self, n_worlds, model="v4.2", **k):
        xml, mount = MODELS[model] if isinstance(model, str) else model
        k.setdefault("dtype", torch.float32)
        super().__init__(n_worlds, model=xml, mount=mount, **k)
        self.model_name = model
        if self.dtype == torch.float32:
            # time is substep * DT in float32; ages near 10 s carry ~1e-6 s of rounding
            self.time_epsilon = 2e-6
        m, dev, fo = self.mjm, self.dev, self.float_options
        self.floor_z = float(m.geom_pos[self.floor, 2])
        names = [m.actuator(i).name for i in range(m.nu)]
        side = torch.stack([torch.tensor([n.startswith(p) for n in names], device=dev) for p in ("left_", "right_")])
        self.side_joints = side                                         # (2, nu)
        self.side_legs = side & ~self.arm_mask                          # (2, nu)
        self.side_arms = side & self.arm_mask
        self.hand = [m.body(f"{s}_hand").id for s in ("left", "right")]
        self.palm = torch.as_tensor([m.site(f"{s}_palm").id for s in ("left", "right")], device=dev)
        self.palm_i = [m.site(f"{s}_palm").id for s in ("left", "right")]
        self.pole_t = torch.as_tensor(self.pole, device=dev)
        self.pole_anc32 = torch.stack([self.kin.anc[b] for b in self.pole]).to(torch.float32)   # (2, nv)
        ax0 = self.pole0[:, :, 2]                                       # mounted pole axes (2, 3)
        self.pole_mount = torch.atan2(ax0[:, 0], ax0[:, 2])             # (2,)
        self.ar = torch.arange(n_worlds, device=dev)
        self.ar2 = torch.arange(2, device=dev)
        if not self.welded:
            raise ValueError("the walker needs the full-pose foot welds (v4.2 style models)")
        self.eye14 = torch.eye(14, dtype=torch.float64, device=dev)
        self.eye15 = torch.eye(15, dtype=torch.float64, device=dev)
        self.eye18 = torch.eye(18, **fo)
        # dense mass matrix from Warp's sparse M (gather index of mj_fullM)
        d2 = mujoco.MjData(m)
        d2.M[:] = np.arange(1, m.nM + 1)
        idx = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d2, idx)
        idx = idx.astype(np.int64).reshape(-1)
        self.M_idx = torch.as_tensor(np.maximum(idx - 1, 0), device=dev)
        self.M_nz = torch.as_tensor(idx > 0, device=dev)
        self.t_M = wp.to_torch(self.wd.M)

    # ------------------------------------------------------------------------------------------ measurements
    def weld_rows(self):
        return self.t_efc_J[:, :12].to(self.dtype)

    def mass_dense(self):
        nv = self.mjm.nv
        M = self.t_M[:, self.M_idx] * self.M_nz
        return M.reshape(-1, nv, nv).double()

    def tip_speeds(self):
        """|xy velocity| of both caps' lowest points (pre-integration pose, new qvel), (N, 2)."""
        cd = self.t_cdof
        out = []
        for s in range(2):
            qv = self.t_qvel * self.pole_anc32[s]
            ang = (cd[:, :, :3] * qv[..., None]).sum(1)
            lin = (cd[:, :, 3:] * qv[..., None]).sum(1)
            p = self.t_geom_xpos[:, self.tip[s]] - self.c_down32
            vel = lin + torch.cross(ang, p - self.t_subtree_com[:, self.rider], dim=-1)
            out.append(vel[:, :2].norm(dim=-1))
        return torch.stack(out, -1).to(self.dtype)

    # ------------------------------------------------------------------------------------------ state
    def _init_controller(self, P):
        n0 = len(G.NAMES)
        super()._init_controller(P[:, :n0])
        self.P = P
        N, fo, dev = self.N, self.float_options, self.dev
        for k, col in zip(MS_KEYS, P[:, n0:].unbind(1)):
            setattr(self, "p_" + k, col.clone())
        self.back_tilt = torch.full((N,), -90., **fo)
        self.back_timer = torch.zeros((N, 2), **fo)
        self.catch_fix = self.p_catch_fix > .5
        self.short_start = self.p_short_start > .5
        self.soft_on = self.p_soft_s > 0.
        self.first_height = self.height.clone()
        self.first_origin = float(self.tip0[1, 0])
        ss = self.short_start
        self.lean = torch.where(ss, self.lean * .80, self.lean)
        self.vmin = torch.where(ss, self.vmin * .85, self.vmin)
        self.dmin = torch.where(ss, self.dmin * .65, self.dmin)
        z = lambda *s: torch.zeros(N, *s, **fo)
        B = lambda: torch.zeros(N, dtype=torch.bool, device=dev)
        L = lambda: torch.zeros(N, dtype=torch.long, device=dev)
        self.stance = torch.full((N,), -1, dtype=torch.long, device=dev)
        self.last_clear, self.has_last_clear = z(), B()
        self.prev_clear, self.has_prev_clear = z(), B()
        self.descent_xyz = z(3)
        self.pred_last = z()
        self.ms_enter, self.swing_t0, self.catch_time = z(), z(), z()
        self.swing_start, self.goal, self.descent_from = z(3), z(3), z(3)
        self.arc_lift, self.xi_pred = z(), z()
        self.reach_fraction = z()
        self.plant_descent_s = self.p_descent_s.clone()
        self.support_ticks, self.ready_ticks = L(), L()
        self.catch_anchor, self.catch_com = z(2, 3), z(3)
        self.n_steps, self.n_rejected, self.n_release = L(), L(), L()
        self.attempts, self.scuff_count = L(), L()
        K = MAX_CATCHES
        self.st_t, self.st_x, self.st_err, self.st_shortfall = z(K), z(K), z(K), z(K)
        self.st_com_x = z(K)
        self.initial_com_xy, self.last_com_xy = z(2), z(2)
        self.st_side = torch.zeros(N, K, dtype=torch.long, device=dev)
        self.slip2 = z(2)
        self.vx_now = z()
        self.os_sum, self.os_n = z(), L()
        self.w_min = torch.full((N,), float("inf"), **fo)
        self.w_max = torch.full((N,), -float("inf"), **fo)
        self.rec_vx_max = torch.full((N,), -float("inf"), **fo)
        self.horizon_ticks = torch.round(self.p_horizon_s / TICK).long()

    def transfer_timeout(self):
        return 99.

    # ------------------------------------------------------------------------------------------ helpers
    def _log_catch(self, mask, t, side, x, err, protected_cp, com_x):
        slot = (torch.arange(MAX_CATCHES, device=self.dev)[None] == self.n_steps[:, None]) & mask[:, None]
        self.st_t = torch.where(slot, t[:, None], self.st_t)
        self.st_side = torch.where(slot, side[:, None], self.st_side)
        self.st_x = torch.where(slot, x[:, None], self.st_x)
        self.st_err = torch.where(slot, err[:, None], self.st_err)
        self.st_shortfall = torch.where(slot, (protected_cp - x)[:, None], self.st_shortfall)
        self.st_com_x = torch.where(slot, com_x[:, None], self.st_com_x)
        self.n_steps = self.n_steps + mask.long()

    def _set_side(self, arr, side, value, mask):
        """arr (N, 2, 3): arr[i, side[i]] = value[i] where mask."""
        oh = (self.ar2[None] == side[:, None]) & mask[:, None]
        return torch.where(oh[..., None], value[:, None], arr)

    # ------------------------------------------------------------------------------------------ advance
    def advance(self, t, com, v, tips, caps, active):
        eps = self.time_epsilon
        vx = v[:, 0]
        xi = com[:, 0] + vx / OMEGA
        protected_cp = com[:, 0] + vx.clamp_min(.20) / OMEGA
        self.initial_com_xy = torch.where((active & (self.tick == 0))[:, None], com[:, :2], self.initial_com_xy)
        self.last_com_xy = torch.where(active[:, None], com[:, :2], self.last_com_xy)
        m1 = active & (self.stance < 0)
        m2 = active & (self.stance >= 0)
        ar = self.ar
        newcatch = torch.zeros_like(active)

        # ---------------- multi-step machine (worlds already past step 1)
        st = self.stance.clamp_min(0)
        sw = 1 - st
        tip_st, tip_sw = tips[ar, st], tips[ar, sw]
        cap_st, cap_sw = caps[ar, st], caps[ar, sw]
        clearance = tip_sw[:, 2] - self.r - self.floor_z
        loaded = cap_st >= self.p_load_share * self.weight
        ph = self.phase
        in_load = m2 & (ph == MS_LOAD)
        self.support_ticks = torch.where(in_load, torch.where(loaded, self.support_ticks + 1, 0), self.support_ticks)
        safe = loaded & (cap_sw < 50.)
        self.ready_ticks = torch.where(in_load, torch.where(safe, self.ready_ticks + 1, 0), self.ready_ticks)
        to_pick = in_load & self.catch_fix & (self.support_ticks >= 2)
        self.phase = torch.where(to_pick, MS_PICKUP, self.phase)
        self.ms_enter = torch.where(to_pick, t, self.ms_enter)
        in_pick = m2 & (self.phase == MS_PICKUP) & (t > self.ms_enter)
        self.ready_ticks = torch.where(in_pick, torch.where(safe, self.ready_ticks + 1, 0), self.ready_ticks)
        rel_cf = (self.phase == MS_PICKUP) & (self.ready_ticks >= 2) & (cap_sw < 50.) & \
            (t - self.ms_enter >= .036 - eps)
        rel_nc = (self.phase == MS_LOAD) & (t - self.ms_enter >= self.p_load_s - eps) & loaded
        release = m2 & torch.where(self.catch_fix, rel_cf, rel_nc)
        self.n_release = self.n_release + release.long()
        self.attempts = self.attempts + release.long()
        self.phase = torch.where(release, MS_SWING, self.phase)
        self.ms_enter = torch.where(release, t, self.ms_enter)
        self.swing_start = torch.where(release[:, None], tip_sw, self.swing_start)
        self.goal = torch.where(release[:, None], tip_sw, self.goal)
        self.swing_t0 = torch.where(release, t, self.swing_t0)
        hand = self.ctx["st"]["site_xpos"][ar, self.palm[sw]]
        reach = (hand - tip_sw).norm(dim=-1)
        back = torch.atan2(hand[:, 0] - tip_sw[:, 0], hand[:, 2] - tip_sw[:, 2]).abs()
        arc = self.p_arc_gain * reach * (1. - torch.cos(back)) + self.p_arc_clear
        self.arc_lift = torch.where(release, arc, self.arc_lift)
        is_sw, is_pl = self.phase == MS_SWING, self.phase == MS_PLANT
        mov = m2 & (is_sw | is_pl)
        age = t - self.ms_enter
        remaining = torch.where(is_sw, (self.p_swing_s - age).clamp_min(0.) + self.p_descent_s,
                                (self.plant_descent_s - age).clamp_min(0.))
        x_st = tip_st[:, 0]
        self.xi_pred = torch.where(mov, x_st + (xi - x_st) * torch.exp(OMEGA * remaining), self.xi_pred)
        sw_now = mov & is_sw
        gx = (self.xi_pred + self.p_margin + self.p_v_gain * (vx - self.p_v_ref))
        gx = torch.minimum(torch.maximum(gx, x_st + self.p_min_step), x_st + self.p_max_step)
        self.goal[:, 0] = torch.where(sw_now, gx, self.goal[:, 0])
        self.reach_fraction = torch.where(sw_now, ((gx - tip_sw[:, 0]) / .10).clamp(0., 1.), self.reach_fraction)
        to_plant = sw_now & (age >= self.p_swing_s - eps)
        self.phase = torch.where(to_plant, MS_PLANT, self.phase)
        self.ms_enter = torch.where(to_plant, t, self.ms_enter)
        self.descent_from = torch.where(to_plant[:, None], self.cap_targets[ar, sw], self.descent_from)
        self.plant_descent_s = torch.where(to_plant, self.p_descent_s + self.p_reach_descent_s * self.reach_fraction,
                                          self.plant_descent_s)
        swing_frac = (t - self.swing_t0) / (self.p_swing_s + self.p_descent_s)
        descending = self.has_prev_clear & (self.prev_clear > 0.) & (clearance <= 0.)
        scuff = mov & descending & (is_sw | (self.goal[:, 0] - tip_sw[:, 0] > .04))
        self.scuff_count = self.scuff_count + scuff.long()
        contact = mov & descending & (swing_frac >= self.p_min_swing_frac)
        advance_x = tip_sw[:, 0] - tip_st[:, 0]
        reject = contact & self.catch_fix & (advance_x <= .03)
        self.n_rejected = self.n_rejected + reject.long()
        catch = contact & ~reject
        self._log_catch(catch, t, sw, tip_sw[:, 0], tip_sw[:, 0] - self.xi_pred, protected_cp, com[:, 0])
        pressed = tip_sw.clone()
        pressed[:, 2] = self.tip0[sw, 2] - self.p_press
        self.cap_targets = self._set_side(self.cap_targets, sw, pressed, catch)
        self.stance = torch.where(catch, sw, self.stance)
        self.phase = torch.where(catch, MS_LOAD, self.phase)
        self.ms_enter = torch.where(catch, t, self.ms_enter)
        newcatch = newcatch | catch
        self.prev_clear = torch.where(m2, clearance, self.prev_clear)
        self.has_prev_clear = self.has_prev_clear | m2

        # ---------------- step 1: StrappedController.advance (repaired) + FrozenPlant + CapturePlant + MultiStep
        upd = lambda old, new, mask: torch.where(mask if new.dim() == 1 else mask[:, None], new, old)
        prev = self.phase.clone()
        last, have_last, last_measured = self.speed_smooth.clone(), self.have_last.clone(), self.last_measured.clone()
        self.last_measured = upd(self.last_measured, vx, m1)
        self.speed_smooth = upd(self.speed_smooth, torch.where(have_last, .65 * last + .35 * vx, vx), m1)
        self.have_last = self.have_last | m1
        ahead = com[:, 0] - tips[:, 0, 0]
        in_lean = m1 & (self.phase == LEAN) & (t < LEAN_TIMEOUT)
        boost = torch.minimum(torch.full_like(t, .45),
                              self.lean_boost + TICK * 2.8 * (self.vmin - self.speed_smooth).clamp_min(0.))
        self.lean_boost = upd(self.lean_boost, boost, in_lean)
        trig = in_lean & (vx >= self.vmin) & have_last & (self.speed_smooth > last + .00015) & \
            (vx > last_measured) & (ahead >= self.dmin)
        self.lean_fraction = upd(self.lean_fraction, self.lean_progress(t), trig)
        self.swing_t = upd(self.swing_t, t, trig)
        self.swing_vx = upd(self.swing_vx, vx, trig)
        self.has_swing = self.has_swing | trig
        self.attempts = self.attempts + trig.long()
        self.enter = upd(self.enter, t, trig)
        self.phase = upd(self.phase, torch.full_like(self.phase, PULL), trig)
        to_swing = m1 & ~in_lean & (self.phase == PULL) & (t - self.enter >= ARM_LEAD - eps)
        self.phase = upd(self.phase, torch.full_like(self.phase, SWING), to_swing)
        self.enter = upd(self.enter, t, to_swing)
        self.leg_drive_s = upd(self.leg_drive_s, t, to_swing)
        moving = m1 & ((self.phase == PULL) | (self.phase == SWING) | (self.phase == PLANT))
        self.clear = self.clear | (moving & (tips[:, 1, 2] - self.r > .002) & (caps[:, 1] < 5.))
        height_now = tips[:, 1, 2] - self.r - self.floor_z
        cross1 = moving & self.has_last_clear & (self.last_clear > 0.) & (height_now <= 0.)
        early1 = (prev == PULL) | (prev == SWING)
        self.scuff_count = self.scuff_count + (cross1 & (early1 | (self.right_goal[:, 0] - tips[:, 1, 0] > .04))).long()
        touch = moving & self.clear & self.has_last_clear & (self.last_clear > 0.) & (height_now <= 0.)
        self.touch_t = upd(self.touch_t, t, touch)
        self.touch_vx = upd(self.touch_vx, vx, touch)
        self.touch_x = upd(self.touch_x, tips[:, 1, 0] - self.tip0[1, 0], touch)
        self.touch_xy = upd(self.touch_xy, tips[:, 1, :2], touch)
        goal = self.right_goal.clone()
        goal[:, :2] = tips[:, 1, :2]
        self.right_goal = upd(self.right_goal, goal, touch)
        self.com_at_contact = upd(self.com_at_contact, com, touch)
        self.has_touch = self.has_touch | touch
        self.phase = upd(self.phase, torch.full_like(self.phase, TRANSFER), touch)
        self.enter = upd(self.enter, t, touch)
        first_swing = torch.where(self.short_start, .20, FIRST_SWING_S)
        to_plant1 = moving & ~touch & (self.phase == SWING) & (t - self.enter >= first_swing - eps)
        self.plant_action_start = upd(self.plant_action_start, self.cap_targets[:, 1], to_plant1)
        self.phase = upd(self.phase, torch.full_like(self.phase, PLANT), to_plant1)
        self.enter = upd(self.enter, t, to_plant1)
        origin = self.first_origin
        # FrozenPlant: plan from the capture point when the pull starts; descent pose; last clearance
        lp = m1 & (prev == LEAN) & (self.phase == PULL)
        planned = (xi).clamp(origin + .20, origin + .40)
        step = planned - origin
        h = torch.minimum(self.height * step / self.step, (.028 + (step - .20) / .20 * .022).clamp(.028, .050))
        self.right_goal[:, 0] = torch.where(lp, planned, self.right_goal[:, 0])
        self.height = torch.where(lp, h, self.height)
        self.step = torch.where(lp, step, self.step)
        np_ = m1 & (prev != PLANT) & (self.phase == PLANT)
        dxyz = torch.cat((self.right_goal[:, :2], (self.tip0[1, 2] + self.height)[:, None]), 1)
        self.descent_xyz = torch.where(np_[:, None], dxyz, self.descent_xyz)
        self.last_clear = torch.where(m1, height_now, self.last_clear)
        self.has_last_clear = self.has_last_clear | m1
        # CapturePlant: re-aim at the predicted touchdown capture point about the left tip
        ps = m1 & ((self.phase == PULL) | (self.phase == SWING))
        is_pull = self.phase == PULL
        age1 = t - self.enter
        x_l = tips[:, 0, 0]
        rem = torch.where(is_pull, (ARM_LEAD - age1).clamp_min(0.) + FIRST_SWING_S,
                          (FIRST_SWING_S - age1).clamp_min(0.)) + FIRST_DESCENT_S
        xi_td = x_l + (xi - x_l) * torch.exp(OMEGA * rem)
        g = (xi_td + self.p_margin).clamp(origin + .20, origin + .45)
        step = g - origin
        h = torch.minimum(self.height * step / self.step.clamp_min(1e-3),
                          (.028 + (step - .20) / .25 * .027).clamp(.028, .055))
        self.right_goal[:, 0] = torch.where(ps, g, self.right_goal[:, 0])
        self.height = torch.where(ps, h, self.height)
        self.step = torch.where(ps, step, self.step)
        self.pred_last = torch.where(ps, xi_td, self.pred_last)
        # MultiStep: step 1 touched down -> first catch, stance on the right pole
        td = m1 & (self.phase == TRANSFER)
        one = torch.ones_like(self.stance)
        self._log_catch(td, t, one, tips[:, 1, 0], tips[:, 1, 0] - self.pred_last, protected_cp, com[:, 0])
        pressed = tips[:, 1].clone()
        pressed[:, 2] = self.tip0[1, 2] - self.p_press
        self.cap_targets = self._set_side(self.cap_targets, one, pressed, td)
        self.stance = torch.where(td, 1, self.stance)
        self.phase = torch.where(td, MS_LOAD, self.phase)
        self.ms_enter = torch.where(td, t, self.ms_enter)
        newcatch = newcatch | td
        # MultiStep short start: re-aim the first step 10-18 cm ahead, 0.20 s swing
        ssw = ps & ~td & self.short_start
        rem2 = torch.where(is_pull, (ARM_LEAD - age1).clamp_min(0.) + .20, (.20 - age1).clamp_min(0.)) + FIRST_DESCENT_S
        forecast = x_l + (xi - x_l) * torch.exp(OMEGA * rem2)
        g2 = (forecast + self.p_margin).clamp(origin + .10, origin + .18)
        self.right_goal[:, 0] = torch.where(ssw, g2, self.right_goal[:, 0])
        self.pred_last = torch.where(ssw, forecast, self.pred_last)
        self.step = torch.where(ssw, g2 - origin, self.step)
        self.height = torch.where(ssw, self.first_height * (g2 - origin) / .237, self.height)

        # ---------------- init_catch (catch_fix): anchor both tips, restart the IK from the measured pose
        nc = newcatch & self.catch_fix
        self.support_ticks = torch.where(nc, 0, self.support_ticks)
        self.ready_ticks = torch.where(nc, 0, self.ready_ticks)
        self.catch_time = torch.where(nc, t, self.catch_time)
        anchor = tips.clone()
        anchor[:, :, 2] = self.floor_z + self.r - .0015
        self.catch_anchor = torch.where(nc[:, None, None], anchor, self.catch_anchor)
        self.catch_com = torch.where(nc[:, None], com, self.catch_com)
        self.q = torch.where(nc[:, None], self.ctx["q"], self.q)
        self.have_prev_v = self.have_prev_v & ~nc
        self.acc = torch.where(nc[:, None], 0., self.acc)

    # ------------------------------------------------------------------------------------------ targets
    def measured_pole_angles(self):
        R = self.ctx["st"]["xmat"][:, self.pole_t]                         # (N, 2, 3, 3)
        return torch.atan2(R[..., 0, 2], R[..., 2, 2]) - self.pole_mount

    def targets(self, t, com, v, phase):
        share, body_pitch, pole, com_t, cap = super().targets(t, com, v, phase)
        ar = self.ar
        # step 1: FrozenPlant swing / plant cap, MultiStep short-start x and soft catch
        age1 = t - self.enter
        s1, p1 = phase == SWING, phase == PLANT
        sxy = self.tip0[1, :2] + c2c(age1 / FIRST_SWING_S)[:, None] * (self.right_goal[:, :2] - self.tip0[1, :2])
        sx = torch.where(self.short_start, self.first_origin + c2c(age1 / .20) * self.step, sxy[:, 0])
        sz = self.tip0[1, 2] + self.height * c2c(age1 / .14)
        dz = self.descent_xyz[:, 2]
        f = c2c(age1 / FIRST_DESCENT_S)
        pz = (1. - f) * dz + f * (self.floor_z + self.r - .004)
        f2 = c2c(age1 / self.p_soft_s.clamp_min(1e-6))
        pz = torch.where(self.soft_on, (1. - f2) * dz + f2 * (self.floor_z + self.r + self.p_soft_gap), pz)
        swing_cap = torch.stack((sx, sxy[:, 1], sz), -1)
        plant_cap = torch.cat((self.descent_xyz[:, :2], pz[:, None]), 1)
        cap = cap.clone()
        cap[:, 1] = torch.where(s1[:, None], swing_cap, torch.where(p1[:, None], plant_cap, cap[:, 1]))

        # multi-step phases
        ms = self.stance >= 0
        st = self.stance.clamp_min(0)
        sw = 1 - st
        vx = v[:, 0]
        cf = self.catch_fix
        age = t - self.ms_enter
        lean = torch.deg2rad(self.lean)
        lean_scale = (1. - self.p_lean_gain * (vx - self.p_v_ref)).clamp(0., 1.5)
        bp = self.p_body_lean * lean_scale * lean * (1. - .48 * self.split)
        load = (phase == MS_LOAD) | (phase == MS_PICKUP)
        msw, mpl = phase == MS_SWING, phase == MS_PLANT
        old = self.cap_targets
        cap_st = torch.where(cf[:, None], self.catch_anchor[ar, st], old[ar, st])
        share_cf = .70 + .30 * c2c((t - self.catch_time) / .084)
        share_nc = .5 + .5 * c2c(age / self.p_load_s.clamp_min(1e-6))
        share_st = torch.where(load, torch.where(cf, share_cf, share_nc), torch.ones_like(t))
        fs = c2c(age / self.p_swing_s)
        up = c2c(age / .10)
        s_xy = self.swing_start[:, :2] + fs[:, None] * (self.goal[:, :2] - self.swing_start[:, :2])
        arc = self.arc_lift * torch.sin(np.pi * (fs / .9).clamp(0., 1.))
        s_z = self.tip0[sw, 2] + torch.maximum(self.p_lift_m * up * (1. - .5 * fs), arc)
        s_z = s_z + self.p_reach_lift_m * self.reach_fraction * up
        gp = c2c(age / self.p_descent_s)
        target = self.goal.clone()
        target[:, 2] = self.floor_z + self.r + self.p_soft_gap
        p_cap = (1. - gp)[:, None] * self.descent_from + gp[:, None] * target
        gz = c2c(age / self.plant_descent_s)
        p_cap[:, 2] = (1. - gz) * self.descent_from[:, 2] + gz * target[:, 2]
        cap_sw = torch.where((load & cf)[:, None], self.catch_anchor[ar, sw],
                             torch.where(msw[:, None], torch.cat((s_xy, s_z[:, None]), 1),
                                         torch.where(mpl[:, None], p_cap, old[ar, sw])))
        oh_st = self.ar2[None] == st[:, None]
        ms_cap = torch.where(oh_st[..., None], cap_st[:, None], cap_sw[:, None])
        ms_share = torch.where(st == 1, share_st, 1. - share_st)
        meas = self.measured_pole_angles()
        f_land = torch.where(mpl, torch.ones_like(t), torch.where(msw, fs, torch.zeros_like(t)))
        a_sw = (1. - f_land) * meas[ar, sw] + f_land * self.p_land_pitch
        ms_pole = torch.where(oh_st, meas, a_sw[:, None])
        mcom = self.com0.expand(self.N, 3).clone()
        mcom[:, 2] = mcom[:, 2] - (.025 + self.p_knee_drop)
        mcom[:, 0] = com[:, 0] + .012 + vx.clamp_min(0.) * TICK
        centre = .5 * (self.tip0[0, 1] + self.tip0[1, 1])
        y_st = ms_cap[ar, st, 1]
        mcom[:, 1] = y_st + self.p_lateral * torch.sign(centre - y_st)
        blend = c2c((t - self.catch_time) / .14)
        err = self.catch_anchor[ar, st, 0] - (com[:, 0] + vx / OMEGA)
        cf_com = torch.stack((com[:, 0] + (.35 * err).clamp(-.030, .020),
                              (1. - blend) * self.catch_com[:, 1] + blend * mcom[:, 1],
                              (1. - blend) * self.catch_com[:, 2] + blend * mcom[:, 2]), -1)
        mcom = torch.where(cf[:, None], cf_com, mcom)

        share = torch.where(ms, ms_share, share)
        body_pitch = torch.where(ms, bp, body_pitch)
        pole = torch.where(ms[:, None], ms_pole, pole)
        com_t = torch.where(ms[:, None], mcom, com_t)
        cap = torch.where(ms[:, None, None], ms_cap, cap)
        return share, body_pitch, pole, com_t, cap

    def observe(self, t, com, v, tips, caps, st, active):
        self.vx_now = v[:, 0]

    # ------------------------------------------------------------------------------------------ command
    def command(self, t, q_sim, st, com, v, active):
        N, kin = self.N, self.kin
        ar = self.ar
        share, body_pitch, pole_angles, com_t, cap = self.targets(t, com, v, self.phase)
        self.cap_targets = torch.where(active[:, None, None], cap, self.cap_targets)
        self.load_share = share
        bias = self.q0_t.expand(N, -1).clone()
        bias[:, self.ankles] -= (.5 * body_pitch * self.split)[:, None]
        bias[:, self.hips] += (.45 * body_pitch * (1. - self.split))[:, None]
        poles = G.roty(pole_angles.reshape(-1)).reshape(N, 2, 3, 3) @ self.pole0[None]
        targets = G.IKTargets(com_t.contiguous(), G.roty(body_pitch).contiguous(), bias, poles.contiguous(),
                              self.cap_targets.contiguous())
        q_before = self.q
        q_new, _, failed, info = self.ik.step(q_before, targets, active0=self.ik_active)
        self.ik_active = info["active_limits"]
        passes = self.ik.passes if torch.is_tensor(self.ik.passes) else torch.full_like(self.ik_pass_max, self.ik.passes)
        self.ik_pass_sum = self.ik_pass_sum + torch.where(active, passes.to(self.dtype), 0.)
        self.ik_pass_max = torch.maximum(self.ik_pass_max, torch.where(active, passes.int(), 0))
        self.ik_calls = self.ik_calls + active.long()
        self.qp_failures += (failed & active).long()
        self.q = torch.where(active[:, None], q_new, q_before)
        v_ref = kin.difference(q_before, self.q) / TICK
        acc = .75 * self.acc + .25 * ((v_ref - self.previous_v) / TICK).clamp(-10., 10.)
        self.acc = torch.where((self.have_prev_v & active)[:, None], acc, self.acc)
        self.previous_v = torch.where(active[:, None], v_ref, self.previous_v)
        self.have_prev_v = self.have_prev_v | active
        need = self.t_bias.to(self.dtype) - self.t_passive.to(self.dtype) + self.mulM(self.acc)
        pivot = (1. - share)[:, None] * self.cap_targets[:, 0, :2] + share[:, None] * self.cap_targets[:, 1, :2]
        horiz = (self.weight / 1.20 * (com[:, :2] - pivot)).clamp(-.32 * self.weight, .32 * self.weight)
        total = torch.cat((horiz, torch.full((N, 1), self.weight, **self.float_options)), 1)
        geom_xpos = st["geom_xpos"]
        cap_jacs = []
        for side, portion in enumerate((1. - share, share)):
            J = kin.jac_point(st, self.pole[side], geom_xpos[:, self.tip[side]] - self.c_down)
            cap_jacs.append(J)
            need = need - (J.transpose(1, 2) @ (portion[:, None] * total)[..., None])[..., 0]
        qerr = kin.difference(q_sim, self.q)[:, self.act_dof]
        qvel = self.t_qvel.to(self.dtype)
        kp = torch.where(self.arm_mask, self.arm[:, None], .77) * self.kp
        kv = torch.where(self.arm_mask, self.arm.clamp_min(.28)[:, None], .8) * (-self.bias2)
        requested = need[:, self.act_dof] + kp * qerr + kv * (v_ref[:, self.act_dof] - qvel[:, self.act_dof])
        weld = self.weld_rows()
        # drive_lean (lean phase only)
        lean = self.phase == LEAN
        fixed = torch.cat((weld, *cap_jacs), 1)
        jx = st["jac_com"][:, 0]
        A = fixed @ fixed.transpose(1, 2) + 1e-5 * self.eye18
        forward = jx - (fixed.transpose(1, 2) @ spd_solve(A, fixed @ jx[..., None]))[..., 0]
        speed_gap = self.vmin - v[:, 0]
        ahead_gap = self.dmin + .015 - (com[:, 0] - geom_xpos[:, self.tip[0], 0])
        ramp = c2c(t / .35)
        drive = (ramp * (9000. * ahead_gap + 1800. * speed_gap).clamp(-140., 900.))[:, None] * forward[:, self.act_dof]
        requested = requested + torch.where(lean[:, None], drive, torch.zeros_like(drive))
        # allocate: remove torque in directions the welds already constrain
        mapping = weld[:, :, self.act_dof].transpose(1, 2) / self.flim[None, :, None]
        reg = self.c_reg
        desired = requested / self.flim
        matrix = mapping.transpose(1, 2) @ mapping + reg.T @ reg
        rhs = (mapping.transpose(1, 2) @ desired[..., None])[..., 0]
        reaction = spd_solve(matrix, rhs[..., None])[..., 0]
        for side in range(2):
            s0 = 6 * side
            normal = st["geom_xmat"][:, self.peg[side], :, 2]
            hit = (reaction[:, s0:s0 + 3] * normal).sum(-1) > 50.
            axis = (self.c_axes[side][None] @ normal[..., None])[..., 0]
            matrix = matrix + torch.where(hit[:, None, None], .002 * axis[:, :, None] * axis[:, None, :], 0.)
            rhs = rhs + torch.where(hit[:, None], .1 * axis, 0.)
        reaction = spd_solve(matrix, rhs[..., None])[..., 0]
        requested = requested - (weld[:, :, self.act_dof].transpose(1, 2) @ reaction[..., None])[..., 0]
        # hand pull: step 1 (38 N, right hand, pull + swing); multi-step (hand_pull N, swing-side hand, pickup + swing)
        ms = self.stance >= 0
        st_i = self.stance.clamp_min(0)
        sw_i = 1 - st_i
        palms = st["site_xpos"][:, self.palm]                               # (N, 2, 3)
        Jp = torch.stack([kin.jac_point(st, self.hand[s], palms[:, s])[:, 2, self.act_dof] for s in range(2)], 1)
        pulling = ~ms & ((self.phase == PULL) | (self.phase == SWING))
        elapsed = t - self.swing_t
        pull1 = torch.where(pulling, 38. * ((elapsed + TICK) / .036).clamp(0., 1.) * (1. - c2c((elapsed - .10) / .16)),
                            torch.zeros_like(t))
        age = t - self.ms_enter
        pulling_ms = ms & ((self.phase == MS_PICKUP) | (self.phase == MS_SWING))
        pull2 = torch.where(pulling_ms, self.p_hand_pull * ((age + TICK) / .036).clamp(0., 1.)
                            * (1. - c2c((age - .12) / .14)), torch.zeros_like(t))
        side = torch.where(ms, sw_i, 1)
        arm = self.side_arms[side]                                          # (N, nu)
        requested = requested + arm * Jp[ar, side] * (pull1 + pull2)[:, None]
        # task torques: FrozenPlant plant brake (step 1) and the multi-step catch
        requested = self.plant_brake(requested, st, qvel, weld, cap_jacs[0])
        requested = self.catch_torque(requested, st, qvel, weld)
        ratio = (requested.abs() / self.flim).amax(1)
        tau = torch.maximum(torch.minimum(requested, self.flim), -self.flim)
        damp = self.bias2 * qvel[:, self.act_dof]
        cmd = torch.maximum(torch.minimum(q_sim[:, self.qadr] + (tau - damp) / self.kp, self.hi), self.lo)
        initial = c2c(t / .14)[:, None]
        return (1. - initial) * self.u0_t + initial * cmd, ratio

    def plant_brake(self, requested, st, qvel, weld, left_cap_jac):
        """FrozenPlant.add_task_torque: brake the right cap in the step-1 plant, projected off the welds and left cap."""
        on = (self.stance < 0) & (self.phase == PLANT)
        f64 = torch.float64
        jac = self.kin.jac_point(st, self.pole[1], st["geom_xpos"][:, self.tip[1]]).to(f64)
        pos = st["geom_xpos"][:, self.tip[1]].to(f64)
        vel = (jac @ qvel.to(f64)[..., None])[..., 0][:, :2]
        desired = (7. * (self.cap_targets[:, 1, :2].to(f64) - pos[:, :2])).clamp(-.10, .10)
        force = (300. * (desired - vel)).clamp(-160., 160.)
        fixed = torch.cat((weld.to(f64), left_cap_jac.to(f64)), 1)
        A = fixed @ fixed.transpose(1, 2) + 1e-5 * self.eye15
        proj = jac[:, :2] - (fixed.transpose(1, 2) @ spd_solve(A, fixed @ jac[:, :2].transpose(1, 2))).transpose(1, 2)
        add = (proj[:, :, self.act_dof].transpose(1, 2) @ force[..., None])[..., 0]
        return requested + torch.where(on[:, None], add, 0.).to(self.dtype)

    def catch_torque(self, requested, st, qvel, weld):
        """MultiStep.add_task_torque (catch_fix): hold the stance cap on the floor through the loop-eliminated response."""
        ar = self.ar
        ms = (self.stance >= 0) & self.catch_fix
        st_i = self.stance.clamp_min(0)
        sw_i = 1 - st_i
        ph = self.phase
        loadp = (ph == MS_LOAD) | (ph == MS_PICKUP)
        rear = self.side_legs[sw_i]
        requested = torch.where((ms & loadp)[:, None] & rear, requested * self.p_rear_soft[:, None], requested)
        f64 = torch.float64
        gx = st["geom_xpos"]
        J2 = torch.stack([self.kin.jac_point(st, self.pole[s], gx[:, self.tip[s]]) for s in range(2)], 1)
        jac = J2[ar, st_i].to(f64)                                          # (N, 3, nv)
        vel_z = (jac[:, 2] * qvel.to(f64)).sum(-1)
        C = torch.cat((weld.to(f64), jac[:, :2]), 1)
        M = self.mass_dense()
        L = torch.linalg.cholesky_ex(M)[0]
        X = torch.cholesky_solve(torch.cat((C.transpose(1, 2), jac[:, 2:3].transpose(1, 2)), 2), L)
        inv_j, raw = X[..., :-1], X[..., -1]
        S = C @ inv_j + .003 * self.eye14
        y = spd_solve(S, (C @ raw[..., None]))
        response = raw - (inv_j @ y)[..., 0]
        z = gx[ar, self.tip_t[st_i], 2].to(f64)
        goal_z = self.catch_anchor[ar, st_i, 2].to(f64)
        desired = self.p_catch_gain.to(f64) * (1700. * (goal_z - z) - 65. * vel_z).clamp(-80., 0.)
        effect = response[:, self.act_dof] * self.side_joints[st_i]
        leg = self.side_legs[st_i]
        upward = (effect * requested.to(f64) * leg).sum(-1)
        desired = torch.where(loadp, desired - self.p_catch_cancel.to(f64) * upward.clamp_min(0.), desired)
        flim = self.flim.to(f64)
        add = effect * (desired / ((effect * effect).sum(-1) + .004))[:, None]
        add = torch.maximum(torch.minimum(add, .48 * flim), -.48 * flim)
        return requested + torch.where(ms[:, None], add, 0.).to(self.dtype)

    # ------------------------------------------------------------------------------------------ accounting
    def observe_substep(self, tension, caps, active):
        on = active[:, None] & (self.n_steps > 0)[:, None] & (caps >= 20.)
        self.slip2 = self.slip2 + torch.where(on, DT * self.tip_speeds(), 0.)

    def post_tick(self, caps, active):
        vx = self.vx_now
        late = active & (self.time > 1.0)
        self.os_sum = self.os_sum + torch.where(late, (vx - .6).clamp_min(0.), 0.)
        self.os_n = self.os_n + late.long()
        walk = active & (self.n_steps > 0)
        self.w_min = torch.where(walk, torch.minimum(self.w_min, vx), self.w_min)
        self.w_max = torch.where(walk, torch.maximum(self.w_max, vx), self.w_max)
        self.rec_vx_max = torch.where(active, torch.maximum(self.rec_vx_max, vx), self.rec_vx_max)

    def _init_metrics(self, record_q):
        self.max_ticks = int(self.horizon_ticks.max())
        N, fo, dev = self.N, self.float_options, self.dev
        saved = G.MAX_TICKS
        G.MAX_TICKS = self.max_ticks           # buffers sized for the longest horizon in the batch
        try:
            super()._init_metrics(record_q)
        finally:
            G.MAX_TICKS = saved

    def _post(self):
        """gpu_step.Rollout._post with a per-world horizon."""
        active = self.active_now
        caps = self.cap_loads()
        self.tail = torch.where(active[:, None], torch.cat((self.tail[:, 1:], caps[:, 1:2]), 1), self.tail)
        Rm = G.quat_to_mat(self.t_qpos.to(self.dtype)[:, 3:7])
        com_z = self.sim_com_z()
        fall = active & ((Rm[:, 2, 2] < np.cos(np.pi / 6)) | (com_z < 1.))
        # Owner's rule (step_multistep.run): a stilt on the ground must never lean back past vertical (tip ahead of top)
        ax = self.t_geom_xmat[:, self.tip_t, :, 2].to(self.dtype)                      # (N, 2, 3) pole axes
        grounded = self.t_geom_xpos[:, self.tip_t, 2].to(self.dtype) < .03
        back = torch.rad2deg(torch.atan2(-ax[..., 0], ax[..., 2]))
        back = torch.where(grounded, back, torch.full_like(back, -90.))
        self.back_tilt = torch.where(active, torch.maximum(self.back_tilt, back.amax(1)), self.back_tilt)
        # relaxed rule (step_multistep.BACK_HOLD_*): up to back_tilt_max (6 deg) at touchdown, but not > 2 deg for > 150 ms
        self.back_timer = torch.where(grounded & (back > 2.), self.back_timer + TICK, torch.zeros_like(self.back_timer))
        fall = fall | (active & ((back.amax(1) > self.p_back_tilt_max) | (self.back_timer.amax(1) > .15)))
        self.fell = self.fell | fall
        self.post_tick(caps, active)
        stop = active & (fall | self.premature)
        last = active & (self.tick >= self.horizon_ticks - 1)
        self.end_s = torch.where(stop | last, self.time, self.end_s)
        self.end_right = torch.where(stop | last, caps[:, 1], self.end_right)
        self.phase_rec.index_copy_(1, self.tick.clamp_max(self.max_ticks - 1),
                                   torch.where(active, self.phase, -1).to(torch.int8)[:, None])
        if self.q_idx.numel():
            k = (self.tick + 1).clamp_max(self.max_ticks)
            self.q_rec.index_copy_(1, k, self.t_qpos[self.q_idx].to(self.dtype)[:, None])
            self.caps_rec.index_copy_(1, k, caps[self.q_idx][:, None])
            self.q_live.index_copy_(1, k, active[self.q_idx][:, None])
        self.active = active & ~stop & ~last
        self.tick.add_(1)

    def _run(self, params, seeds, dr_seed, record_phase, record_q):
        with wp.ScopedStream(wp.get_device(self.dev).stream):
            self.reset(params, seeds, dr_seed)
            self._init_metrics(record_q)
            self._tick()
            graph = self._capture() if self.use_graphs else None
            executed = 1
            while executed < self.max_ticks:
                if graph is not None:
                    graph()
                else:
                    self._tick()
                executed += 1
                if executed % 16 == 0 and not bool(self.active.any()):
                    break
        self.executed_ticks = executed
        return self._result(record_phase)

    def _result(self, record_phase=True):
        T = lambda x: x.cpu().numpy()
        out = dict(fell=T(self.fell), premature_liftoff=T(self.premature), no_lean=T(~self.has_swing),
                   end_s=T(self.end_s), n_steps=T(self.n_steps), st_t=T(self.st_t), st_side=T(self.st_side),
                   st_x=T(self.st_x), st_err=T(self.st_err), peak_strap=T(self.peak_tension.amax(1)),
                   st_shortfall=T(self.st_shortfall), attempts=T(self.attempts), scuff_count=T(self.scuff_count),
                   st_com_x=T(self.st_com_x), com_displacement_xy=T(self.last_com_xy - self.initial_com_xy),
                   slip=T(self.slip2), os_sum=T(self.os_sum), os_n=T(self.os_n), w_min=T(self.w_min),
                   w_max=T(self.w_max), peak_vx=T(self.rec_vx_max), phase_end=T(self.phase),
                   rejected=T(self.n_rejected), releases=T(self.n_release), ik_failures=T(self.qp_failures),
                   swing_t=T(torch.where(self.has_swing, self.swing_t, torch.nan)), back_tilt=T(self.back_tilt))
        ph = self.phase_rec.cpu().numpy()
        used = int(np.max(np.nonzero((ph >= 0).any(0))[0], initial=-1)) + 1
        if record_phase:
            out["phase"] = ph[:, :used]
        out["active_ticks"] = used
        live, qs = self.q_live.cpu().numpy(), self.q_rec.cpu().numpy()
        caps = self.caps_rec.cpu().numpy()
        out["q"] = {i: qs[k][live[k]] for k, i in enumerate(self.q_idx.tolist())}
        out["caps_N"] = {i: caps[k][live[k]] for k, i in enumerate(self.q_idx.tolist())}
        return out


def gpu_row(res, i, seed=None):
    """step_multistep.run()-style dict for world i (plus over_speed and the search score)."""
    n = int(res["n_steps"][i])
    k = min(n, MAX_CATCHES)
    steps = [(round(float(res["st_t"][i, j]), 3), int(res["st_side"][i, j]), round(float(res["st_x"][i, j]), 3),
              round(1000 * float(res["st_err"][i, j]))) for j in range(k)]
    capture_error = [abs(float(res["st_err"][i, j])) for j in range(k)]
    walking = n > 0 and np.isfinite(res["w_min"][i])
    slip = res["slip"][i]
    peak_strap = float(res["peak_strap"][i])
    common = bool(not res["fell"][i] and walking and res["w_min"][i] >= .20 and res["w_max"][i] <= .60
                  and np.max(slip) <= .020)
    gates = {f"gate_{g}": bool(common and len(capture_error) >= g and max(capture_error[:g]) <= .030) for g in (2, 4)}
    os_n = int(res["os_n"][i])
    r = dict(seed=seed, fell=bool(res["fell"][i]), end_s=float(res["end_s"][i]), n_steps=n, steps=steps,
             peak_vx=float(res["peak_vx"][i]), peak_strap_N=peak_strap, phase_end=PHASES[int(res["phase_end"][i])],
             rejected_contacts=int(res["rejected"][i]), releases=int(res["releases"][i]),
             attempts=int(res["attempts"][i]), protected_shortfalls=res["st_shortfall"][i, :k].tolist(),
             scuff_count=int(res["scuff_count"][i]),
             catch_com_x=res["st_com_x"][i, :k].tolist(), com_displacement_xy=res["com_displacement_xy"][i].tolist(),
             slip_mm=(1000 * slip).tolist(),
             walk_vx_range=[float(res["w_min"][i]), float(res["w_max"][i])] if walking else None,
             over_speed=float(res["os_sum"][i] / os_n) if os_n else 0., back_tilt_deg=float(res["back_tilt"][i]), **gates)
    r["score"] = score(r)
    return r
