"""Batched GPU version of the v4.2 state-triggered step (StrappedController, repaired=True) and its simulate().

One world per (parameter vector, seed). Physics runs in MuJoCo Warp (float32, takeuma_v4.2-warp.xml). The controller,
the IK (batch_ik.BatchIK) and measurements run in selectable torch precision, mirroring spec/step_event.py line by line:

    roll = Rollout(n_worlds)
    res = roll.run(params (N, 10), seeds (N,), dr=None or DomainRandomization(...))

`res` holds per-world tensors with the same meaning as the CPU simulate() result dict, plus the phase per tick.
Phase codes: 0 lean, 1 pull, 2 swing, 3 plant, 4 transfer, 5 roll.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp
import mujoco_warp as mjw
from mujoco_warp._src.support import mul_m

from batch_ik import BatchIK, IKTargets
from ik_warp import warp_stream
from kin_torch import Kin, quat_to_mat

HERE = Path(__file__).resolve().parent
RIG = HERE.parents[1]
CPU_MODEL = RIG / "takeuma_v4.2.xml"
WARP_MODEL = HERE / "takeuma_v4.2-warp.xml"
MOUNT = HERE / "spec" / "mount-v4.2.json"

TICK, DT, SUBSTEPS = .012, .002, 6
OMEGA = float(np.sqrt(9.81 / 1.2))
LEAN_TIMEOUT = 1.50
MAX_TICKS = round(4.0 / TICK)
ARM_LEAD = .048
TRANSFER_TIMEOUT = .90
LEAN, PULL, SWING, PLANT, TRANSFER, ROLL = range(6)
PHASES = ("lean", "pull", "swing", "plant", "transfer", "roll")
NAMES = ("pole_pitch_deg", "ankle_share", "step_m", "swing_m", "plant_progress", "lift_share",
         "arm_impedance", "trigger_vx", "trigger_ahead_m", "transfer_s")


def c2(x):
    return x**3 * (10. + x * (-15. + 6. * x))


def c2c(x):
    return c2(x.clamp(0., 1.))


def spd_solve(A, B):
    """A X = B for symmetric positive definite A (Cholesky: no host sync, capture-safe)."""
    return torch.cholesky_solve(B, torch.linalg.cholesky_ex(A)[0])


def roty(angle):
    """(N,) -> (N, 3, 3) rotation about y (mink SO3.from_y_radians)."""
    c, s = torch.cos(angle), torch.sin(angle)
    z, o = torch.zeros_like(angle), torch.ones_like(angle)
    return torch.stack((c, z, s, z, o, z, -s, z, c), -1).reshape(-1, 3, 3)


@dataclass
class DomainRandomization:
    friction: float = .20      # +-20 % on every geom and pair friction coefficient (one factor per world)
    mass: float = .05          # +-5 % per body (mass and inertia scaled together)
    push_N: float = 25.        # horizontal push on the rider, uniform magnitude in [0, push_N]
    push_s: float = .10        # push duration
    push_window: tuple = (.30, 2.0)   # push start time range [s]


class Rollout:
    n_params = len(NAMES)

    def __init__(self, n_worlds, device="cuda", nconmax=48, njmax=160, dr: DomainRandomization | None = None,
                 use_graphs=True, dtype=torch.float64, model=None, mount=None):
        self.N, self.dev = n_worlds, device
        self.dr = dr
        self.dtype = dtype
        self.time_epsilon = 3e-7 if dtype == torch.float32 else 1e-9
        float_options = dict(dtype=dtype, device=device)
        self.float_options = float_options
        self.model_path = Path(model or WARP_MODEL)
        mount = json.loads(Path(mount or MOUNT).read_text())
        self.mjm = mujoco.MjModel.from_xml_path(str(self.model_path))
        m = self.mjm
        # v4.2 holds each foot with an active full-pose weld (12 constraint rows); later models may disable it
        self.welded = bool(m.eq_active0[m.equality("left_strap").id])
        self.q0 = np.asarray(mount["qpos"], float)
        self.u0 = np.asarray(mount["ctrl"], float)
        d0 = mujoco.MjData(m)
        d0.qpos[:], d0.ctrl[:] = self.q0, self.u0
        mujoco.mj_forward(m, d0)
        self.d_mount = d0
        self.kin = Kin(m, device=device, dtype=dtype)
        self.ik = BatchIK(m, d0, device=device, dtype=dtype)
        # ids and constants (as v4_ref.Ref)
        side = ("left", "right")
        self.tip = [m.geom(f"{s}_tip").id for s in side]
        self.peg = [m.geom(f"{s}_peg").id for s in side]
        self.floor = m.geom("floor").id
        self.pole = [m.body(f"{s}_pole").id for s in side]
        self.rider = m.body("rider").id
        self.right_hand = m.body("right_hand").id
        self.right_palm = m.site("right_palm").id
        self.r = float(m.geom_size[self.tip[0], 0])
        self.tip_t = torch.as_tensor(self.tip, device=device)
        self.peg_t = torch.as_tensor(self.peg, device=device)
        self.weight = float(m.body_subtreemass[self.rider] * 9.81)
        joints = m.actuator_trnid[:, 0]
        self.qadr = torch.as_tensor(m.jnt_qposadr[joints], device=device)
        self.act_dof = torch.as_tensor(m.jnt_dofadr[joints], device=device)
        self.kp = torch.as_tensor(m.actuator_gainprm[:, 0], **float_options)
        self.bias2 = torch.as_tensor(m.actuator_biasprm[:, 2], **float_options)
        self.flim = torch.as_tensor(m.actuator_forcerange[:, 1], **float_options)
        self.lo, self.hi = (torch.as_tensor(x, **float_options) for x in m.actuator_ctrlrange.T)
        names = [m.actuator(i).name for i in range(m.nu)]
        self.arm_mask = torch.tensor([any(j in n for j in ("shoulder", "elbow", "wrist")) for n in names], device=device)
        self.right_arm = self.arm_mask & torch.tensor([n.startswith("right_") for n in names], device=device)
        self.ankles = torch.as_tensor([m.joint(f"{s}_ankle_pitch").qposadr[0] for s in side], device=device)
        self.hips = torch.as_tensor([m.joint(f"{s}_hip_pitch").qposadr[0] for s in side], device=device)
        self.q0_t = torch.as_tensor(self.q0, **float_options)
        self.u0_t = torch.as_tensor(self.u0, **float_options)
        self.tip0 = torch.as_tensor(d0.geom_xpos[self.tip], **float_options)                       # (2, 3)
        self.com0 = torch.as_tensor(d0.subtree_com[self.rider], **float_options)
        self.pole0 = torch.as_tensor(d0.xmat[self.pole].reshape(2, 3, 3), **float_options)
        self.mass0 = torch.as_tensor(m.body_mass, **float_options)
        # Warp model/data (batched fields only when randomizing)
        batch = {}
        if dr is not None:
            batch = {k: n_worlds for k in ("geom_friction", "pair_friction", "body_mass", "body_inertia",
                                            "body_subtreemass")}
        self.wm = mjw.put_model(m, batch_sizes=batch)
        self.wd = mjw.put_data(m, d0, nworld=n_worlds, nconmax=nconmax, njmax=njmax)
        try:      # the CPU reference also runs ls_iterations 4; do not print Warp's line-search overflow notes
            self.wm.opt.warn_overflow = 0
        except AttributeError:
            pass
        self.mul_res = wp.zeros((n_worlds, m.nv), dtype=float)
        self.mul_vec = wp.zeros((n_worlds, m.nv), dtype=float)
        T = lambda a: wp.to_torch(a)
        wd = self.wd
        self.t_qpos, self.t_qvel, self.t_ctrl = T(wd.qpos), T(wd.qvel), T(wd.ctrl)
        self.t_warm, self.t_time, self.t_act = T(wd.qacc_warmstart), T(wd.time), T(wd.act)
        self.t_xfrc = T(wd.xfrc_applied)
        self.t_geom_xpos, self.t_geom_xmat = T(wd.geom_xpos), T(wd.geom_xmat)
        self.t_cdof, self.t_subtree_com = T(wd.cdof), T(wd.subtree_com)
        self.t_bias, self.t_passive = T(wd.qfrc_bias), T(wd.qfrc_passive)
        self.t_efc_J, self.t_efc_force = T(wd.efc.J), T(wd.efc.force)
        self.t_efc_type, self.t_efc_id = T(wd.efc.type), T(wd.efc.id)
        self.t_con_geom, self.t_con_world = T(wd.contact.geom), T(wd.contact.worldid)
        self.t_con_adr, self.t_con_frame = T(wd.contact.efc_address), T(wd.contact.frame)
        self.t_nacon = T(wd.nacon)
        self.t_mul_res, self.t_mul_vec = T(self.mul_res), T(self.mul_vec)
        self.con_idx = torch.arange(self.t_con_geom.shape[0], device=device)
        self.use_graphs = use_graphs      # capture one whole tick (controller + IK + 6 physics steps) per batch
        self.pole1_anc = self.kin.anc[self.pole[1]].to(torch.float32)
        # constants (no host->device copies inside a captured tick)
        self.c_down32 = torch.tensor([0., 0., self.r], device=device)
        self.c_down = torch.tensor([0., 0., self.r], **float_options)
        self.c_end = torch.tensor([.012, .014], **float_options)
        self.c_reg = torch.diag(torch.tensor([1 / 190.] * 3 + [1 / 38.] * 3, **float_options).repeat(2))
        self.c_eye18 = torch.eye(18, **float_options)
        self.c_axes = torch.zeros(2, 12, 3, **float_options)
        for side in range(2):
            self.c_axes[side, 6 * side:6 * side + 3] = torch.eye(3, **float_options)

    # ---------------------------------------------------------------------------------- measurements
    def cap_loads(self):
        """|world z contact force| per cap on the floor (ReviewRig.loads tips), (N, 2)."""
        live = self.con_idx < self.t_nacon[0]
        g = self.t_con_geom.long()
        w = self.t_con_world.long().clamp_min(0)
        adr = self.t_con_adr[:, 0].long()
        ok = live & (adr >= 0)
        a = adr.clamp_min(0)
        f = self.t_efc_force
        force = torch.stack((f[w, a], f[w, (a + 1).clamp_max(f.shape[1] - 1)], f[w, (a + 2).clamp_max(f.shape[1] - 1)]), -1)
        fz = (self.t_con_frame[:, :, 2] * force).sum(-1).abs()           # frame rows are axes; world z of force
        out = torch.zeros(self.N, 2, dtype=torch.float32, device=self.dev)
        for side in range(2):
            pair = ((g[:, 0] == self.floor) & (g[:, 1] == self.tip[side])) | \
                   ((g[:, 1] == self.floor) & (g[:, 0] == self.tip[side]))
            sel = ok & pair
            out[:, side].index_add_(0, w, torch.where(sel, fz, 0.))
        return out.to(self.dtype)

    def strap_loads(self):
        """Weld force along each pad normal (step_event.strap_loads), (N, 2)."""
        f = self.t_efc_force
        n = self.t_geom_xmat[:, self.peg_t, :, 2]                            # (N, 2, 3) pad normals
        return torch.stack(((f[:, 0:3] * n[:, 0]).sum(-1), (f[:, 6:9] * n[:, 1]).sum(-1)), -1).to(self.dtype)

    def check_weld_rows(self):
        if not self.welded:
            return
        eq = int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
        ty, ids = self.t_efc_type[:, :12], self.t_efc_id[:, :12]
        want = torch.tensor([0] * 6 + [1] * 6, device=self.dev, dtype=ids.dtype)
        if not bool(((ty == eq) & (ids == want)).all()):
            raise RuntimeError("weld rows are not the first 12 constraint rows in every world")

    def right_cap_speed(self):
        """|xy velocity| of the right cap's lowest point, from Warp cdof (pre-integration pose, new qvel)."""
        cd = self.t_cdof                                                   # (N, nv, 6) [ang, lin]
        qv = self.t_qvel * self.pole1_anc
        ang = (cd[:, :, :3] * qv[..., None]).sum(1)
        lin = (cd[:, :, 3:] * qv[..., None]).sum(1)
        p = self.t_geom_xpos[:, self.tip[1]] - self.c_down32
        vel = lin + torch.cross(ang, p - self.t_subtree_com[:, self.rider], dim=-1)
        return vel[:, :2].norm(dim=-1).to(self.dtype)

    def mulM(self, vec):
        self.t_mul_vec.copy_(vec.float())
        with wp.ScopedStream(warp_stream(torch.cuda.current_stream()), sync_enter=False):   # torch (capture) stream
            mul_m(self.wm, self.wd, self.mul_res, self.mul_vec)
        return self.t_mul_res.to(self.dtype)

    def _sim_kin_core(self, q):
        st = self.kin.forward(q)
        if self.mass is not None:
            J = self.kin.jac_points_all(st, st["xipos"])[:, 1:]
            mass = self.mass[:, 1:]
            st["com"] = (mass[..., None] * st["xipos"][:, 1:]).sum(1) / mass.sum(1, keepdim=True)
            st["jac_com"] = (mass[..., None, None] * J).sum(1) / mass.sum(1)[:, None, None]
        else:
            st["jac_com"] = self.kin.jac_com(st)
        return st

    def sim_kin(self):
        q = self.t_qpos.to(self.dtype)
        return q, self._sim_kin_core(q)

    # ---------------------------------------------------------------------------------- reset
    def reset(self, params, seeds, dr_seed=0):
        N, m = self.N, self.mjm
        P = torch.as_tensor(np.asarray(params, float), **self.float_options)
        assert P.shape == (N, self.n_params)
        qs, vs = [], []
        for s in seeds:                       # identical noise to simulate(): rng(seed) normal dq then qvel
            rng = np.random.default_rng(int(s))
            q = self.q0.copy()
            mujoco.mj_integratePos(m, q, rng.normal(0., .0003, m.nv), 1.)
            qs.append(q)
            vs.append(rng.normal(0., .004, m.nv))
        self.t_qpos.copy_(torch.as_tensor(np.array(qs), dtype=torch.float32))
        self.t_qvel.copy_(torch.as_tensor(np.array(vs), dtype=torch.float32))
        self.t_ctrl.copy_(self.u0_t.float().expand(N, -1))
        self.t_warm.zero_(); self.t_time.zero_(); self.t_act.zero_(); self.t_xfrc.zero_()
        self.mass = None
        self.push_force = self.push_start = None
        if self.dr is not None:
            g = torch.Generator(device="cpu").manual_seed(int(dr_seed))
            u = lambda *shape: torch.rand(*shape, generator=g, dtype=torch.float64)
            fr = 1. + self.dr.friction * (2. * u(N) - 1.)
            ms = 1. + self.dr.mass * (2. * u(N, m.nbody) - 1.)
            ms[:, 0] = 1.
            T = wp.to_torch
            T(self.wm.geom_friction).copy_((torch.as_tensor(m.geom_friction)[None] * fr[:, None, None]).float())
            T(self.wm.pair_friction).copy_((torch.as_tensor(m.pair_friction)[None] * fr[:, None, None]).float())
            mass = torch.as_tensor(m.body_mass)[None] * ms
            T(self.wm.body_mass).copy_(mass.float())
            T(self.wm.body_inertia).copy_((torch.as_tensor(m.body_inertia)[None] * ms[..., None]).float())
            sub = mass.clone()
            for b in range(m.nbody - 1, 0, -1):
                sub[:, m.body_parentid[b]] += sub[:, b]
            T(self.wm.body_subtreemass).copy_(sub.float())
            self.mass = mass.to(self.dev, dtype=self.dtype)
            ang = 2 * np.pi * u(N)
            mag = self.dr.push_N * u(N)
            start = self.dr.push_window[0] + (self.dr.push_window[1] - self.dr.push_window[0]) * u(N)
            self.push_force = torch.stack((mag * torch.cos(ang), mag * torch.sin(ang)), -1).to(self.dev).float()
            self.push_start = start.to(self.dev, dtype=self.dtype)
            self.dr_draw = dict(friction=fr.numpy(), mass=ms.numpy(), push_N=mag.numpy(), push_start=start.numpy())
        mjw.forward(self.wm, self.wd)
        self.check_weld_rows()
        self._init_controller(P)

    def _init_controller(self, P):
        N, float_options = self.N, self.float_options
        z = lambda *s: torch.zeros(N, *s, **float_options)
        self.P = P
        (self.lean, self.split, self.step, self.height, self.plant, self.lift_share, self.arm, self.vmin,
         self.dmin, self.transfer_s) = P.unbind(1)
        self.q = self.q0_t.expand(N, -1).clone()                           # IK configuration
        self.cap_targets = self.tip0.expand(N, 2, 3).clone()
        self.right_goal = self.tip0[1].expand(N, 3).clone()
        self.right_goal[:, 0] += self.step
        self.acc = z(self.mjm.nv)
        self.previous_v = z(self.mjm.nv)
        self.have_prev_v = torch.zeros(N, dtype=torch.bool, device=self.dev)
        self.speed_smooth = z()
        self.last_measured = z()
        self.have_last = torch.zeros(N, dtype=torch.bool, device=self.dev)
        self.phase = torch.zeros(N, dtype=torch.long, device=self.dev)
        self.enter = z()
        B = lambda: torch.zeros(N, dtype=torch.bool, device=self.dev)
        self.has_swing, self.has_touch, self.clear, self.rear, self.has_lift = B(), B(), B(), B(), B()
        self.swing_t, self.swing_vx, self.leg_drive_s = z(), z(), z()
        self.touch_t, self.touch_vx, self.touch_x, self.touch_xy = z(), z(), z(), z(2)
        self.lift_time = z()
        self.load_ticks = torch.zeros(N, dtype=torch.long, device=self.dev)
        self.qp_failures = torch.zeros(N, dtype=torch.long, device=self.dev)
        self.plant_action_start = z(3)
        self.lean_fraction, self.lean_boost, self.load_share = z(), z(), z()
        self.catch_body_pitch, self.catch_pole = z(), z(2)
        self.com_at_contact = z(3)
        self.time = z()
        self.substep = torch.zeros((), dtype=torch.int32, device=self.dev)
        self.ik_active = z(int(self.ik.limit_d.numel()))
        self.ik_pass_sum = z()          # per-world sum of active-set passes (device, no sync)
        self.ik_pass_max = torch.zeros(N, dtype=torch.int32, device=self.dev)
        self.ik_calls = torch.zeros(N, dtype=torch.long, device=self.dev)

    # ---------------------------------------------------------------------------------- controller
    def lean_progress(self, t):
        return c2c(t / .54) + self.lean_boost

    def targets(self, t, com, v, phase):
        """StrappedController.targets (repaired) for every world; returns share, body_pitch, pole_angles (N,2),
        com_target and updates self.cap_targets."""
        angle = torch.deg2rad(self.lean)
        fraction = torch.where(phase == LEAN, self.lean_progress(t), self.lean_fraction)
        cap = self.tip0.expand(self.N, 2, 3).clone()
        body_pitch = angle * (1. - .48 * self.split) * fraction
        com_t = self.com0.expand(self.N, 3).clone()
        com_t[:, 2] -= .025 * fraction.clamp(max=1.)
        pole = torch.stack((angle * fraction, angle * fraction), 1)
        com_t[:, 0] += torch.sin(angle) * fraction
        lean_time = torch.where(self.has_swing, self.swing_t, t)
        lateral_progress = c2c((lean_time - .30) / .60)
        com_t[:, 1] += .44 * (self.tip0[0, 1] - self.com0[1]) * lateral_progress
        share = (.5 - .24 * lateral_progress).clamp_min(0.)
        # swing / plant
        sw, pl = phase == SWING, phase == PLANT
        progress = c2c((t - self.enter) / .30)
        swing_cap = self.tip0[1] + torch.stack((self.step * progress, torch.zeros_like(progress),
                                                self.height * torch.sin(.68 * np.pi * progress)), -1)
        landing = torch.where(pl, c2c((t - self.enter) / .14), torch.zeros_like(t))
        plant_cap = (1. - landing)[:, None] * self.plant_action_start + landing[:, None] * self.right_goal
        cap[:, 1] = torch.where(sw[:, None], swing_cap, torch.where(pl[:, None], plant_cap, cap[:, 1]))
        pole1 = torch.where(sw, pole[:, 1] * (1. - progress), torch.where(pl, torch.zeros_like(t), pole[:, 1]))
        blend = c2c((t - self.leg_drive_s) / .17)
        lateral = self.tip0[0, 1] - .012 - .15 * landing * (self.tip0[0, 1] - self.right_goal[:, 1])
        sp = sw | pl
        com_t[:, 1] = torch.where(sp, (1. - blend) * com_t[:, 1] + blend * lateral, com_t[:, 1])
        com_t[:, 0] = torch.where(sp, torch.maximum(com_t[:, 0], com[:, 0] + .012 * blend), com_t[:, 0])
        share = torch.where(sp, torch.zeros_like(share), share)
        pole = torch.stack((pole[:, 0], pole1), 1)
        # transfer / roll
        tr = (phase == TRANSFER) | (phase == ROLL)
        tb = c2c((t - self.touch_t) / self.transfer_s)
        end = self.right_goal[:, :2] + self.c_end
        capture_error = self.right_goal[:, :2] - (com[:, :2] + v[:, :2] / OMEGA)
        lead = capture_error.clamp(-.065, .065)
        coasting = self.com_at_contact[:, :2] + v[:, :2].clamp(-.25, .45) * .085
        tcom = (1. - tb)[:, None] * coasting + tb[:, None] * end + (tb * (1. - .5 * tb))[:, None] * lead
        com_t[:, :2] = torch.where(tr[:, None], tcom, com_t[:, :2])
        body_pitch = torch.where(tr, self.catch_body_pitch * (1. - .55 * tb), body_pitch)
        tpole = (1. - tb)[:, None] * self.catch_pole + tb[:, None] * torch.stack((angle + .04, angle * .45), 1)
        pole = torch.where(tr[:, None], tpole, pole)
        cap[:, 1] = torch.where(tr[:, None], self.right_goal, cap[:, 1])
        share = torch.where(tr, .9 * tb, share)
        ro = phase == ROLL
        rp = c2c((t - self.enter) / .25)
        cap[:, 0, 2] = torch.where(ro, cap[:, 0, 2] + .012 * rp, cap[:, 0, 2])
        share = torch.where(ro, share + (1. - share) * rp, share)
        return share, body_pitch, pole, com_t, cap

    def advance(self, t, com, v, tips, caps, active):
        """StrappedController.advance (repaired); only active worlds change state."""
        upd = lambda old, new, mask: torch.where(mask & active if new.dim() == 1 else (mask & active)[:, None],
                                                 new, old)
        last, have_last = self.speed_smooth.clone(), self.have_last.clone()
        last_measured = self.last_measured.clone()
        vx = v[:, 0]
        self.last_measured = upd(self.last_measured, vx, torch.ones_like(active))
        self.speed_smooth = upd(self.speed_smooth, torch.where(have_last, .65 * last + .35 * vx, vx),
                                torch.ones_like(active))
        self.have_last = self.have_last | active
        ahead = com[:, 0] - tips[:, 0, 0]
        capture = com[:, :2] + v[:, :2] / OMEGA
        in_lean = (self.phase == LEAN) & (t < LEAN_TIMEOUT)
        boost = torch.minimum(torch.full_like(t, .45),
                              self.lean_boost + TICK * 2.8 * (self.vmin - self.speed_smooth).clamp_min(0.))
        self.lean_boost = upd(self.lean_boost, boost, in_lean)
        trig = in_lean & (vx >= self.vmin) & have_last & (self.speed_smooth > last + .00015) & \
            (vx > last_measured) & (ahead >= self.dmin)
        self.lean_fraction = upd(self.lean_fraction, self.lean_progress(t), trig)
        self.swing_t = upd(self.swing_t, t, trig)
        self.swing_vx = upd(self.swing_vx, vx, trig)
        self.has_swing = self.has_swing | (trig & active)
        self.enter = upd(self.enter, t, trig)
        self.phase = upd(self.phase, torch.full_like(self.phase, PULL), trig)
        to_swing = ~in_lean & (self.phase == PULL) & (t - self.enter >= ARM_LEAD - self.time_epsilon) & ~trig
        self.phase = upd(self.phase, torch.full_like(self.phase, SWING), to_swing)
        self.enter = upd(self.enter, t, to_swing)
        self.leg_drive_s = upd(self.leg_drive_s, t, to_swing)
        moving = (self.phase == PULL) | (self.phase == SWING) | (self.phase == PLANT)
        self.clear = self.clear | (active & moving & (tips[:, 1, 2] - self.r > .002) & (caps[:, 1] < 5.))
        touch = moving & self.clear & (caps[:, 1] >= 20.)
        _, bp, pole, _, _ = self.targets(t, com, v, self.phase)              # catch pitch, pre-transfer phase
        self.catch_body_pitch = upd(self.catch_body_pitch, bp, touch)
        self.catch_pole = upd(self.catch_pole, pole, touch)
        self.touch_t = upd(self.touch_t, t, touch)
        self.touch_vx = upd(self.touch_vx, vx, touch)
        self.touch_x = upd(self.touch_x, tips[:, 1, 0] - self.tip0[1, 0], touch)
        self.touch_xy = upd(self.touch_xy, tips[:, 1, :2], touch)
        goal = self.right_goal.clone()
        goal[:, :2] = tips[:, 1, :2]
        self.right_goal = upd(self.right_goal, goal, touch)
        self.com_at_contact = upd(self.com_at_contact, com, touch)
        self.has_touch = self.has_touch | (touch & active)
        self.phase = upd(self.phase, torch.full_like(self.phase, TRANSFER), touch)
        self.enter = upd(self.enter, t, touch)
        progress = (tips[:, 1, 0] - self.tip0[1, 0]) / self.step
        to_plant = moving & ~touch & (self.phase == SWING) & self.start_descent(t, progress, capture[:, 0])
        self.plant_action_start = upd(self.plant_action_start, self.cap_targets[:, 1], to_plant)
        self.phase = upd(self.phase, torch.full_like(self.phase, PLANT), to_plant)
        self.enter = upd(self.enter, t, to_plant)
        in_tr = self.phase == TRANSFER
        ready = self.rear_ready(capture, tips, caps, com, v)
        self.load_ticks = torch.where(in_tr & active, torch.where(ready, self.load_ticks + 1, 0), self.load_ticks)
        to_roll = in_tr & (self.load_ticks >= 5) & self.allow_rear_lift()
        self.phase = upd(self.phase, torch.full_like(self.phase, ROLL), to_roll)
        self.enter = upd(self.enter, t, to_roll)
        self.lift_time = upd(self.lift_time, t, to_roll)
        self.has_lift = self.has_lift | (to_roll & active)
        self.rear = self.rear | (active & (self.phase == ROLL) & (tips[:, 0, 2] - self.r > .002) & (caps[:, 0] < 5.))

    # controller hooks (defaults: spec StrappedController)
    def start_descent(self, t, progress, capture_x):
        return (progress >= self.plant) | ((progress >= .25) & (capture_x >= self.right_goal[:, 0] - .035))

    def rear_ready(self, capture, tips, caps, com, v):
        return (caps[:, 1] >= self.lift_share * self.weight) & ((capture - tips[:, 1, :2]).norm(dim=-1) <= .105)

    def allow_rear_lift(self):
        return True

    def posture_bias(self, bias, t):
        return bias

    def command(self, t, q_sim, st, com, v, active):
        N, kin = self.N, self.kin
        share, body_pitch, pole_angles, com_t, cap = self.targets(t, com, v, self.phase)
        self.cap_targets = torch.where(active[:, None, None], cap, self.cap_targets)
        self.load_share = share
        bias = self.q0_t.expand(N, -1).clone()
        bias[:, self.ankles] -= (.5 * body_pitch * self.split)[:, None]
        bias[:, self.hips] += (.45 * body_pitch * (1. - self.split))[:, None]
        bias = self.posture_bias(bias, t)
        poles = roty(pole_angles.reshape(-1)).reshape(N, 2, 3, 3) @ self.pole0[None]
        targets = IKTargets(com_t.contiguous(), roty(body_pitch).contiguous(), bias, poles.contiguous(),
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
        down = self.c_down
        cap_jacs = []
        for side, portion in enumerate((1. - share, share)):
            J = kin.jac_point(st, self.pole[side], geom_xpos[:, self.tip[side]] - down)
            cap_jacs.append(J)
            need = need - (J.transpose(1, 2) @ (portion[:, None] * total)[..., None])[..., 0]
        qerr = kin.difference(q_sim, self.q)[:, self.act_dof]
        qvel = self.t_qvel.to(self.dtype)
        kp = torch.where(self.arm_mask, self.arm[:, None], .77) * self.kp
        kv = torch.where(self.arm_mask, self.arm.clamp_min(.28)[:, None], .8) * (-self.bias2)
        requested = need[:, self.act_dof] + kp * qerr + kv * (v_ref[:, self.act_dof] - qvel[:, self.act_dof])
        weld = self.t_efc_J[:, :12].to(self.dtype)                               # (N, 12, nv)
        # drive_lean (lean phase only)
        lean = self.phase == LEAN
        fixed = torch.cat((weld, *cap_jacs), 1)                            # (N, 18, nv)
        jx = st["jac_com"][:, 0]                                           # (N, nv)
        A = fixed @ fixed.transpose(1, 2) + 1e-5 * self.c_eye18
        forward = jx - (fixed.transpose(1, 2) @ spd_solve(A, fixed @ jx[..., None]))[..., 0]
        speed_gap = self.vmin - v[:, 0]
        ahead_gap = self.dmin + .015 - (com[:, 0] - geom_xpos[:, self.tip[0], 0])
        ramp = c2c(t / .35)
        drive = (ramp * (9000. * ahead_gap + 1800. * speed_gap).clamp(-140., 900.))[:, None] * forward[:, self.act_dof]
        requested = requested + torch.where(lean[:, None], drive, torch.zeros_like(drive))
        # allocate
        mapping = weld[:, :, self.act_dof].transpose(1, 2) / self.flim[None, :, None]   # (N, 22, 12)
        reg = self.c_reg
        desired = requested / self.flim
        matrix = mapping.transpose(1, 2) @ mapping + reg.T @ reg
        rhs = (mapping.transpose(1, 2) @ desired[..., None])[..., 0]
        reaction = spd_solve(matrix, rhs[..., None])[..., 0]
        for side in range(2):
            s0 = 6 * side
            normal = st["geom_xmat"][:, self.peg[side], :, 2]
            hit = (reaction[:, s0:s0 + 3] * normal).sum(-1) > 50.
            axis = (self.c_axes[side][None] @ normal[..., None])[..., 0]            # (N, 12), normal in slots s0..s0+2
            matrix = matrix + torch.where(hit[:, None, None], .002 * axis[:, :, None] * axis[:, None, :], 0.)
            rhs = rhs + torch.where(hit[:, None], .1 * axis, 0.)
        reaction = spd_solve(matrix, rhs[..., None])[..., 0]
        requested = requested - (weld[:, :, self.act_dof].transpose(1, 2) @ reaction[..., None])[..., 0]
        # hand pull
        pulling = (self.phase == PULL) | (self.phase == SWING)
        elapsed = t - self.swing_t
        rise = ((elapsed + TICK) / .036).clamp(0., 1.)
        fade = 1. - c2c((elapsed - .10) / .16)
        pull = torch.where(pulling, 38. * rise * fade, torch.zeros_like(t))
        palm = st["site_xpos"][:, self.right_palm]
        Jp = kin.jac_point(st, self.right_hand, palm)[:, 2, self.act_dof]
        requested = requested + self.right_arm * Jp * pull[:, None]
        ratio = (requested.abs() / self.flim).amax(1)
        tau = torch.maximum(torch.minimum(requested, self.flim), -self.flim)
        damp = self.bias2 * qvel[:, self.act_dof]
        cmd = torch.maximum(torch.minimum(q_sim[:, self.qadr] + (tau - damp) / self.kp, self.hi), self.lo)
        initial = c2c(t / .14)[:, None]
        return (1. - initial) * self.u0_t + initial * cmd, ratio

    # ---------------------------------------------------------------------------------- rollout
    def _init_metrics(self, record_q):
        N, float_options, dev = self.N, self.float_options, self.dev
        z = lambda: torch.zeros(N, **float_options)
        B = lambda: torch.zeros(N, dtype=torch.bool, device=dev)
        self.active = torch.ones(N, dtype=torch.bool, device=dev)
        self.premature, self.fell = B(), B()
        self.slip, self.margin, self.tension_pen = z(), z(), z()
        self.samples = torch.zeros(N, dtype=torch.long, device=dev)
        self.peak_speed, self.peak_ahead, self.peak_cap, self.peak_share = z(), z(), z(), z()
        self.peak_pitch = torch.full((N,), -90., **float_options)
        self.peak_tension = torch.zeros(N, 2, **float_options)
        self.tail = torch.full((N, 25), float("inf"), **float_options)
        self.end_s, self.end_right = z(), z()
        self.tick = torch.zeros(1, dtype=torch.long, device=dev)
        self.phase_rec = torch.full((N, MAX_TICKS), -1, dtype=torch.int8, device=dev)
        self.q_idx = torch.as_tensor(list(record_q), dtype=torch.long, device=dev)
        self.q_rec = torch.zeros(len(record_q), MAX_TICKS + 1, self.mjm.nq, **float_options)
        self.q_rec[:, 0] = self.t_qpos[self.q_idx].to(self.dtype)
        self.caps_rec = torch.zeros(len(record_q), MAX_TICKS + 1, 2, **float_options)
        if self.q_idx.numel():
            self.caps_rec[:, 0] = self.cap_loads()[self.q_idx]
        self.q_live = torch.zeros(len(record_q), MAX_TICKS + 1, dtype=torch.bool, device=dev)
        self.q_live[:, 0] = True

    def _pre(self):
        """Controller half of a tick: measurements, phase logic, IK, torque allocation, ctrl; first push."""
        active = self.active
        t = self.time
        caps = self.cap_loads()
        q_sim, st = self.sim_kin()
        com = st["com"]
        v = (st["jac_com"] @ self.t_qvel.to(self.dtype)[..., None])[..., 0]
        tips = st["geom_xpos"][:, self.tip_t]
        self.ctx = dict(q=q_sim, st=st)            # non-tensor holder: per-tick values for controller variants
        self.advance(t, com, v, tips, caps, active)
        # loop-top breaks
        pre = active & ~self.has_swing & (caps[:, 1] < 5.) & (tips[:, 1, 2] - self.r > .002)
        self.premature = self.premature | pre
        stop = pre | (~self.has_swing & (t >= LEAN_TIMEOUT))
        stop = stop | (self.has_lift & (t - self.lift_time >= 1.02))
        stop = stop | (self.has_touch & ~self.has_lift & (t - self.touch_t > self.transfer_timeout()))
        stop = stop | (self.has_swing & ~self.has_touch & (t - self.swing_t > 1.))
        stop = stop & active
        self.end_s = torch.where(stop, t, self.end_s)
        self.end_right = torch.where(stop, caps[:, 1], self.end_right)
        active = active & ~stop
        self.peak_speed = torch.where(active, torch.maximum(self.peak_speed, v[:, 0]), self.peak_speed)
        self.peak_ahead = torch.where(active, torch.maximum(self.peak_ahead, com[:, 0] - tips[:, 0, 0]), self.peak_ahead)
        R = st["xmat"][:, self.rider]
        pitch = torch.rad2deg(torch.atan2(R[:, 0, 2], R[:, 2, 2]))
        self.peak_pitch = torch.where(active, torch.maximum(self.peak_pitch, pitch), self.peak_pitch)
        self.peak_cap = torch.where(active, torch.maximum(self.peak_cap, tips[:, 1, 2] - self.r), self.peak_cap)
        sh = torch.where(self.has_touch, caps[:, 1] / self.weight, torch.zeros_like(t))
        self.peak_share = torch.where(active, torch.maximum(self.peak_share, sh), self.peak_share)
        self.observe(t, com, v, tips, caps, st, active)
        u, ratio = self.command(t, q_sim, st, com, v, active)
        self.t_ctrl.copy_(torch.where(active[:, None], u, self.t_ctrl.to(self.dtype)).float())
        self.margin = self.margin + torch.where(active, (ratio - .85).clamp_min(0.), 0.)
        self.samples = self.samples + active.long()
        self.active_now = active
        self._push()

    def _push(self):
        if self.push_force is not None:
            on = (self.time >= self.push_start) & (self.time < self.push_start + self.dr.push_s)
            self.t_xfrc[:, self.rider, :2] = torch.where(on[:, None], self.push_force, 0.)

    def _mid(self):
        """Accounting after each 2 ms physics step, then the push for the next step."""
        active = self.active_now
        if self.dtype == torch.float32:
            # Derive time from an exact substep counter to avoid FP32 accumulation drift.
            self.substep.add_(1)
            self.time = (self.substep * DT).expand_as(self.time).clone()
        else:
            self.time = self.time + DT
        tension = self.strap_loads()
        self.peak_tension = torch.where(active[:, None], torch.maximum(self.peak_tension, tension), self.peak_tension)
        self.tension_pen = self.tension_pen + torch.where(active, DT * ((tension - 50.).clamp_min(0.) / 50.).sum(1), 0.)
        sub_caps = self.cap_loads()
        lifted = ~self.has_swing & (self.t_geom_xpos[:, self.tip[1], 2].to(self.dtype) - self.r > .002)
        self.premature = self.premature | (active & lifted & (sub_caps[:, 1] < 5.))
        on = active & self.has_touch & (sub_caps[:, 1] >= 20.)
        self.slip = self.slip + torch.where(on, DT * self.right_cap_speed(), 0.)
        self.observe_substep(tension, sub_caps, active)
        self._push()

    def _post(self):
        """After mjw.forward: fall test, end bookkeeping, recordings."""
        active = self.active_now
        caps = self.cap_loads()
        self.tail = torch.where(active[:, None], torch.cat((self.tail[:, 1:], caps[:, 1:2]), 1), self.tail)
        Rm = quat_to_mat(self.t_qpos.to(self.dtype)[:, 3:7])          # rider orientation from the free joint quaternion
        com_z = self.sim_com_z()
        fall = active & ((Rm[:, 2, 2] < np.cos(np.pi / 6)) | (com_z < 1.))
        self.fell = self.fell | fall
        self.post_tick(caps, active)
        stop = active & (fall | self.premature)
        last = active & (self.tick == MAX_TICKS - 1)
        self.end_s = torch.where(stop | last, self.time, self.end_s)
        self.end_right = torch.where(stop | last, caps[:, 1], self.end_right)
        self.phase_rec.index_copy_(1, self.tick, torch.where(active, self.phase, -1).to(torch.int8)[:, None])
        if self.q_idx.numel():
            self.q_rec.index_copy_(1, self.tick + 1, self.t_qpos[self.q_idx].to(self.dtype)[:, None])
            self.caps_rec.index_copy_(1, self.tick + 1, caps[self.q_idx][:, None])
            self.q_live.index_copy_(1, self.tick + 1, active[self.q_idx][:, None])
        self.active = active & ~stop
        self.tick.add_(1)

    def _tick(self):
        """One 12 ms controller tick for every world, eager (fixed shapes, masks only, no host syncs)."""
        self._pre()
        for _ in range(SUBSTEPS):
            mjw.step(self.wm, self.wd)
            self._mid()
        mjw.forward(self.wm, self.wd)
        self._post()

    def observe_substep(self, tension, caps, active):
        pass

    # hooks for controller variants (defaults: the spec StrappedController)
    def transfer_timeout(self):
        return TRANSFER_TIMEOUT

    def observe(self, t, com, v, tips, caps, st, active):
        pass

    def post_tick(self, caps, active):
        pass

    def _capture_torch(self, fn, pool):
        """Capture a pure-torch stage into a CUDA graph; state attributes are copied back into their buffers."""
        names = [k for k, v in vars(self).items() if torch.is_tensor(v)]
        buf = {k: getattr(self, k) for k in names}
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool):
            fn()
            for k in names:
                val = getattr(self, k)
                if val is not buf[k]:
                    buf[k].copy_(val)
        for k in names:
            setattr(self, k, buf[k])
        return graph

    def _capture(self):
        """Graphs for one tick: torch (pre), [Warp step, torch (mid)] x 6, Warp forward, torch (post)."""
        torch.cuda.synchronize()
        pool = torch.cuda.graph_pool_handle()
        g_pre = self._capture_torch(self._pre, pool)
        g_mid = self._capture_torch(self._mid, pool)
        g_post = self._capture_torch(self._post, pool)
        stream = wp.get_device(self.dev).stream
        with wp.ScopedCapture(device=self.dev) as cap:
            mjw.step(self.wm, self.wd)
        w_step = cap.graph
        with wp.ScopedCapture(device=self.dev) as cap:
            mjw.forward(self.wm, self.wd)
        w_fwd = cap.graph

        def replay():
            g_pre.replay()
            for _ in range(SUBSTEPS):
                wp.capture_launch(w_step, stream=stream)
                g_mid.replay()
            wp.capture_launch(w_fwd, stream=stream)
            g_post.replay()

        def timed():          # stage times in ms (CUDA events; for profiling only)
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
            ev[0].record(); g_pre.replay(); ev[1].record()
            for _ in range(SUBSTEPS):
                wp.capture_launch(w_step, stream=stream)
            ev[2].record()
            for _ in range(SUBSTEPS):
                g_mid.replay()
            wp.capture_launch(w_fwd, stream=stream)
            ev[3].record(); g_post.replay(); ev[4].record()
            ev[4].synchronize()
            return dict(pre=ev[0].elapsed_time(ev[1]), physics6=ev[1].elapsed_time(ev[2]),
                        mid6_fwd=ev[2].elapsed_time(ev[3]), post=ev[3].elapsed_time(ev[4]))
        replay.timed = timed
        self._graph = replay
        return replay

    @torch.no_grad()
    def run(self, params, seeds, dr_seed=0, record_phase=True, record_q=()):
        """Return per-world metrics (CPU simulate() semantics). record_q: world indices whose qpos and cap loads are kept per tick."""
        if not hasattr(self, "stream"):
            # Warp's own device stream, shared with torch (the legacy default stream cannot be captured)
            self.stream = wp.stream_to_torch(wp.get_device(self.dev).stream)
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            out = self._run(params, seeds, dr_seed, record_phase, record_q)
        torch.cuda.current_stream().wait_stream(self.stream)
        return out

    def _run(self, params, seeds, dr_seed, record_phase, record_q):
        with wp.ScopedStream(wp.get_device(self.dev).stream):
            self.reset(params, seeds, dr_seed)
            self._init_metrics(record_q)
            self._tick()                              # tick 0 eagerly (also warms up the libraries)
            graph = self._capture() if self.use_graphs else None
            executed = 1
            while executed < MAX_TICKS:
                if graph is not None:
                    graph()
                else:
                    self._tick()
                executed += 1
                if executed % 8 == 0 and not bool(self.active.any()):
                    break
        self.executed_ticks = executed
        return self._result(record_phase)

    def sim_com_z(self):
        sub = self.t_subtree_com[:, self.rider, 2]    # after mjw.forward this is the current CoM height
        return sub.to(self.dtype)

    def _result(self, record_phase=True):
        premature, fell, slip, margin, samples = self.premature, self.fell, self.slip, self.margin, self.samples
        peak_speed, peak_ahead, peak_pitch, peak_cap = self.peak_speed, self.peak_ahead, self.peak_pitch, self.peak_cap
        peak_share, peak_tension, tension_pen, tail = self.peak_share, self.peak_tension, self.tension_pen, self.tail
        end_s, end_right = self.end_s, self.end_right
        goal = self.tip0[1, :2] + torch.stack((self.step, torch.zeros_like(self.step)), 1)
        error = (self.touch_xy - goal).norm(dim=-1)
        planted = self.has_lift & (end_s - self.lift_time >= 1. - 1e-8) & ~fell
        finite_tail = torch.where(torch.isinf(tail), torch.full_like(tail, float("inf")), tail)
        min_load = torch.where(planted, finite_tail.amin(1), torch.zeros_like(end_s))
        full = planted & self.rear & self.has_touch & (error <= .030) & (min_load >= 150.) & (slip <= .020)
        out = dict(full=full, fell=fell, no_lean=~self.has_swing, premature_liftoff=premature,
                   swing_t=torch.where(self.has_swing, self.swing_t, torch.nan),
                   leg_drive_s=torch.where(self.has_swing, self.leg_drive_s, torch.nan),
                   touchdown_s=torch.where(self.has_touch, self.touch_t, torch.nan),
                   touchdown_vx=torch.where(self.has_touch, self.touch_vx, torch.nan),
                   touchdown_x_error_mm=torch.where(self.has_touch, 1000 * (self.touch_x - self.step), torch.nan),
                   touchdown_error_mm=torch.where(self.has_touch, 1000 * error, torch.nan),
                   lift_s=torch.where(self.has_lift, self.lift_time, torch.nan),
                   rear_lift=self.rear, settled=planted, end_s=end_s, end_right_N=end_right,
                   min_tail_right_N=min_load, slip_mm=1000 * slip, peak_vx=peak_speed, peak_ahead_m=peak_ahead,
                   peak_pitch_deg=peak_pitch, peak_right_clearance_mm=1000 * peak_cap, peak_right_share=peak_share,
                   ik_failures=self.qp_failures, torque_excess=margin / samples.clamp_min(1),
                   peak_strap_tension_N=peak_tension, strap_excess_integral=tension_pen)
        out["ik_passes_mean"] = self.ik_pass_sum / self.ik_calls.clamp_min(1)
        out["ik_passes_max"] = self.ik_pass_max
        out = {k: v.cpu().numpy() for k, v in out.items()}
        out.update(self.extra_result())
        ph = self.phase_rec.cpu().numpy()
        used = int(np.max(np.nonzero((ph >= 0).any(0))[0], initial=-1)) + 1
        if record_phase:
            out["phase"] = ph[:, :used]                                # (N, ticks), -1 once ended
        out["active_ticks"] = used
        live, qs = self.q_live.cpu().numpy(), self.q_rec.cpu().numpy()
        indices = self.q_idx.tolist()
        caps = self.caps_rec.cpu().numpy()
        out["q"] = {i: qs[k][live[k]] for k, i in enumerate(indices)}
        out["caps_N"] = {i: caps[k][live[k]] for k, i in enumerate(indices)}
        return out

    def extra_result(self):
        return {}


def objective(r, i):
    """step_event.objective for world i of a batched result."""
    strap = 6. * float(r["strap_excess_integral"][i])
    if r["no_lean"][i]:
        return (350. + 180. * r["premature_liftoff"][i] + 100. * r["fell"][i]
                - 200. * min(.25, r["peak_vx"][i]) - 160. * min(.12, r["peak_ahead_m"][i]) + strap)
    if np.isnan(r["touchdown_s"][i]):
        return 240. + 45. * r["fell"][i] - 20. * min(1., r["end_s"][i]) + strap
    return (18. * r["fell"][i] + 30. * (not r["settled"][i]) + 18. * (not r["rear_lift"][i])
            + .08 * max(0., abs(r["touchdown_x_error_mm"][i]) - 20.) + .05 * r["touchdown_error_mm"][i]
            + 45. * abs(r["touchdown_vx"][i] - .35) + .10 * max(0., 150. - r["end_right_N"][i])
            + .2 * max(0., r["slip_mm"][i] - 20.) + 7. * r["torque_excess"][i] - 12. * r["full"][i] + strap)
