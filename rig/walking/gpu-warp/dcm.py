"""Capture-point placement + DCM-feedback weight transfer for the v4.2 strapped step, on GPU and CPU.

My fix list: every planted run toppled forward because the new tip
landed ~100 mm behind the capture point xi = x_com + vx/omega. This controller

  placement   re-aims the right tip during the hand pull and the swing at the capture point predicted for touchdown
              (linear inverted pendulum about the left cap) plus a margin m, then freezes it and descends vertically
              (Part 7c style: swing 0.30 s, then a straight-down descent of descent_s);
  transfer    runs on the DCM error e = xi - x_tip: stance-pole pitch target clip(-k_theta e + trim, -15, +3 deg)
              (absolute pitch, + = top forward), torso pitch back by 0.5 k_theta e, stance knee flexed by
              knee_flex over knee_s plus 1.5 rad/m of positive error (<= 40 deg), CoM lowered with it, and the
              trailing pole kept as a brace: right load share = ramp * (1 - brace * clip((x_tip - x_com)/decay, 0, 1));
  rear lift   only when the right cap carries lift_share of the weight, |xi - tip| <= 60 mm and |vx| <= 0.10 m/s.

Hard gates (lexicographic: score = 100 x number failed + shaping): strap tension peak < 50 N; touchdown x_tip >=
xi_td - 20 mm; after touchdown x_com - x_tip < 0.10 m; vx < 0.30 m/s after the transfer window; settle 0.5 s at the end
(|vx| < 0.08, |x_com - x_tip| < 0.05, stance pole pitch 0..+8 deg, stance knee flexed 20..40 deg); and the old full
gate (stands 1 s after the rear lift, touchdown <= 30 mm from the final target, right cap >= 150 N, slip <= 20 mm).

GPU: DCMRollout (subclass of gpu_step.Rollout). CPU twin: DCMController (subclass of the hooks snapshot of
rig/walking/v4/step_event.py in spec/step_event_hooks.py), used for GIF replays and cross-checks.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

import gpu_step as G
from gpu_step import ARM_LEAD, OMEGA, PLANT, PULL, ROLL, SWING, TRANSFER, c2c

HERE = Path(__file__).resolve().parent
RIG = HERE.parents[1]
SWING_S = .30
SETTLE_TICKS = 42                       # 0.5 s of 12 ms ticks
DCM_NAMES = ("margin_m", "k_theta_rad_per_m", "trim_deg", "knee_flex_deg", "knee_s", "brace_share", "brace_decay_m",
             "descent_s")
DCM_BOUNDS = np.array([[0., .06], [.5, 4.], [-10., 3.], [10., 35.], [.12, .30], [0., .25], [.04, .15], [.04, .12]])
DCM_INITIAL = np.array([.03, 2., -4., 22., .20, .15, .10, .08])
GATES = ("strap", "touchdown", "place", "ahead", "vx", "settle", "full", "upright")


# ------------------------------------------------------------------------------------------------ CPU twin
_HOOKS = None


def open_hooks():
    """Import spec/step_event_hooks.py (the live v4 step_event with its hook methods), returns (module, ref)."""
    global _HOOKS
    if _HOOKS is None:
        from validate_step import open_spec
        open_spec()                                   # puts v4 + rig on sys.path and registers spec/step_ref
        spec = importlib.util.spec_from_file_location("takeuma_step_event_hooks", HERE / "spec" / "step_event_hooks.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["takeuma_step_event_hooks"] = module
        spec.loader.exec_module(module)
        module.HERE = HERE / "spec"
        module.STRAPPED_MODEL = RIG / "takeuma_v4.2.xml"
        _HOOKS = (module, module.open_strapped())
    return _HOOKS


def names_bounds_initial():
    H, _ = open_hooks()
    names = (*H.STRAPPED_NAMES, *DCM_NAMES)
    bounds = np.vstack((H.STRAPPED_BOUNDS, DCM_BOUNDS))
    p7 = RIG / "walking" / "v4" / "step-part7" / "validation.json"
    base = H.STRAPPED_INITIAL
    if p7.exists():
        p = json.loads(p7.read_text())["params"]
        base = np.array([p[n] for n in H.STRAPPED_NAMES])
    return names, bounds, np.r_[base, DCM_INITIAL]


def make_cpu_controller_class():
    H, _ = open_hooks()
    import mink

    class DCMController(H.StrappedController):
        def __init__(self, ref, params, repaired=True):
            params = np.asarray(params, float)
            super().__init__(ref, params[:len(H.STRAPPED_NAMES)], repaired)
            (self.margin, self.k_theta, trim_deg, knee_deg, self.knee_s, self.brace, self.decay,
             self.descent_s) = params[len(H.STRAPPED_NAMES):]
            self.trim, self.knee_flex = np.deg2rad(trim_deg), np.deg2rad(knee_deg)
            self.transfer_timeout = self.transfer_s + 1.
            self.fixed_step, self.fixed_height = float(self.step), float(self.height)
            R = self.pole0[1].as_matrix()
            self.theta_mount = float(np.arctan2(R[0, 2], R[2, 2]))
            self.ground = float(ref.m.geom_pos[ref.rig.floor, 2]) + ref.r - .004
            self.knee_adr = ref.m.joint("right_knee").qposadr[0]
            self.knee_flex_now = 0.
            self.descent_xyz = None
            self.g = dict(xi_td=np.nan, tip_td=np.nan, max_ahead=-1., vx_after=-1., settle=0,
                          end_pitch_deg=np.nan, end_knee_deg=np.nan, end_ahead_m=np.nan, end_vx=np.nan)
            posture = self.posture

            def set_target(target, _orig=mink.PostureTask.set_target):
                target = np.array(target, float)
                target[self.knee_adr] -= self.knee_flex_now
                _orig(posture, target)
            posture.set_target = set_target

        def retarget(self, t, com, v, tips):
            if self.phase == "pull":
                remaining = self.enter + self.arm_lead + SWING_S + self.descent_s - t
            else:
                remaining = self.enter + SWING_S + self.descent_s - t
            origin = self.cap0[1, 0]
            p = tips[0, 0]
            pred = p + np.exp(OMEGA * max(0., remaining)) * (com[0] + v[0] / OMEGA - p)
            goal = float(np.clip(pred + self.margin, origin + .20, origin + .40))
            self.right_goal[0] = goal
            self.step = goal - origin
            ceiling = np.interp(self.step, [.20, .40], [.028, .050])
            self.height = min(self.fixed_height * self.step / self.fixed_step, ceiling)

        def advance(self, d, com, v, tips, shoes, caps):
            t = float(d.time)
            impact = self.phase in ("pull", "swing", "plant") and self.clear and caps[1] >= 20.
            if self.phase in ("pull", "swing") and not impact:
                self.retarget(t, com, v, tips)
            prev = self.phase
            self._vx = float(v[0])
            super().advance(d, com, v, tips, shoes, caps)
            if prev != "plant" and self.phase == "plant":
                self.descent_xyz = self.right_goal.copy()
                self.descent_xyz[2] = self.cap0[1, 2] + self.height
            xi = float(com[0] + v[0] / OMEGA)
            if prev != "transfer" and self.phase == "transfer":
                self.g["xi_td"], self.g["tip_td"] = xi, float(tips[1, 0])
            # gate observations (every tick, like the GPU version)
            g = self.g
            ahead = float(com[0] - tips[1, 0])
            if self.touch is not None:
                g["max_ahead"] = max(g["max_ahead"], ahead)
                if t >= self.touch["t"] + self.transfer_s:
                    g["vx_after"] = max(g["vx_after"], float(v[0]))
            R = d.xmat[self.ref.pole[1]].reshape(3, 3)
            pitch = float(np.degrees(np.arctan2(R[0, 2], R[2, 2])))
            knee = float(np.degrees(d.qpos[self.knee_adr]))
            if self.lift_time is not None:
                ok = abs(v[0]) < .08 and abs(ahead) < .05 and 0. <= pitch <= 8. and -40. <= knee <= -20.
                g["settle"] = g["settle"] + 1 if ok else 0
                g.update(end_pitch_deg=pitch, end_knee_deg=knee, end_ahead_m=ahead, end_vx=float(v[0]))

        def start_descent(self, t, progress, capture_x):
            return t - self.enter >= SWING_S - 1e-9

        def rear_ready(self, capture, tips, caps):
            return (caps[1] >= self.lift_share * self.ref.weight and np.linalg.norm(capture - tips[1, :2]) <= .06
                    and abs(self._vx) <= .10)

        def targets(self, t, com, v):
            share, body_pitch, pole_angles, com_target = super().targets(t, com, v)
            if self.phase == "swing":
                age = t - self.enter
                self.cap_targets[1, :2] = self.cap0[1, :2] + H.c2_move(np.clip(age / SWING_S, 0., 1.)) * (
                    self.right_goal[:2] - self.cap0[1, :2])
                self.cap_targets[1, 2] = self.cap0[1, 2] + self.height * H.c2_move(np.clip(age / .14, 0., 1.))
            elif self.phase == "plant":
                f = H.c2_move(np.clip((t - self.enter) / self.descent_s, 0., 1.))
                self.cap_targets[1] = self.descent_xyz
                self.cap_targets[1, 2] = (1. - f) * self.descent_xyz[2] + f * self.ground
            self.knee_flex_now = 0.
            if self.phase in ("transfer", "roll"):
                e = float(com[0] + v[0] / OMEGA - self.right_goal[0])
                since = t - self.touch["t"]
                b10 = H.c2_move(np.clip(since / .10, 0., 1.))
                theta = float(np.clip(-self.k_theta * e + self.trim, np.deg2rad(-15.), np.deg2rad(3.)))
                pole_angles = list(pole_angles)
                pole_angles[1] = (1. - b10) * pole_angles[1] + b10 * (theta - self.theta_mount)
                body_pitch = body_pitch - b10 * float(np.clip(.5 * self.k_theta * e, -.15, .15))
                ramp = H.c2_move(np.clip(since / self.transfer_s, 0., 1.))
                brace = self.brace * float(np.clip((self.right_goal[0] - com[0]) / self.decay, 0., 1.))
                share = ramp * (1. - brace)
                if self.phase == "roll":
                    share += (1. - share) * H.c2_move(np.clip((t - self.enter) / .25, 0., 1.))
                flex = self.knee_flex * H.c2_move(np.clip(since / self.knee_s, 0., 1.)) + 1.5 * max(0., e)
                self.knee_flex_now = float(np.clip(flex, 0., np.deg2rad(40.)))
                com_target = com_target.copy()
                com_target[2] -= .40 * (1. - np.cos(self.knee_flex_now))
            self.load_share = float(share)
            return self.load_share, body_pitch, pole_angles, com_target

    return DCMController


def cpu_simulate(params, seed, record=False):
    """CPU MuJoCo run of the DCM controller (nominal model); returns (result dict with gates, trace)."""
    H, ref = open_hooks()
    cls = make_cpu_controller_class()
    ctrl_box = {}

    def factory(ref_, p, repaired):
        ctrl_box["c"] = cls(ref_, p, repaired)
        return ctrl_box["c"]
    result, trace = H.simulate(ref, np.asarray(params, float), int(seed), record=record, controller_factory=factory)
    result = dict(result, **ctrl_box["c"].g)
    result.update(gate_flags(result))
    result["score"] = dcm_objective(result)
    return result, trace


# ------------------------------------------------------------------------------------------------ gates / objective
def gate_flags(r):
    """Per-gate pass flags from a scalar result dict (CPU result or one GPU world)."""
    td = r["touchdown_s"] is not None and not (isinstance(r["touchdown_s"], float) and np.isnan(r["touchdown_s"]))
    peak = float(np.max(r["peak_strap_tension_N"]))
    flags = dict(strap=peak < 50., touchdown=bool(td),
                 place=bool(td and r["tip_td"] >= r["xi_td"] - .020),
                 ahead=bool(td and r["max_ahead"] < .10),
                 vx=bool(td and r["vx_after"] < .30),
                 settle=bool(r["settle"] >= SETTLE_TICKS),
                 full=bool(r["full"]), upright=not bool(r["fell"]))
    flags["passed"] = all(flags[g] for g in GATES)
    flags["gates_failed"] = sum(not flags[g] for g in GATES)
    return {f"gate_{k}" if k in GATES else k: v for k, v in flags.items()}


def dcm_objective(r):
    """Lexicographic score (lower is better): 100 per failed gate, then shaping toward each gate."""
    f = gate_flags(r)
    strap = 6. * float(r["strap_excess_integral"]) + .5 * min(100., max(0., float(np.max(r["peak_strap_tension_N"])) - 50.))
    td = f["gate_touchdown"]
    if r["no_lean"]:
        base = (350. + 180. * r["premature_liftoff"] + 100. * r["fell"] - 200. * min(.25, r["peak_vx"])
                - 160. * min(.12, r["peak_ahead_m"]))
    elif not td:
        base = 240. + 45. * r["fell"] - 20. * min(1., r["end_s"])
    else:
        base = (18. * r["fell"] + 30. * (not r["settled"]) + 18. * (not r["rear_lift"])
                + .08 * max(0., abs(r["touchdown_x_error_mm"]) - 20.) + .05 * r["touchdown_error_mm"]
                + .10 * max(0., 150. - r["end_right_N"]) + .2 * max(0., r["slip_mm"] - 20.)
                + 7. * r["torque_excess"] - 12. * r["full"])
        base += .5 * 1000. * max(0., r["xi_td"] - .020 - r["tip_td"])
        base += 300. * max(0., r["max_ahead"] - .10) + 100. * max(0., r["vx_after"] - .30)
        base += 50. * (1. - min(r["settle"], SETTLE_TICKS) / SETTLE_TICKS)
    return 100. * f["gates_failed"] + base + strap


def describe(r):
    if r.get("passed"):
        return "plants at the capture point, brakes over the new pole and settles with the knee bent (all gates pass)"
    if r["premature_liftoff"]:
        return "halts when the right pole rises before the lean gate"
    if r["no_lean"]:
        return "never opens the forward-lean gate"
    if not r["gate_touchdown"]:
        return "swings but does not plant the right pole"
    if not r["gate_place"]:
        return "plants the right pole short of the capture point"
    if r["fell"]:
        return "plants at the capture point but topples during the transfer"
    if not r["rear_lift"]:
        return "plants and holds but never lifts the trailing pole"
    if not r["gate_settle"]:
        return "completes the step but does not settle inside the end-pose band"
    if not r["gate_strap"]:
        return "completes the step but pulls on a foot strap above 50 N"
    return "completes the step but misses a gate"


# ------------------------------------------------------------------------------------------------ GPU
class DCMRollout(G.Rollout):
    n_params = len(G.NAMES) + len(DCM_NAMES)

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        m = self.mjm
        R = self.pole0[1]
        self.theta_mount = float(torch.atan2(R[0, 2], R[2, 2]))
        self.ground = float(m.geom_pos[self.floor, 2]) + self.r - .004
        self.knee_adr = int(m.joint("right_knee").qposadr[0])

    def _init_controller(self, P):
        n0 = len(G.NAMES)
        super()._init_controller(P[:, :n0])
        self.P = P
        (self.margin_p, self.k_theta, trim_deg, knee_deg, self.knee_s, self.brace, self.decay,
         self.descent_s) = P[:, n0:].unbind(1)
        self.trim, self.knee_flex = torch.deg2rad(trim_deg), torch.deg2rad(knee_deg)
        self.fixed_step, self.fixed_height = self.step.clone(), self.height.clone()
        N, f64 = self.N, self.float_options
        z = lambda *s: torch.zeros(N, *s, **f64)
        self.descent_xyz = z(3)
        self.knee_flex_now = z()
        self.xi_td, self.tip_td = torch.full((N,), torch.nan, **f64), torch.full((N,), torch.nan, **f64)
        self.max_ahead, self.vx_after = torch.full((N,), -1., **f64), torch.full((N,), -1., **f64)
        self.settle = torch.zeros(N, dtype=torch.long, device=self.dev)
        self.end_pitch, self.end_knee = torch.full((N,), torch.nan, **f64), torch.full((N,), torch.nan, **f64)
        self.end_ahead, self.end_vx = torch.full((N,), torch.nan, **f64), torch.full((N,), torch.nan, **f64)

    def transfer_timeout(self):
        return self.transfer_s + 1.

    def start_descent(self, t, progress, capture_x):
        return t - self.enter >= SWING_S - 1e-9

    def rear_ready(self, capture, tips, caps, com, v):
        return ((caps[:, 1] >= self.lift_share * self.weight) & ((capture - tips[:, 1, :2]).norm(dim=-1) <= .06)
                & (v[:, 0].abs() <= .10))

    def advance(self, t, com, v, tips, caps, active):
        phase = self.phase
        moving3 = (phase == PULL) | (phase == SWING) | (phase == PLANT)
        impact = moving3 & self.clear & (caps[:, 1] >= 20.)
        do = ((phase == PULL) | (phase == SWING)) & ~impact & active
        remaining = torch.where(phase == PULL, self.enter + ARM_LEAD + SWING_S + self.descent_s - t,
                                self.enter + SWING_S + self.descent_s - t).clamp_min(0.)
        origin = self.tip0[1, 0]
        p = tips[:, 0, 0]
        pred = p + torch.exp(OMEGA * remaining) * (com[:, 0] + v[:, 0] / OMEGA - p)
        goal = (pred + self.margin_p).clamp(origin + .20, origin + .40)
        self.right_goal[:, 0] = torch.where(do, goal, self.right_goal[:, 0])
        step = torch.where(do, goal - origin, self.step)
        ceiling = (.028 + (step - .20) / .20 * .022).clamp(.028, .050)
        self.height = torch.where(do, torch.minimum(self.fixed_height * step / self.fixed_step, ceiling), self.height)
        self.step = step
        prev = self.phase.clone()
        super().advance(t, com, v, tips, caps, active)
        started = active & (prev != PLANT) & (self.phase == PLANT)
        dxyz = torch.cat((self.right_goal[:, :2], (self.tip0[1, 2] + self.height)[:, None]), 1)
        self.descent_xyz = torch.where(started[:, None], dxyz, self.descent_xyz)
        xi = com[:, 0] + v[:, 0] / OMEGA
        new_td = active & (prev != TRANSFER) & (self.phase == TRANSFER)
        self.xi_td = torch.where(new_td, xi, self.xi_td)
        self.tip_td = torch.where(new_td, tips[:, 1, 0], self.tip_td)
        ahead = com[:, 0] - tips[:, 1, 0]
        td = active & self.has_touch
        self.max_ahead = torch.where(td, torch.maximum(self.max_ahead, ahead), self.max_ahead)
        after = td & (t >= self.touch_t + self.transfer_s)
        self.vx_after = torch.where(after, torch.maximum(self.vx_after, v[:, 0]), self.vx_after)
        R = self.ctx["st"]["xmat"][:, self.pole[1]]
        pitch = torch.rad2deg(torch.atan2(R[:, 0, 2], R[:, 2, 2]))
        knee = torch.rad2deg(self.ctx["q"][:, self.knee_adr])
        lifted = active & self.has_lift
        ok = (v[:, 0].abs() < .08) & (ahead.abs() < .05) & (pitch >= 0.) & (pitch <= 8.) & (knee >= -40.) & (knee <= -20.)
        self.settle = torch.where(lifted, torch.where(ok, self.settle + 1, 0), self.settle)
        self.end_pitch = torch.where(lifted, pitch, self.end_pitch)
        self.end_knee = torch.where(lifted, knee, self.end_knee)
        self.end_ahead = torch.where(lifted, ahead, self.end_ahead)
        self.end_vx = torch.where(lifted, v[:, 0], self.end_vx)

    def targets(self, t, com, v, phase):
        share, body_pitch, pole, com_t, cap = super().targets(t, com, v, phase)
        sw, pl = phase == SWING, phase == PLANT
        age = t - self.enter
        swing_xy = self.tip0[1, :2] + c2c(age / SWING_S)[:, None] * (self.right_goal[:, :2] - self.tip0[1, :2])
        swing_z = self.tip0[1, 2] + self.height * c2c(age / .14)
        f = c2c(age / self.descent_s)
        plant_z = (1. - f) * self.descent_xyz[:, 2] + f * self.ground
        swing_cap = torch.cat((swing_xy, swing_z[:, None]), 1)
        plant_cap = torch.cat((self.descent_xyz[:, :2], plant_z[:, None]), 1)
        cap = cap.clone()
        cap[:, 1] = torch.where(sw[:, None], swing_cap, torch.where(pl[:, None], plant_cap, cap[:, 1]))
        tr = (phase == TRANSFER) | (phase == ROLL)
        e = com[:, 0] + v[:, 0] / OMEGA - self.right_goal[:, 0]
        since = t - self.touch_t
        b10 = c2c(since / .10)
        theta = (-self.k_theta * e + self.trim).clamp(np.deg2rad(-15.), np.deg2rad(3.))
        pole = torch.stack((pole[:, 0], torch.where(tr, (1. - b10) * pole[:, 1] + b10 * (theta - self.theta_mount),
                                                    pole[:, 1])), 1)
        body_pitch = torch.where(tr, body_pitch - b10 * (.5 * self.k_theta * e).clamp(-.15, .15), body_pitch)
        ramp = c2c(since / self.transfer_s)
        brace = self.brace * ((self.right_goal[:, 0] - com[:, 0]) / self.decay).clamp(0., 1.)
        s_tr = ramp * (1. - brace)
        s_tr = torch.where(phase == ROLL, s_tr + (1. - s_tr) * c2c((t - self.enter) / .25), s_tr)
        share = torch.where(tr, s_tr, share)
        flex = (self.knee_flex * c2c(since / self.knee_s) + 1.5 * e.clamp_min(0.)).clamp(0., np.deg2rad(40.))
        self.knee_flex_now = torch.where(tr, flex, 0.)
        com_t = com_t.clone()
        com_t[:, 2] = com_t[:, 2] - .40 * (1. - torch.cos(self.knee_flex_now))
        return share, body_pitch, pole, com_t, cap

    def posture_bias(self, bias, t):
        bias[:, self.knee_adr] = bias[:, self.knee_adr] - self.knee_flex_now
        return bias

    def extra_result(self):
        T = lambda x: x.cpu().numpy()
        return dict(xi_td=T(self.xi_td), tip_td=T(self.tip_td), max_ahead=T(self.max_ahead), vx_after=T(self.vx_after),
                    settle=T(self.settle), end_pitch_deg=T(self.end_pitch), end_knee_deg=T(self.end_knee),
                    end_ahead_m=T(self.end_ahead), end_vx=T(self.end_vx), final_step_m=T(self.step))


def gpu_row(res, i):
    """Scalar result dict for world i of a batched DCMRollout result (same keys as cpu_simulate)."""
    r = {k: (v[i] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(res["full"]) else v)
         for k, v in res.items() if k not in ("q", "phase")}
    if np.isnan(r["touchdown_s"]):
        r["touchdown_s"] = None
    for k in ("full", "fell", "no_lean", "premature_liftoff", "rear_lift", "settled"):
        r[k] = bool(r[k])
    return r
