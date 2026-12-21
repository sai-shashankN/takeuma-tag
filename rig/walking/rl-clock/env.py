"""Clock-conditioned environment for the mounted v4.2 rig."""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from rsl_rl.env import VecEnv
from tensordict import TensorDict

HERE = Path(__file__).resolve().parent
BASE_MODEL = HERE.parents[1] / "takeuma_v4.2.xml"
# TAKEUMA_MODEL swaps in a scene built around the same rider (e.g. the walled tag arena); the mount pose
# check still runs on the rider model it was saved for.
MODEL = Path(os.environ.get("TAKEUMA_MODEL", BASE_MODEL))
DT = .002
DECIMATION = 10
POLICY_DT = DT * DECIMATION
EPISODE_STEPS = round(10 / POLICY_DT)
PERIOD_S = .8
SWING_RATIO = .4
ACTION_SCALE = .3
HOLD_STEPS = round(.15 / DT)
TILT_COS = 2 ** -.5
BACK_ANGLE = float(np.deg2rad(6))
BACK_HOLD_ANGLE = float(np.deg2rad(2))
CONTACT_N = 1.
LIFTOFF_CLEARANCE_M = .01
PELVIS_HEIGHT_FRACTION = .75
FALL_CAUSES = ("", "torso_tilt", "pelvis_height", "body_floor", "back_lean_angle",
               "back_lean_hold", "physics_error")
TERMINATIONS = ("timeout", *FALL_CAUSES[1:])
REWARD_TERMS = ("speed_tracking", "swing_contact", "stance_slip", "alive", "upright",
                "pelvis_height", "action_rate", "torque", "energy")
M3_START_X = float(os.environ.get("START_X", "-3.6"))
# Stop / backward / pivot: a share of speed commands are 0 (march in place; with a turn command that is a pivot)
# or negative (walk backward, slower). Off by default.
STOP_FRACTION = float(os.environ.get("STOP_FRACTION", "0"))
BACKWARD_FRACTION = float(os.environ.get("BACKWARD_FRACTION", "0"))
BACKWARD_MIN = float(os.environ.get("BACKWARD_MIN", ".1"))
BACKWARD_MAX = float(os.environ.get("BACKWARD_MAX", ".3"))
STOP_EPS = .05


def sample_speed(u_speed, u_mode):
    """Forward speed in [SPEED_MIN, SPEED_MAX]; with STOP_FRACTION 0; with BACKWARD_FRACTION -[BACKWARD_MIN, MAX]."""
    if SPEED_TOP_FRACTION > 0:
        top = torch.rand_like(u_speed) < SPEED_TOP_FRACTION
        u_speed = torch.where(top, 1. - (SPEED_BAND / M3_COMMAND_SPAN) * torch.rand_like(u_speed), u_speed)
    forward = M3_COMMAND_MIN + M3_COMMAND_SPAN * u_speed
    backward = -(BACKWARD_MIN + (BACKWARD_MAX - BACKWARD_MIN) * u_speed)
    speed = torch.where(u_mode < STOP_FRACTION, torch.zeros_like(forward), forward)
    return torch.where((u_mode >= STOP_FRACTION) & (u_mode < STOP_FRACTION + BACKWARD_FRACTION), backward, speed)
M3_EDGE_X = 3.8
M3_EPISODE_STEPS = round(20 / POLICY_DT)
M3_COMMAND_MIN = float(os.environ.get("SPEED_MIN", ".2"))
M3_COMMAND_SPAN = float(os.environ.get("SPEED_MAX", ".6")) - M3_COMMAND_MIN
# Change speed (and with it step length) mid-run so the walker learns short and long steps.
SPEED_CHANGE_S = float(os.environ.get("SPEED_CHANGE_S", "0"))  # mean seconds between speed changes; 0 = never
# Heading-free walking (for navigation): tip offsets measured along the rider's own heading instead of world x,
# random start headings, and turn commands that change mid-run around a running heading target.
HEADING_FRAME = os.environ.get("HEADING_FRAME", "0") == "1"
RANDOM_HEADING = os.environ.get("RANDOM_HEADING", "0") == "1"
YAW_CHANGE_S = float(os.environ.get("YAW_CHANGE_S", "0"))
M3_CLEARANCE_M = .08
M3_MID_SWING_SIGMA = .07
M4_MAX_YAW_RATE = .3
M4_STRAIGHT_FRACTION = float(os.environ.get("STRAIGHT_FRACTION", ".25"))
M4_CLEARANCE_WEIGHT = .22
M4B_YAW_LEVELS = (.10, .15, .20, .25, .30, .35, .40, .50, .60)  # later levels: faster turns for navigation
M4B_PITCH_LIMIT = .26
M4B_HIP_YAW_LIMIT = .26
M4B_PLACEMENT_ACTIONS = 3
M4B_CLEARANCE_WEIGHT = .45
M4B_YAW_FILTER = POLICY_DT / .4
# Own step rhythm: one extra action sets how fast the gait clock runs (rate 1 = the 0.8 s cycle).
RHYTHM = os.environ.get("RHYTHM", "0") == "1"
RHYTHM_RANGE = float(os.environ.get("RHYTHM_RANGE", ".35"))   # rate = exp(range * action): cycle 0.56-1.14 s
RHYTHM_TAU_S = .15                                             # rate follows its action with this lag
RHYTHM_RATE_LIMITS = (.7, 1.6)                                 # cycle 0.5-1.14 s
# Starting guess for the rhythm: the old cycle up to the old top speed, then step faster in proportion (same
# step length); the walker's own rhythm action adjusts around it.
RHYTHM_PRIOR_MPS = float(os.environ.get("RHYTHM_PRIOR_MPS", ".7"))
SPEED_CAP_MAX = float(os.environ.get("SPEED_CAP_MAX", "1.1"))
WALL_END_M = float(os.environ.get("WALL_END_M", "0"))  # arena only: end runs this close to a wall
GENTLE_TURN = float(os.environ.get("GENTLE_TURN", ".45"))  # lower half of the trained 0.3-0.6 rad/s walking turns
RHYTHM_ACTION_RATE = .05      # cost on changing the rhythm action from one step to the next


def rhythm_rate(action, command):
    prior = (command / RHYTHM_PRIOR_MPS).clamp_min(1.)
    return (prior * torch.exp(RHYTHM_RANGE * action.clamp(-1, 1))).clamp(*RHYTHM_RATE_LIMITS)
M4C_PLACEMENT_ACTIONS = M4B_PLACEMENT_ACTIONS + 1 + int(RHYTHM)
# Self-found top speed: the speed range grows while the fastest commands are tracked without falls.
SPEED_AUTO = os.environ.get("SPEED_AUTO", "0") == "1"
SPEED_TOP_FRACTION = float(os.environ.get("SPEED_TOP_FRACTION", "0"))  # share of commands in the top band
SPEED_BAND = .1
M4C_HIP_TURN_LIMITS = (float(os.environ.get("HIP_TURN_RIGHT", ".18")), .36)  # right, left
M4C_STEP_ASSIST = .125
M4C_YAW_WEIGHT = 3.5


class SpeedCap:
    """Grow (or shrink) the top commanded speed, but only while every other skill holds.

    Measured on commands within GATE_BAND of the cap, and (for tracking) only once a command has been held for 1 s.
    Each window (`samples` settled rider-steps at the cap) the cap may rise by `step`, after two passing windows in a
    row and not before `hold_windows` windows, if all hold:
      - at the cap: mean |speed error| <= max(track_mps, 1.15 x ordinary forward error + .01), shortfall < .05 m/s;
      - at the cap: falls <= 1.25 x ordinary forward walking + 0.002/s;
      - turning at the cap (enough samples each way) about as accurate as turning at ordinary speeds;
      - vs the first window (the starting walker): falls, ordinary turning and stop/backward not clearly worse.
    It drops by `step` (not below its start) if falls at the cap or its speed error get clearly worse than allowed."""

    GATE_BAND = .03
    KEYS = ("band_n", "band_err", "band_short", "band_live", "band_falls", "fwd_live", "fwd_falls", "all_live",
            "all_falls", "bt_left", "bt_right", "bt_err", "turn_n", "turn_err", "slow_n", "slow_err", "fwd_n", "fwd_err")

    def __init__(self, device, samples=float(os.environ.get("SPEED_CAP_SAMPLES", "3e5")), step=.05,
                 track_mps=float(os.environ.get("SPEED_CAP_TRACK", ".07")),
                 hold_windows=int(os.environ.get("SPEED_CAP_HOLD", "3")), min_turn=float(os.environ.get("SPEED_CAP_MIN_TURN", "1e4"))):
        global M3_COMMAND_SPAN
        self.start = self.cap = M3_COMMAND_MIN + M3_COMMAND_SPAN
        # Resuming a run: carry on from the top speed it had already reached (the start stays the floor).
        if os.environ.get("SPEED_CAP_START"):
            self.cap = float(os.environ["SPEED_CAP_START"])
            M3_COMMAND_SPAN = self.cap - M3_COMMAND_MIN
        self.samples, self.step, self.track, self.hold, self.min_turn = samples, step, track_mps, hold_windows, min_turn
        self.acc = torch.zeros(len(self.KEYS), device=device)
        self.baseline = None
        self.windows = self.passes = 0
        self.history = []

    def add(self, command, speed, fell, alive, yaw_rate=None, yaw_command=None, settled=None):
        forward = command > STOP_EPS
        band = (command > self.cap - self.GATE_BAND - 1e-6) & forward
        live = alive.float()
        ok = live if settled is None else live * settled.float()
        err = (speed - command).abs()
        f = fell.float()
        z = torch.zeros((), device=command.device)
        bt = (band & forward).float() * ok
        if yaw_rate is not None and yaw_command is not None:
            yerr = (yaw_rate - yaw_command).abs()
            turning = (yaw_command != 0.).float()
            # At the cap only gentle turns count: sharp turns may simply be impossible at top speed, and
            # the navigator limits turning there anyway; they must not freeze the speed cap.
            gentle = (yaw_command.abs() <= GENTLE_TURN).float()
            btl, btr = bt * gentle * (yaw_command > 0).float(), bt * gentle * (yaw_command < 0).float()
            ot = (~band & forward).float() * turning * ok
            turn = (btl.sum(), btr.sum(), (yerr * (btl + btr)).sum(), ot.sum(), (yerr * ot).sum())
        else:
            turn = (z, z, z, z, z)
        slow = (~forward).float() * ok
        fwd = (~band & forward).float()
        fwd_ok = fwd * ok
        self.acc += torch.stack((
            bt.sum(), (err * bt).sum(), ((command - speed) * bt).sum(), (band.float() * live).sum(), (band.float() * f).sum(),
            (fwd * live).sum(), (fwd * f).sum(), live.sum(), f.sum(), *turn, slow.sum(), (err * slow).sum(),
            fwd_ok.sum(), (err * fwd_ok).sum()))

    def maybe_update(self):
        """Called once per training iteration (keeps GPU syncs out of the step loop)."""
        if float(self.acc[0]) >= self.samples:
            self.update()

    def stats(self):
        a = dict(zip(self.KEYS, self.acc.tolist()))
        per = lambda num, den: a[num] / max(a[den], 1.)
        rate = lambda num, den: a[num] / max(a[den] * POLICY_DT, 1e-6)
        return dict(band_err=per("band_err", "band_n"), band_short=per("band_short", "band_n"),
                    band_falls_s=rate("band_falls", "band_live"), fwd_falls_s=rate("fwd_falls", "fwd_live"),
                    all_falls_s=rate("all_falls", "all_live"),
                    band_turn_err=a["bt_err"] / max(a["bt_left"] + a["bt_right"], 1.),
                    band_turn_samples=min(a["bt_left"], a["bt_right"]),
                    turn_err=per("turn_err", "turn_n"), slow_err=per("slow_err", "slow_n"),
                    fwd_err=per("fwd_err", "fwd_n"))

    def update(self):
        st = self.stats()
        self.windows += 1
        if self.baseline is None:
            self.baseline = dict(st)
        b = self.baseline
        allowed = 1.25 * st["fwd_falls_s"] + .002
        checks = dict(
            speed_at_cap=st["band_err"] <= max(self.track, 1.15 * st["fwd_err"] + .01) and st["band_short"] < .05,
            falls_at_cap=st["band_falls_s"] <= allowed,
            turning_at_cap=st["band_turn_samples"] >= self.min_turn
            and st["band_turn_err"] <= 1.25 * max(st["turn_err"], .05) + .02,
            falls_overall=st["all_falls_s"] <= 1.25 * b["all_falls_s"] + .002,
            turning=st["turn_err"] <= 1.25 * b["turn_err"] + .02,
            stop_and_backward=st["slow_err"] <= 1.25 * b["slow_err"] + .02)
        passed = all(checks.values())
        self.passes = self.passes + 1 if passed else 0
        old = self.cap
        if passed and self.passes >= 2 and self.windows > self.hold and old + self.step <= SPEED_CAP_MAX + 1e-6:
            self.cap, self.passes = old + self.step, 0
        elif st["band_falls_s"] > 2 * allowed or st["band_err"] > 2 * max(self.track, st["fwd_err"]):
            self.cap, self.passes = max(self.start, old - self.step), 0
        global M3_COMMAND_SPAN
        M3_COMMAND_SPAN = self.cap - M3_COMMAND_MIN
        self.history.append(dict(window=self.windows, cap=round(old, 3), new_cap=round(self.cap, 3),
                                 failed=[k for k, ok in checks.items() if not ok],
                                 **{k: round(v, 4) for k, v in st.items()}))
        self.acc.zero_()

    def report(self):
        st = self.stats()
        return dict(cap_mps=round(self.cap, 3), band_seconds=round(float(self.acc[0]) * POLICY_DT, 1),
                    band_track_err=round(st["band_err"], 3), changes=self.history[-2:])


class Rig:
    def __init__(self, model_path=None):
        self.model = mujoco.MjModel.from_xml_path(str(MODEL if model_path is None else model_path))
        mount = json.loads((HERE.parent / "v4" / "mount-v4.2.json").read_text())
        if hashlib.sha256(BASE_MODEL.read_bytes()).hexdigest() != mount["model_sha256"]:
            raise ValueError("The mount pose was saved for a different rig")
        m = self.model
        if m.opt.timestep != DT or not np.all((m.actuator_gaintype == 0) & (m.actuator_biastype == 1)):
            raise ValueError("Expected 2 ms physics and position servos")
        self.q0 = np.asarray(mount["qpos"])
        self.ctrl0 = np.asarray(mount["ctrl"])
        joints = m.actuator_trnid[:, 0]
        self.qadr = m.jnt_qposadr[joints]
        self.dadr = m.jnt_dofadr[joints]
        self.rider = m.body("rider").id
        self.base_dof = int(m.joint("rider_base").dofadr[0])
        self.hip_pitch = [m.actuator(side + "_hip_pitch").id for side in ("left", "right")]
        self.hip_yaw = [m.actuator(side + "_hip_yaw").id for side in ("left", "right")]
        self.floor = m.geom("floor").id
        self.tips = [m.geom(side + "_tip").id for side in ("left", "right")]
        self.poles = [int(m.geom_bodyid[tip]) for tip in self.tips]
        self.radii = m.geom_size[self.tips, 0]
        d = self.mounted_data()
        self.floor_z = float(d.geom_xpos[self.floor, 2])
        self.floor_xy = d.geom_xpos[self.floor, :2].copy()
        self.floor_half_size = m.geom_size[self.floor, :2].copy()
        # A walled arena has no floor edge to fall off: walls stop the rider, so no "floor_end" ending.
        self.walled = any(m.geom(i).name.startswith("wall_") for i in range(m.ngeom))
        self.height = float(d.xpos[self.rider, 2] - self.floor_z)
        self.weight = float(m.body_mass.sum() * abs(m.opt.gravity[2]))
        self.minimum_height = self.floor_z + PELVIS_HEIGHT_FRACTION * self.height

    def mounted_data(self):
        d = mujoco.MjData(self.model)
        d.qpos[:] = self.q0
        d.ctrl[:] = self.ctrl0
        mujoco.mj_forward(self.model, d)
        return d

    def reset_sample(self, generator, count, device, noisy=True, *, m3=False):
        def uniform(shape):
            return torch.rand(shape, generator=generator, device=device)

        q = torch.as_tensor(self.q0, dtype=torch.float32, device=device).repeat(count, 1)
        v = torch.zeros((count, self.model.nv), device=device)
        if noisy:
            q[:, self.qadr] += .01 * (2 * uniform((count, self.model.nu)) - 1)
            v[:, self.dadr] = .05 * (2 * uniform((count, self.model.nu)) - 1)
            v[:, self.base_dof] = .3 * uniform((count,))
        if m3:
            q[:, self.model.joint("rider_base").qposadr[0]] = M3_START_X
        if m3:
            return q, v, sample_speed(uniform((count,)), uniform((count,)))
        return q, v, .2 + .3 * uniform((count,))


def clock(steps):
    phase = steps * (POLICY_DT / PERIOD_S)
    return torch.stack((phase, phase + .5), dim=1) % 1.


# Step-through gait: each stilt must land clearly ahead of the other one, like walking down
# stairs taking alternate steps (L 1 3 5 / R 2 4 6), not one stilt leading and the other only catching up to it.
STEP_THROUGH_TARGET_M = .20
STEP_THROUGH_SIGMA = .06
STEP_THROUGH_WEIGHT = float(os.environ.get("STEP_THROUGH_WEIGHT", "1.0"))


def step_through_term(steps, tip_xy, forward_xy, alive, command=None):
    """Reward each tip, around its own touchdown time, for being ahead of the other tip along the heading."""
    phase = clock(steps)
    from_touchdown = (phase - SWING_RATIO + .5) % 1. - .5
    window = torch.exp(-.5 * (from_touchdown / STEP_THROUGH_SIGMA).square())
    forward = forward_xy / forward_xy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    ahead = ((tip_xy[:, 0] - tip_xy[:, 1]) * forward).sum(dim=-1)
    lead = torch.stack((ahead, -ahead), dim=1)
    # Concave in the lead: the shorter of the two steps earns the most from growing, so evening the steps out pays.
    target = STEP_THROUGH_TARGET_M
    moving = 1.
    if command is not None:
        # Step length follows the commanded speed: 20 cm lead at 0.4 m/s, shorter when slow, longer when fast.
        # Walking backward, each stilt should land behind the other one; when stopped (marching in place) no lead.
        lead = lead * torch.where(command < -STOP_EPS, -1., 1.)[:, None]
        target = (STEP_THROUGH_TARGET_M * command.abs() / .4).clamp(.08, .30)[:, None]
        moving = (command.abs() >= STOP_EPS).float()
    score = torch.where(lead > 0, torch.tanh(2. * lead / target), (lead / target).clamp_min(-1.))
    return POLICY_DT * STEP_THROUGH_WEIGHT * (window * score).sum(dim=1) * alive * moving


# Narrow stance: the shoves taught a wide, splayed stance (tips ~70 cm apart vs 32 cm mounted).
STANCE_WIDTH_FREE_M = .40
STANCE_WIDTH_WEIGHT = float(os.environ.get("STANCE_WIDTH_WEIGHT", "0.5"))


def stance_width_term(tip_xy, forward_xy, alive):
    """Penalise the stilt tips spreading sideways beyond STANCE_WIDTH_FREE_M (measured across the heading)."""
    forward = forward_xy / forward_xy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    lateral = torch.stack((-forward[:, 1], forward[:, 0]), dim=-1)
    width = ((tip_xy[:, 0] - tip_xy[:, 1]) * lateral).sum(dim=-1).abs()
    excess = (width - STANCE_WIDTH_FREE_M).clamp_min(0.) / .10
    return -POLICY_DT * STANCE_WIDTH_WEIGHT * excess.square().clamp(max=9.) * alive


# Torso posture: the walker leaned back ~20 deg ("hip thrust") to brake; takeuma riders lean
# slightly forward and let gravity carry them. Penalise backward lean beyond TORSO_BACK_FREE_DEG.
TORSO_BACK_FREE_DEG = 2.
STRAIGHT_HOLD_WEIGHT = float(os.environ.get("STRAIGHT_HOLD_WEIGHT", "0.5"))
# Heading hold: when told to go straight, penalise the accumulated heading error (not just the turn rate), so a
# slow steady drift that a rate penalty barely notices still costs. Scale: 0.05 rad (~3 deg) off = 1 unit.
HEADING_HOLD_WEIGHT = float(os.environ.get("HEADING_HOLD_WEIGHT", "0.0"))
TORSO_LEAN_WEIGHT = float(os.environ.get("TORSO_LEAN_WEIGHT", "0.5"))


def torso_lean_term(rotation, alive):
    """rotation: rider xmat (B, 3, 3). Penalise the torso's up axis tilting backward along its own heading."""
    up = rotation[..., :, 2]
    forward = rotation[..., :2, 0]
    forward = forward / forward.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    lean = torch.rad2deg(torch.atan2((up[..., :2] * forward).sum(dim=-1), up[..., 2]))  # + forward, - backward
    back = (-lean - TORSO_BACK_FREE_DEG).clamp_min(0.) / 10.
    return -POLICY_DT * TORSO_LEAN_WEIGHT * back.square().clamp(max=9.) * alive


def reward_terms(steps, command, speed, load, tip_vxy, up_z, height_delta,
                 torque, joint_v, action_delta, alive, *, clearance=None,
                 yaw_rate=None, yaw_command=None, heading_cos=None, m4b=False, yaw_weight=None, rate=None):
    phase = clock(steps)
    # Phase-window terms are scaled by the clock rate, so a window is worth the same however long it lasts in real
    # time: slowing the clock in a rewarded window (or racing through a penalised one) gains nothing.
    per_phase = 1. if rate is None else rate
    swing = torch.sigmoid(16 * (torch.cos(2 * torch.pi * (phase - SWING_RATIO / 2))
                                - np.cos(np.pi * SWING_RATIO)))
    terms = (
        2. * torch.exp(-((speed - command) / .2).square()),
        -.65 * (swing * load).sum(dim=1) * per_phase,
        -.65 * ((1 - swing) * tip_vxy.square().sum(dim=-1)).sum(dim=1) * per_phase,
        .3 * alive,
        -.5 * (1 - up_z),
        -4. * height_delta.square(),
        -.05 * action_delta.square().mean(dim=1),
        -1e-5 * torque.square().mean(dim=1),
        -1e-4 * (torque * joint_v).abs().mean(dim=1),
    )
    if clearance is not None:
        from_mid_swing = (phase - SWING_RATIO / 2 + .5) % 1. - .5
        mid_swing = torch.exp(-.5 * (from_mid_swing / M3_MID_SWING_SIGMA).square())
        height_score = (clearance / M3_CLEARANCE_M).clamp(0., 1.)
        if m4b:
            shortfall = ((.05 - clearance.clamp_min(0.)) / .05).clamp_min(0.)
            lift = M4B_CLEARANCE_WEIGHT * height_score - .30 * shortfall
            terms += ((mid_swing * lift).sum(dim=1) * alive * per_phase,)
        else:
            weight = M4_CLEARANCE_WEIGHT if yaw_command is not None else .15
            terms += (weight * (mid_swing * height_score).sum(dim=1) * alive * per_phase,)
    if yaw_command is not None:
        heading_score = torch.exp(3. * (heading_cos.clamp(-1., 1.) - 1.))
        error_sq = (yaw_rate - yaw_command).square()
        if yaw_weight is not None:
            terms += ((yaw_weight * torch.exp(-error_sq / .10) + .65 * heading_score) * alive,)
        elif m4b:
            terms += ((2. * torch.exp(-error_sq / .25) + .45 * heading_score) * alive,)
        else:
            terms += ((.45 * torch.exp(-error_sq / .25 ** 2) + .25 * heading_score) * alive,)
    return POLICY_DT * torch.stack(terms, dim=1)


def heading_reference(steps, yaw_command):
    angle = steps * POLICY_DT * yaw_command
    return torch.stack((angle.cos(), angle.sin()), dim=-1)


def heading_motion(rotation, base_velocity, reference):
    """Speed along the reference and heading rate of the rider's projected forward axis."""
    forward = rotation[..., :2, 0]
    norm_sq = (forward * forward).sum(dim=-1).clamp_min(1e-6)
    speed = (base_velocity[..., :2] * reference).sum(dim=-1)
    yaw_rate = (rotation[..., 2, 1:] * base_velocity[..., 4:6]).sum(dim=-1) / norm_sq
    heading_cos = (forward * reference).sum(dim=-1) / norm_sq.sqrt()
    return speed, yaw_rate, heading_cos


def placement_offsets(steps, yaw_command, actions):
    phase = clock(steps)
    swing = torch.sin(torch.pi * (phase / SWING_RATIO).clamp(0., 1.)).square()
    stance = torch.sin(torch.pi * ((phase - SWING_RATIO) / (1. - SWING_RATIO)).clamp(0., 1.)).square()
    authority = (yaw_command.abs() / M4B_YAW_LEVELS[0]).clamp_max(1.)
    pitch = M4B_PITCH_LIMIT * authority[:, None] * swing * actions[:, :2]
    # Split hip yaw helped left turns in the probe. The same pairing caused right-turn falls.
    yaw_assist = (yaw_command > 0.) * authority * actions[:, 2].clamp_min(0.)
    hip_yaw = M4B_HIP_YAW_LIMIT * yaw_assist[:, None] * (swing - stance)
    return pitch, hip_yaw


def hip_turn_offsets(load, turn):
    """React against the loaded hip while the free hip follows the heading."""
    support = (load / .65).clamp(0., 1.)
    return turn[:, None] * (.5 * (1. - support) - support)


def walking_turn_offsets(steps, command, load, action):
    phase = clock(steps)
    swing = torch.sin(torch.pi * (phase / SWING_RATIO).clamp(0., 1.)).square()
    turn = (command / M4B_YAW_LEVELS[0]).clamp(-1., 1.) * action
    turn *= (steps * POLICY_DT / .1).clamp_max(1.)
    pitch = M4C_STEP_ASSIST * turn[:, None] * torch.stack((-swing[:, 0], swing[:, 1]), dim=1)
    limit = torch.where(command < 0., M4C_HIP_TURN_LIMITS[0], M4C_HIP_TURN_LIMITS[1])
    return pitch, hip_turn_offsets(load, turn * limit)


def heading_error_features(rotation, steps, yaw_command, target_heading=None):
    actual = torch.nn.functional.normalize(rotation[..., :2, 0], dim=-1)
    if target_heading is None:
        target = heading_reference(steps, yaw_command)
    else:
        target = torch.stack((target_heading.cos(), target_heading.sin()), dim=-1)
    sine = actual[..., 0] * target[..., 1] - actual[..., 1] * target[..., 0]
    return torch.stack((sine, (actual * target).sum(dim=-1)), dim=-1)


class TurnCurriculum:
    def __init__(self, count, device):
        self.level = 0
        self.filtered_rate = torch.zeros(count, device=device)
        self.rates = torch.zeros_like(self.filtered_rate)
        # Steps since this turn command started (episode start or a mid-run command change).
        self.seg_steps = torch.zeros(count, dtype=torch.long, device=device)
        self.level_at_reset = torch.zeros(count, dtype=torch.long, device=device)
        self.attempts = torch.zeros(2, dtype=torch.long, device=device)
        self.successes = torch.zeros_like(self.attempts)

    @property
    def limit(self):
        return M4B_YAW_LEVELS[self.level]

    def reset(self, mask):
        self.filtered_rate.masked_fill_(mask, 0.)
        self.rates.masked_fill_(mask, 0.)
        self.seg_steps.masked_fill_(mask, 0)
        self.level_at_reset.masked_fill_(mask, self.level)

    def measure(self, yaw_rate):
        yaw_rate = torch.nan_to_num(yaw_rate, nan=0., posinf=0., neginf=0.)
        self.rates += yaw_rate
        self.seg_steps += 1
        return self.filtered_rate.lerp_(yaw_rate, M4B_YAW_FILTER)

    def current_level(self, command):
        return self.level

    def finish(self, steps, command, done, cause):
        # Judged per turn command: with mid-run command changes, each command is its own attempt.
        seg = self.seg_steps
        achieved = self.rates / seg.clamp_min(1)
        long_enough = seg * POLICY_DT >= (2.5 if YAW_CHANGE_S > 0 else 4.)
        eligible = (done & (command != 0.) & (self.level_at_reset == self.current_level(command))
                    & (long_enough | (cause != 0)))
        success = (cause == 0) & ((achieved - command).abs() <= .45 * command.abs())
        turning = eligible[:, None] & torch.stack((command < 0., command > 0.), dim=1)
        self.attempts += turning.sum(dim=0)
        self.successes += (turning & success[:, None]).sum(dim=0)

    def report(self):
        attempts = self.attempts.tolist()
        successes = self.successes.tolist()
        fractions = [s / n if n else None for s, n in zip(successes, attempts, strict=True)]
        old_limit = self.limit
        if min(attempts) >= 256:
            if min(fractions) >= .65 and self.level + 1 < len(M4B_YAW_LEVELS):
                self.level += 1
            self.attempts.zero_()
            self.successes.zero_()
        return dict(evaluated_limit_rad_s=old_limit, next_limit_rad_s=self.limit,
                    attempts=dict(zip(("right", "left"), attempts, strict=True)),
                    success_fraction=dict(zip(("right", "left"), fractions, strict=True)))


def directional_yaw_weight(levels):
    return M4C_YAW_WEIGHT if min(levels) == 0 else 2.


class DirectionalTurnCurriculum(TurnCurriculum):
    def __init__(self, count, device):
        super().__init__(count, device)
        self.levels = [0, 0]
        self.level_by_direction = torch.zeros(2, dtype=torch.long, device=device)
        self.limits = torch.full((2,), M4B_YAW_LEVELS[0], device=device)

    def set_levels(self, levels):
        self.levels[:] = levels
        self.level_by_direction[:] = torch.tensor(levels, device=self.limits.device)
        self.limits[:] = torch.tensor([M4B_YAW_LEVELS[i] for i in levels], device=self.limits.device)

    def reset(self, mask, yaw):
        self.filtered_rate.masked_fill_(mask, 0.)
        self.rates.masked_fill_(mask, 0.)
        self.seg_steps.masked_fill_(mask, 0)
        level = self.level_by_direction[(yaw >= 0.).long()]
        self.level_at_reset.copy_(torch.where(mask, level, self.level_at_reset))

    def current_level(self, command):
        return self.level_by_direction[(command >= 0.).long()]

    def report(self):
        attempts, successes = self.attempts.tolist(), self.successes.tolist()
        fractions = [s / n if n else None for s, n in zip(successes, attempts, strict=True)]
        before = self.levels.copy()
        for side, (n, score) in enumerate(zip(attempts, fractions, strict=True)):
            if n >= 256:
                if score >= .65 and self.levels[side] + 1 < len(M4B_YAW_LEVELS):
                    self.levels[side] += 1
                self.attempts[side] = 0
                self.successes[side] = 0
        if before != self.levels:
            self.set_levels(self.levels)
        sides = ("right", "left")
        return dict(evaluated_limits_rad_s=dict(zip(sides, (M4B_YAW_LEVELS[i] for i in before), strict=True)),
                    next_limits_rad_s=dict(zip(sides, (M4B_YAW_LEVELS[i] for i in self.levels), strict=True)),
                    attempts=dict(zip(sides, attempts, strict=True)),
                    success_fraction=dict(zip(sides, fractions, strict=True)),
                    yaw_weight=directional_yaw_weight(before))


class PushSchedule:
    """World-frame horizontal force at the rider COM, held for whole policy steps."""

    def __init__(self, count, device, seed):
        self.count = count
        self.device = device
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.next_step = torch.zeros(count, device=device, dtype=torch.long)
        self.end_step = torch.zeros_like(self.next_step)
        self.force = torch.zeros((count, 2), device=device)

    def reset(self, mask):
        delay = torch.randint(100, 201, (self.count,), device=self.device, generator=self.rng)
        self.next_step.copy_(torch.where(mask, delay, self.next_step))
        self.end_step.masked_fill_(mask, 0)
        self.force.masked_fill_(mask[:, None], 0.)

    def step(self, steps):
        start = steps == self.next_step
        delay = torch.randint(100, 201, (self.count,), device=self.device, generator=self.rng)
        duration = torch.randint(5, 11, (self.count,), device=self.device, generator=self.rng)
        draws = torch.rand((2, self.count), device=self.device, generator=self.rng)
        magnitude, angle = 30. + 30. * draws[0], 2 * torch.pi * draws[1]
        force = magnitude[:, None] * torch.stack((angle.cos(), angle.sin()), dim=1)
        self.next_step.copy_(torch.where(start, steps + delay, self.next_step))
        self.end_step.copy_(torch.where(start, steps + duration, self.end_step))
        self.force.copy_(torch.where(start[:, None], force, self.force))
        return torch.where((steps < self.end_step)[:, None], self.force, 0.), start


def phase_summary(moments):
    events = {}
    for kind, group in zip(("liftoff", "touchdown"), moments.reshape(2, 2, 3), strict=True):
        events[kind] = {}
        for side, (count, sine, cosine) in zip(("left", "right"), group, strict=True):
            events[kind][side] = dict(
                count=int(count), mean_phase_cycles=float(np.arctan2(sine, cosine) / (2 * np.pi) % 1)
                if count and np.hypot(sine, cosine) > 1e-6 else None)
    return events


class IterationMetrics:
    """Accumulate policy steps and completed episodes without synchronizing the device per step."""

    def __init__(self, device, *, m3=False, m4=False, step_through=False):
        self.reward_names = (*REWARD_TERMS, "mid_swing_clearance") if m3 else REWARD_TERMS
        if m4:
            self.reward_names += ("heading_tracking",)
        if step_through:
            self.reward_names += ("step_through", "stance_width", "torso_lean", "straight_hold")
        self.termination_names = (*TERMINATIONS, "floor_end") if m3 else TERMINATIONS
        self.reward = torch.zeros(len(self.reward_names), device=device)
        self.counts = torch.zeros(len(self.termination_names), dtype=torch.long, device=device)
        self.fall_reasons = torch.arange(1, len(TERMINATIONS), device=device)
        self.episode_steps = torch.zeros((), dtype=torch.long, device=device)
        self.nonfinite = torch.zeros((), dtype=torch.long, device=device)
        self.steps = 0

    def add(self, terms, cause, timeout, episode_steps, floor_end=None):
        self.steps += len(cause)
        finite = torch.isfinite(terms).all(dim=1) & torch.isfinite(terms.sum(dim=1))
        self.nonfinite += (~finite).sum()
        self.reward += torch.where(finite[:, None], terms, 0.).sum(dim=0)
        done = timeout | (cause != 0)
        if floor_end is not None:
            done |= floor_end
            self.counts[-1] += floor_end.sum()
        self.episode_steps += (episode_steps * done).sum()
        self.counts[0] += timeout.sum()
        self.counts[1:len(TERMINATIONS)] += (cause[:, None] == self.fall_reasons).sum(dim=0)

    def report(self, elapsed, phases):
        counts = self.counts.tolist()
        bad = int(self.nonfinite)
        return dict(
            env_steps=self.steps, env_steps_per_s=self.steps / elapsed,
            mean_episode_length_s=float(self.episode_steps) * POLICY_DT / sum(counts) if sum(counts) else None,
            termination_counts=dict(zip(self.termination_names, counts, strict=True)),
            mean_reward_terms={
                k: v / (self.steps - bad) if self.steps > bad else None
                for k, v in zip(self.reward_names, self.reward.tolist(), strict=True)},
            nonfinite_rewards=bad, clock_period_s=PERIOD_S, phases=phase_summary(phases))


class Observation:
    def __init__(self, rig, device):
        self.rig = rig
        self.qadr = torch.as_tensor(rig.qadr, dtype=torch.long, device=device)
        self.dadr = torch.as_tensor(rig.dadr, dtype=torch.long, device=device)
        self.tip_ids = torch.as_tensor(rig.tips, dtype=torch.long, device=device)
        self.neutral = torch.as_tensor(rig.q0[rig.qadr], dtype=torch.float32, device=device)
        self.tip_floor = torch.as_tensor(rig.radii + rig.floor_z, dtype=torch.float32, device=device)

    def __call__(self, qpos, qvel, xpos, xmat, geom, last_action, steps, command, yaw_command=None, *,
                 heading_feedback=False, target_heading=None, rate=None):
        r = self.rig
        rotation = xmat[:, r.rider]
        # Free-joint translation is world-frame and angular velocity is body-frame.
        base = qvel[:, r.base_dof:r.base_dof + 6]
        body_velocity = (rotation.transpose(-1, -2) @ base[:, :3, None]).squeeze(-1)
        phase = 2 * torch.pi * clock(steps)
        tips = geom.index_select(1, self.tip_ids)
        tip_x = tips[..., 0] - xpos[:, r.rider, 0:1]
        if HEADING_FRAME:
            forward = torch.nn.functional.normalize(rotation[:, :2, 0], dim=-1)
            tip_x = ((tips[..., :2] - xpos[:, r.rider, None, :2]) * forward[:, None, :]).sum(dim=-1)
        features = (
            -rotation[:, 2, :], base[:, 3:], body_velocity, qpos.index_select(1, self.qadr) - self.neutral,
            qvel.index_select(1, self.dadr), last_action, phase.sin(), phase.cos(),
            tips[..., 2] - self.tip_floor, tip_x,
            command[:, None],
        )
        if rate is not None:
            features += (rate[:, None],)
        if yaw_command is not None:
            features += (yaw_command[:, None],)
        if heading_feedback:
            features += (heading_error_features(rotation, steps, yaw_command, target_heading),)
        policy = torch.cat(features, dim=1)
        return TensorDict({"policy": policy}, batch_size=[qpos.shape[0]])


@wp.kernel
def floor_contacts(nacon: wp.array[int], pairs: wp.array[wp.vec2i], worlds: wp.array[int],
                   address: wp.array2d[int], force: wp.array[wp.spatial_vector],
                   floor: int, left: int, right: int,
                   loads: wp.array2d[float], body_hit: wp.array[int]):
    c = wp.tid()
    if c < nacon[0] and address[c, 0] >= 0:
        pair = pairs[c]
        if pair[0] == floor or pair[1] == floor:
            other = pair[1] if pair[0] == floor else pair[0]
            w = worlds[c]
            normal = force[c][0]
            if other == left:
                wp.atomic_add(loads, w, 0, normal)
            elif other == right:
                wp.atomic_add(loads, w, 1, normal)
            elif normal > 0.0:
                wp.atomic_max(body_hit, w, 1)


@wp.kernel
def detect_fall(xpos: wp.array2d[wp.vec3], xmat: wp.array2d[wp.mat33], loads: wp.array2d[float],
                hit: wp.array[int], overflow: wp.array[int], rider: int, left: int, right: int,
                minimum_height: float, tilt_cos: float, back_angle: float, hold_angle: float,
                hold_steps: int, contact_n: float, heading_relative: bool, travel: wp.array[float],
                dwell: wp.array2d[int], cause: wp.array[int]):
    w = wp.tid()
    reason = int(0)
    for side in range(2):
        pole = left if side == 0 else right
        rotation = xmat[w, pole]
        forward = rotation[0, 2]
        if heading_relative:
            rider_rot = xmat[w, rider]
            fx, fy = rider_rot[0, 0], rider_rot[1, 0]
            forward = (fx * forward + fy * rotation[1, 2]) / wp.sqrt(wp.max(fx * fx + fy * fy, 1e-6))
        lean = wp.atan2(-forward, rotation[2, 2]) * travel[w]
        grounded = loads[w, side] >= contact_n
        dwell[w, side] = dwell[w, side] + 1 if grounded and lean > hold_angle else 0
        if grounded and lean > back_angle:
            reason = 4
        elif dwell[w, side] > hold_steps and reason == 0:
            reason = 5
    if xmat[w, rider][2, 2] < tilt_cos:
        reason = 1
    elif xpos[w, rider][2] < minimum_height:
        reason = 2
    elif hit[w] != 0:
        reason = 3
    if overflow[w] != 0:
        reason = 6
    if cause[w] == 0:
        cause[w] = reason


@wp.kernel
def record_rider_step(xpos: wp.array2d[wp.vec3], xmat: wp.array2d[wp.mat33],
                      qvel: wp.array2d[float], cause: wp.array[int],
                      rider: int, base: int, step: int, trace: wp.array3d[float]):
    w = wp.tid()
    xy = xpos[w, rider]
    rotation = xmat[w, rider]
    fx, fy = rotation[0, 0], rotation[1, 0]
    norm_sq = fx * fx + fy * fy
    # Same projected motion as heading_motion, at the step that reported the fall.
    trace[step, w, 0] = xy[0]
    trace[step, w, 1] = xy[1]
    trace[step, w, 2] = (fx * qvel[w, base] + fy * qvel[w, base + 1]) / wp.max(wp.sqrt(norm_sq), 1e-12)
    trace[step, w, 3] = (rotation[2, 1] * qvel[w, base + 4] + rotation[2, 2] * qvel[w, base + 5]) / wp.max(norm_sq, 1e-6)
    trace[step, w, 4] = float(cause[w])


@wp.kernel
def record_phases(times: wp.array[float], xpos: wp.array2d[wp.vec3], loads: wp.array2d[float],
                  cause: wp.array[int], left: int, right: int, floor: float, left_r: float,
                  right_r: float, dt: float, period: float, contact_n: float, clearance_m: float,
                  state: wp.array2d[int], moments: wp.array3d[float]):
    w, side = wp.tid()
    if cause[w] != 0:
        return
    tip = left if side == 0 else right
    radius = left_r if side == 0 else right_r
    height = xpos[w, tip][2] - floor - radius
    grounded = loads[w, side] >= contact_n
    event = int(-1)
    if grounded:
        if state[w, side] == 2:
            event = 2 + side
        state[w, side] = 1
    elif state[w, side] == 1 and height >= clearance_m:
        state[w, side] = 2
        event = side
    if event >= 0:
        angle = 6.283185307179586 * ((times[w] - dt) / period + float(side) * .5)
        moments[w, event, 0] += 1.0
        moments[w, event, 1] += wp.sin(angle)
        moments[w, event, 2] += wp.cos(angle)


@wp.kernel
def record_qpos_step(qpos: wp.array2d[float], step: int, trace: wp.array3d[float]):
    world, coordinate = wp.tid()
    trace[step, world, coordinate] = qpos[world, coordinate]


@wp.kernel
def wrap_tunnel_step(qpos: wp.array2d[float], cause: wp.array[int], base: int,
                     edge: float, south: float, north: float, wraps: wp.array2d[float]):
    world = wp.tid()
    x, y = qpos[world, base], qpos[world, base + 1]
    if cause[world] == 0 and y > south and y <= north:
        if x < -edge or x > edge:
            shift = 2.0 * edge if x < -edge else -2.0 * edge
            qpos[world, base] = x + shift
            wraps[world, 0] += shift
            wraps[world, 1] += 1.0


class ClockEnv(VecEnv):
    """Batched Warp physics with torch observations, rewards and masked resets."""

    def __init__(self, num_envs, device, seed=0, log_iterations=False, *, m3=False, m4=False, m4b=False, m4c=False,
                 step_through=False, trace_physics=False, trace_qpos=0, tunnel=None, model_path=None):
        # Keep generated kernels in this workspace by default.
        wp.config.kernel_cache_dir = os.environ.get("WARP_CACHE_PATH", str(HERE / "runs" / ".warp-cache"))
        wp.init()
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.wp_device = wp.get_device(str(self.device))
        self.num_envs = num_envs
        self.m4c = m4c
        self.step_through = step_through
        self.m4b = m4b = m4b or m4c
        m4 = m4 or m4b
        self.m3 = m3 = m3 or m4
        self.m4 = m4
        self.rig = r = Rig(model_path)
        self.tunnel = tunnel
        self.base_qpos = int(r.model.joint("rider_base").qposadr[0]) if tunnel is not None else None
        self.observe = Observation(r, self.device)
        self.pole_ids = torch.as_tensor(r.poles, device=self.device)
        self.root_ids = torch.as_tensor(r.model.body_rootid[r.poles], dtype=torch.long, device=self.device)
        self.num_actions = r.model.nu + (M4B_PLACEMENT_ACTIONS if m4b else 0) + int(m4c) + int(RHYTHM and m4c)
        self.rhythm = RHYTHM and m4c
        self.clock_steps = torch.zeros(num_envs, device=device)
        self.rate = torch.ones(num_envs, device=device)
        self.rhythm_action_stats = torch.zeros(3, device=device)   # saturated, sum of action, count
        self.since_command = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.last_rhythm_action = torch.zeros(num_envs, device=device)
        self.speed_cap = SpeedCap(device) if SPEED_AUTO and m3 else None
        self.rate_stats = torch.zeros(3, 4, device=device)   # by command band (<0.3, <0.5, <0.7, faster): sum rate, sum rate^2, count, sum cmd
        self.max_episode_length = M3_EPISODE_STEPS if m3 else EPISODE_STEPS
        self.cfg = dict(period_s=PERIOD_S, swing_ratio=SWING_RATIO, action_scale=ACTION_SCALE,
                        policy_dt=POLICY_DT, episode_s=10)
        if m3:
            self.cfg.update(episode_s=20, start_x=M3_START_X, floor_end_x=M3_EDGE_X,
                            command_mps=(.2, .6), push_n=(30, 60), push_s=(.1, .2),
                            push_interval_s=(2, 4), mid_swing_clearance_m=M3_CLEARANCE_M)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.yaw_command = None
        if m4c:
            self.curriculum = DirectionalTurnCurriculum(num_envs, self.device)
            if os.environ.get("YAW_LEVELS"):
                # Start the turn curriculum at given levels (right, left), e.g. "4,4" for +-0.3 rad/s.
                self.curriculum.set_levels([int(x) for x in os.environ["YAW_LEVELS"].split(",")])
        else:
            self.curriculum = TurnCurriculum(num_envs, self.device) if m4b else None
        if m4:
            self.cfg.update(yaw_rate_rad_s=(-M4_MAX_YAW_RATE, M4_MAX_YAW_RATE),
                            straight_fraction=M4_STRAIGHT_FRACTION, clearance_weight=M4_CLEARANCE_WEIGHT)
            self.yaw_rng = torch.Generator(device=self.device).manual_seed(seed + 2)
            self.yaw_command = torch.zeros(num_envs, device=self.device)
            self.floor_xy = self.tensor(r.floor_xy)
            self.floor_limits = self.tensor(r.floor_half_size)
        if m4b:
            self.hip_pitch = torch.as_tensor(r.hip_pitch, device=self.device)
            self.hip_yaw = torch.as_tensor(r.hip_yaw, device=self.device)
            self.cfg.update(yaw_curriculum_rad_s=M4B_YAW_LEVELS, clearance_weight=M4B_CLEARANCE_WEIGHT,
                            pitch_offset_rad=M4B_PITCH_LIMIT, left_turn_hip_yaw_rad=M4B_HIP_YAW_LIMIT)
        if m4c:
            self.cfg.update(hip_turn_limits_rad=M4C_HIP_TURN_LIMITS, heading_feedback=True,
                            independent_turn_curriculum=True, initial_yaw_weight=M4C_YAW_WEIGHT)
        self.pushes = PushSchedule(num_envs, self.device, seed + 1) if m3 else None
        self.last_action = torch.zeros((num_envs, r.model.nu), device=self.device)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.command = torch.zeros(num_envs, device=self.device)
        self.travel = torch.ones(num_envs, device=self.device)
        self.target_heading = torch.zeros(num_envs, device=self.device)
        self.travel_wp = wp.from_torch(self.travel)
        if step_through:
            self.cfg.update(step_through_target_m=STEP_THROUGH_TARGET_M, step_through_weight=STEP_THROUGH_WEIGHT)
        self.metrics = IterationMetrics(self.device, m3=m3, m4=m4, step_through=step_through) if log_iterations else None
        self.ctrl0 = self.tensor(r.ctrl0)
        self.ctrl_lo, self.ctrl_hi = self.tensor(r.model.actuator_ctrlrange.T)
        with self.scope():
            self.model = mjw.put_model(r.model)
            self.data = mjw.put_data(r.model, r.mounted_data(), nworld=num_envs, nconmax=64, njmax=256)
            n = self.data.naconmax
            self.contact_ids = wp.from_torch(torch.arange(n, dtype=torch.int32, device=self.device))
            self.contact_forces = wp.zeros(n, dtype=wp.spatial_vector)
            self.loads = wp.zeros((num_envs, 2), dtype=float)
            self.body_hit = wp.zeros(num_envs, dtype=int)
            self.dwell = wp.zeros((num_envs, 2), dtype=int)
            self.cause = wp.zeros(num_envs, dtype=int)
            self.contact_state = wp.zeros((num_envs, 2), dtype=int)
            self.phase_moments = wp.zeros((num_envs, 4, 3), dtype=float)
            self.rider_trace = wp.empty((DECIMATION, num_envs, 5), dtype=float) if trace_physics else None
            self.qpos_trace = (wp.empty((DECIMATION, trace_qpos, r.model.nq), dtype=float)
                               if trace_qpos else None)
            self.tunnel_wraps = wp.zeros((num_envs, 2), dtype=float) if tunnel is not None else None
            self.graph = None
            mask = torch.ones(num_envs, dtype=torch.bool, device=self.device)
            initial = r.reset_sample(self.generator, num_envs, self.device, m3=m3)
            self.reset(mask, sample=initial)
            if self.wp_device.is_cuda:
                # Compile/load the same kernels before capturing them.
                self.physics()
                self.reset(mask, sample=initial)
                self.phase_moments.zero_()
                # Capture on Warp's own stream: torch's default (legacy) stream cannot be captured.
                torch.cuda.synchronize(self.device)
                self.capture_stream = wp.Stream(self.wp_device)
                with wp.ScopedStream(self.capture_stream), wp.ScopedCapture() as capture:
                    self.physics()
                wp.synchronize_device(self.wp_device)
                self.graph = capture.graph

    @contextmanager
    def scope(self):
        with wp.ScopedDevice(self.wp_device):
            if self.wp_device.is_cuda:
                with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.device))):
                    yield
            else:
                yield

    def tensor(self, value):
        return torch.as_tensor(value, dtype=torch.float32, device=self.device)

    def reset(self, mask, noisy=True, sample=None):
        r, d = self.rig, self.data
        q, v, command = (r.reset_sample(self.generator, self.num_envs, self.device, noisy, m3=self.m3)
                         if sample is None else sample)
        start = torch.zeros(self.num_envs, device=self.device)
        if RANDOM_HEADING and sample is None:
            start = (2 * torch.rand(self.num_envs, device=self.device, generator=self.generator) - 1) * torch.pi
            base = r.model.joint("rider_base").qposadr[0]
            c, s_ = (start / 2).cos(), (start / 2).sin()
            # Pre-multiply the mounted base orientation (pitched a few degrees) by a yaw about world z.
            w0, x0, y0, z0 = (q[:, base + i].clone() for i in range(3, 7))
            q[:, base + 3], q[:, base + 4] = c * w0 - s_ * z0, c * x0 - s_ * y0
            q[:, base + 5], q[:, base + 6] = c * y0 + s_ * x0, c * z0 + s_ * w0
        self.target_heading.copy_(torch.where(mask, start, self.target_heading))
        col = mask[:, None]
        with self.scope():
            mjw.reset_data(self.model, d, wp.from_torch(mask))
            for array, values in ((d.qpos, q), (d.qvel, v), (d.ctrl, self.ctrl0)):
                target = wp.to_torch(array)
                target.copy_(torch.where(col, values, target))
            wp.to_torch(self.dwell).masked_fill_(col, 0)
            wp.to_torch(self.cause).masked_fill_(mask, 0)
            wp.to_torch(self.contact_state).masked_fill_(col, 0)
            mjw.kinematics(self.model, d)
        self.last_action.masked_fill_(col, 0)
        self.episode_length_buf.masked_fill_(mask, 0)
        self.clock_steps.masked_fill_(mask, 0.)
        self.rate.copy_(torch.where(mask, rhythm_rate(torch.zeros_like(command), command) if self.rhythm
                                    else torch.ones_like(command), self.rate))
        self.since_command.masked_fill_(mask, 0)
        self.last_rhythm_action.masked_fill_(mask, 0.)
        self.command.copy_(torch.where(mask, command, self.command))
        if self.m4:
            self.yaw_command.copy_(torch.where(mask, self.sample_yaw(mask), self.yaw_command))
        if self.pushes is not None:
            self.pushes.reset(mask)

    def sample_yaw(self, mask=None):
        """Turn commands as in training; with a mask the turn curriculum also records these as new episodes."""
        if True:
            yaw, straight = torch.rand((2, self.num_envs), device=self.device, generator=self.yaw_rng)
            yaw = 2 * yaw - 1.
            if self.m4b:
                yaw = torch.where(yaw < 0., .5 * yaw - .5, .5 * yaw + .5)
                if self.m4c:
                    if mask is not None:
                        self.curriculum.reset(mask, yaw)
                    yaw *= self.curriculum.limits[(yaw >= 0.).long()]
                else:
                    yaw *= self.curriculum.limit
                    if mask is not None:
                        self.curriculum.reset(mask)
            else:
                yaw *= M4_MAX_YAW_RATE
            return torch.where(straight < M4_STRAIGHT_FRACTION, 0., yaw)

    def contacts(self):
        d, r = self.data, self.rig
        self.loads.zero_()
        self.body_hit.zero_()
        mjw.contact_force(self.model, d, self.contact_ids, False, self.contact_forces)
        wp.launch(floor_contacts, d.naconmax, inputs=[
            d.nacon, d.contact.geom, d.contact.worldid, d.contact.efc_address,
            self.contact_forces, r.floor, *r.tips, self.loads, self.body_hit,
        ])

    def physics(self):
        d, r = self.data, self.rig
        self.cause.zero_()
        for step in range(DECIMATION):
            if self.qpos_trace is not None:
                wp.launch(record_qpos_step, self.qpos_trace.shape[1:], inputs=[d.qpos, step, self.qpos_trace])
            mjw.step(self.model, d)
            # Cached contacts and pose describe the start of this physics step.
            self.contacts()
            wp.launch(detect_fall, self.num_envs, inputs=[
                d.xpos, d.xmat, self.loads, self.body_hit, d.overflow, r.rider, *r.poles,
                r.minimum_height, TILT_COS, BACK_ANGLE, BACK_HOLD_ANGLE, HOLD_STEPS,
                CONTACT_N, self.m4, self.travel_wp, self.dwell, self.cause,
            ])
            if self.rider_trace is not None:
                wp.launch(record_rider_step, self.num_envs, inputs=[
                    d.xpos, d.xmat, d.qvel, self.cause, r.rider, r.base_dof, step, self.rider_trace,
                ])
            if self.tunnel is not None:
                wp.launch(wrap_tunnel_step, self.num_envs, inputs=[
                    d.qpos, self.cause, self.base_qpos, *self.tunnel, self.tunnel_wraps,
                ])
            if self.metrics is not None:
                wp.launch(record_phases, (self.num_envs, 2), inputs=[
                    d.time, d.geom_xpos, self.loads, self.cause, *r.tips, r.floor_z, *r.radii,
                    DT, PERIOD_S, CONTACT_N, LIFTOFF_CLEARANCE_M, self.contact_state, self.phase_moments,
                ])
        mjw.forward(self.model, d)
        self.contacts()

    def get_observations(self):
        d = self.data
        return self.observe(*(wp.to_torch(a) for a in (d.qpos, d.qvel, d.xpos, d.xmat, d.geom_xpos)),
                            self.last_action, self.phase_steps(), self.command, self.yaw_command,
                            heading_feedback=self.m4c, target_heading=self.target_heading if self.m4 else None,
                            rate=self.rate if self.rhythm else None)

    def phase_steps(self):
        """Steps of the gait clock: real policy steps, or with an own rhythm the clock's own (faster/slower) count."""
        return self.clock_steps if self.rhythm else self.episode_length_buf

    def rewards(self, action, cause):
        d, r = self.data, self.rig
        v = wp.to_torch(d.qvel)
        xpos = wp.to_torch(d.xpos)
        rotation = wp.to_torch(d.xmat)
        load = wp.to_torch(self.loads) / r.weight
        spatial = wp.to_torch(d.cvel).index_select(1, self.pole_ids)
        tip_pos = wp.to_torch(d.geom_xpos).index_select(1, self.observe.tip_ids)
        offset = tip_pos - wp.to_torch(d.subtree_com).index_select(1, self.root_ids)
        tip_v = spatial[..., 3:] + torch.linalg.cross(spatial[..., :3], offset)
        torque = wp.to_torch(d.actuator_force)
        joint_v = v.index_select(1, self.observe.dadr)
        speed, yaw_rate, heading_cos = v[:, r.base_dof], None, None
        if self.m4:
            reference = torch.stack((self.target_heading.cos(), self.target_heading.sin()), dim=-1)
            speed, yaw_rate, heading_cos = heading_motion(rotation[:, r.rider], v[:, r.base_dof:r.base_dof + 6],
                                                          reference)
        if self.m4b:
            yaw_rate = self.curriculum.measure(yaw_rate)
        self.last_speed, self.last_yaw_rate = speed, yaw_rate
        terms = reward_terms(self.phase_steps(), self.command, speed, load,
                            tip_v[..., :2], rotation[:, r.rider, 2, 2],
                            xpos[:, r.rider, 2] - r.floor_z - r.height, torque, joint_v,
                            action - self.last_action, (cause == 0).float(),
                            clearance=tip_pos[..., 2] - self.observe.tip_floor if self.m3 else None,
                            yaw_rate=yaw_rate, yaw_command=self.yaw_command, heading_cos=heading_cos, m4b=self.m4b,
                            yaw_weight=directional_yaw_weight(self.curriculum.levels) if self.m4c else None,
                            rate=self.rate if self.rhythm else None)
        if self.step_through:
            extra = step_through_term(self.phase_steps(), tip_pos[..., :2], rotation[:, r.rider, :2, 0],
                                      (cause == 0).float(), self.command)
            if self.rhythm:
                extra = extra * self.rate
            narrow = stance_width_term(tip_pos[..., :2], rotation[:, r.rider, :2, 0], (cause == 0).float())
            lean = torso_lean_term(rotation[:, r.rider], (cause == 0).float())
            hold = torch.zeros_like(extra)
            if self.m4:
                # Going straight means holding the heading: penalise any turning when the turn command is zero.
                straight = (self.yaw_command == 0.).float()
                hold = -POLICY_DT * STRAIGHT_HOLD_WEIGHT * (yaw_rate / .05).square().clamp(max=9.) * straight * (cause == 0).float()
                if HEADING_HOLD_WEIGHT > 0. and heading_cos is not None:
                    drift = (2. * (1. - heading_cos.clamp(-1., 1.))).clamp_min(0.).sqrt()
                    hold = hold - POLICY_DT * HEADING_HOLD_WEIGHT * (drift / .05).square().clamp(max=9.) * straight * (cause == 0).float()
            terms = torch.cat((terms, extra[:, None], narrow[:, None], lean[:, None], hold[:, None]), dim=1)
        return terms

    def iteration_report(self, elapsed):
        phases = wp.to_torch(self.phase_moments).sum(dim=0).cpu().numpy()
        row = self.metrics.report(elapsed, phases)
        if self.m4b:
            row["yaw_curriculum"] = self.curriculum.report()
        if self.speed_cap is not None:
            self.speed_cap.maybe_update()
            row["speed_cap"] = self.speed_cap.report()
        if self.rhythm:
            n = self.rate_stats[2].clamp_min(1)
            row["rhythm"] = {k: dict(cycle_s=round(PERIOD_S / float(self.rate_stats[0, j] / n[j]), 3),
                                     command_mps=round(float(self.rate_stats[1, j] / n[j]), 3),
                                     share=round(float(n[j] / n.sum()), 3))
                             for j, k in enumerate(("<0.3", "0.3-0.5", "0.5-0.7", ">0.7")) if self.rate_stats[2, j] > 0}
            sat, total, n_act = self.rhythm_action_stats.tolist()
            row["rhythm_action"] = dict(mean=round(total / max(n_act, 1), 3), saturated=round(sat / max(n_act, 1), 3))
            self.rhythm_action_stats.zero_()
            self.rate_stats.zero_()
        self.metrics = IterationMetrics(self.device, m3=self.m3, m4=self.m4, step_through=self.step_through)
        with self.scope():
            self.phase_moments.zero_()
        return row

    def step(self, actions, *, auto_reset=True):
        action = actions[:, :self.rig.model.nu].clamp(-1, 1)
        targets = self.ctrl0 + ACTION_SCALE * action
        if self.m4b:
            end = self.rig.model.nu + M4B_PLACEMENT_ACTIONS
            pitch, hip_yaw = placement_offsets(self.phase_steps(), self.yaw_command,
                                               actions[:, self.rig.model.nu:end].clamp(-1, 1))
            if self.m4c:
                length, turn = walking_turn_offsets(self.phase_steps(), self.yaw_command,
                                                    wp.to_torch(self.loads) / self.rig.weight,
                                                    actions[:, end].clamp(-1, 1))
                pitch += length
                hip_yaw += turn
            targets[:, self.hip_pitch] += pitch
            targets[:, self.hip_yaw] += hip_yaw
        wp.to_torch(self.data.ctrl).copy_(targets.clamp(self.ctrl_lo, self.ctrl_hi))
        if self.pushes is not None:
            push, _ = self.pushes.step(self.episode_length_buf)
            wp.to_torch(self.data.xfrc_applied)[:, self.rig.rider, :2].copy_(push)
        # The "planted pole leaning back" rule is for forward walking and standing; the mounted poles already lean
        # forward a few degrees, so mirroring it for backward walking would end runs at once. Walking backward it is
        # off (0); torso tilt, pelvis height and body contact still end a real fall. (Set outside the captured graph.)
        self.travel.copy_(torch.where(self.command < -STOP_EPS, 0., 1.))
        with self.scope():
            if self.graph is None:
                self.physics()
            else:
                wp.capture_launch(self.graph)
        self.episode_length_buf += 1
        self.since_command += 1
        if self.rhythm:
            target = rhythm_rate(actions[:, self.num_actions - 1], self.command)
            self.rhythm_action_stats += torch.stack(((actions[:, self.num_actions - 1].abs() > .95).float().sum(),
                                                     actions[:, self.num_actions - 1].sum(),
                                                     torch.tensor(float(self.num_envs), device=self.device)))
            self.rate += (target - self.rate) * min(1., POLICY_DT / RHYTHM_TAU_S)
            self.clock_steps += self.rate
        if self.m4:
            self.target_heading += self.yaw_command * POLICY_DT
        cause = wp.to_torch(self.cause).clone()
        valid = (torch.isfinite(wp.to_torch(self.data.qpos)).all(dim=1)
                 & torch.isfinite(wp.to_torch(self.data.qvel)).all(dim=1))
        cause.masked_fill_(~valid, 6)
        terms = self.rewards(action, cause)
        rewards = torch.nan_to_num(terms.sum(dim=1), nan=0., posinf=0., neginf=0.)
        if self.rhythm:
            a_r = actions[:, self.num_actions - 1].clamp(-1, 1)
            rewards = rewards - POLICY_DT * RHYTHM_ACTION_RATE * (a_r - self.last_rhythm_action).square() * (cause == 0)
            self.last_rhythm_action.copy_(a_r)
        timeout = (self.episode_length_buf >= self.max_episode_length) & (cause == 0)
        done = timeout | (cause != 0)
        floor_end = None
        if self.m3:
            xy = wp.to_torch(self.data.xpos)[:, self.rig.rider, :2]
            if self.m4:
                tips = wp.to_torch(self.data.geom_xpos).index_select(1, self.observe.tip_ids)
                edge = ((xy - self.floor_xy).abs() > self.floor_limits - .2).any(dim=-1)
                edge |= ((tips[..., :2] - self.floor_xy).abs() > self.floor_limits).any(dim=(1, 2))
            else:
                edge = xy[:, 0] > M3_EDGE_X
            if self.rig.walled and WALL_END_M > 0 and self.m4:
                # Arena: end the run (like the floor's edge) before the rider reaches a wall, so fast straight runs
                # aren't spent standing against it.
                edge = ((xy - self.floor_xy).abs() > self.floor_limits - WALL_END_M).any(dim=-1)
                floor_end = edge & (cause == 0)
            else:
                floor_end = edge & (cause == 0) & (not self.rig.walled)
            timeout &= ~floor_end
            done |= floor_end
        if self.metrics is not None:
            self.metrics.add(terms, cause, timeout, self.episode_length_buf, floor_end)
        if self.speed_cap is not None:
            self.speed_cap.add(self.command, self.last_speed, cause != 0, cause == 0, self.last_yaw_rate,
                               self.yaw_command, settled=self.since_command > round(1. / POLICY_DT))
        if self.rhythm:
            band = torch.bucketize(self.command, torch.tensor([.3, .5, .7], device=self.device))
            live = ((cause == 0) & (self.command > STOP_EPS)).float()
            for j, v in enumerate((self.rate, self.command, torch.ones_like(self.rate))):
                self.rate_stats[j].index_add_(0, band, v * live)
        yaw_change = None
        if YAW_CHANGE_S > 0 and self.m4:
            yaw_change = (torch.rand(self.num_envs, device=self.device, generator=self.generator)
                          < POLICY_DT / YAW_CHANGE_S) & ~done
        if self.m4b:
            ended = done if yaw_change is None else done | yaw_change
            self.curriculum.finish(self.episode_length_buf, self.yaw_command, ended, cause)
        if SPEED_CHANGE_S > 0 and self.m3:
            change = torch.rand(self.num_envs, device=self.device, generator=self.generator) < POLICY_DT / SPEED_CHANGE_S
            fresh = sample_speed(torch.rand(self.num_envs, device=self.device, generator=self.generator),
                                 torch.rand(self.num_envs, device=self.device, generator=self.generator))
            self.command.copy_(torch.where(change & ~done, fresh, self.command))
            self.since_command.masked_fill_(change & ~done, 0)
        if yaw_change is not None:
            # A mask makes the curriculum start a new attempt for the changed envs.
            self.yaw_command.copy_(torch.where(yaw_change, self.sample_yaw(yaw_change if self.m4b else None),
                                               self.yaw_command))
        self.last_action.copy_(action)
        if auto_reset:
            self.reset(done)
        extras = {
            "time_outs": timeout, "fall_cause": cause,
            "reward_terms": terms,
            "log": {"/falls": (cause != 0).float(), "/timeout": timeout.float()},
        }
        if floor_end is not None:
            extras["floor_end"] = floor_end
            extras["log"]["/floor_end"] = floor_end.float()
        return self.get_observations(), rewards, done, extras
