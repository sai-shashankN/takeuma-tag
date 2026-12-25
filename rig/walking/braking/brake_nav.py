"""Train the frozen-walker chaser with step or cycle catches and optional runner history."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
WALKING = HERE.parent
RIG = WALKING.parent
DEFAULT_CHECKPOINT = WALKING / "rl-clock/runs/m5e-arena64/updates_11911.pt"
DEFAULT_INIT = WALKING / "tag/runs/chase6/navigator.pt"
DEFAULT_MODEL = RIG / "takeuma_v4.2-arena.xml"
RUNS = HERE / "runs"

for key, value in {
    "TAKEUMA_MODEL": str(DEFAULT_MODEL),
    "WARP_CACHE_PATH": str(HERE / ".warp-cache"),
    "STEP_THROUGH_WEIGHT": "3.0", "TORSO_LEAN_WEIGHT": "0.5", "STANCE_WIDTH_WEIGHT": "0.5",
    "STRAIGHT_HOLD_WEIGHT": "0.5", "HEADING_HOLD_WEIGHT": "1.0", "HEADING_FRAME": "1",
    "HIP_TURN_RIGHT": "0.36", "RHYTHM": "1", "RANDOM_HEADING": "1",
}.items():
    os.environ.setdefault(key, value)
os.environ.update(YAW_CHANGE_S="0", SPEED_CHANGE_S="0")
sys.path[:0] = [str(WALKING / "tag"), str(WALKING / "rl-clock"), str(RIG), str(WALKING / "v4")]

import mujoco_warp as mjw
import torch
from torch import nn
import warp as wp

from nav_train import (ARENA_HALF, ActorCritic, CYCLE_S, EPISODE_CYCLES, GOAL_RADIUS, OBS_DIM as LEGACY_DIM,
                       RUNNER_MIX, RUNNER_TURN, SAFE_HALF, SPEED_STEP, TURN_STEP, TURN_STEP_FAST,
                       TURN_LIMIT, obs_from)
from rsl_rl.utils import resolve_class

SPEED_RANGE = (-0.3, 1.45)
RUNNER_SPEED = (0.3, 1.2)
HISTORY = 3
HISTORY_DIM = LEGACY_DIM + HISTORY * 4
WALL_OBS_DIM = HISTORY_DIM + 4
RUNNER_HISTORY_DIM = 5
OBS_DIM = WALL_OBS_DIM + RUNNER_HISTORY_DIM
DEFAULT_CATCH_RADIUS = 0.5
DEFAULT_CATCH_CHECK = "step"
RUNNER_OBS = ("none", "history")
TILT_OBS = ("none", "critic", "both")
TILT_DIM = 2
STRAIGHT_TURN = 0.1
STRAIGHT_BEARING = 0.2


def run_path(name):
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Run name must be a single directory name")
    return RUNS / name


def runner_speed(value):
    try:
        lo, hi = map(float, value.split(","))
        if 0 <= lo <= hi < math.inf:
            return lo, hi
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected finite speeds 0 <= lo <= hi as lo,hi")


def catch_radius(value):
    radius = float(value)
    if not 0. < radius < math.inf:
        raise argparse.ArgumentTypeError("expected a finite, positive catch radius")
    return radius


def add_world_args(parser, *, runner_obs="history", seed=0):
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=seed)
    parser.add_argument("--runner-speed", type=runner_speed, default=RUNNER_SPEED)
    parser.add_argument("--catch-radius", type=catch_radius, default=DEFAULT_CATCH_RADIUS)
    parser.add_argument("--catch-check", choices=("cycle", "step"), default=DEFAULT_CATCH_CHECK)
    parser.add_argument("--runner-obs", choices=RUNNER_OBS, default=runner_obs)


def wrap(angle):
    return torch.atan2(angle.sin(), angle.cos())


def wall_clearance(xy, half):
    return (half - xy.abs().amax(dim=-1)).clamp_min(0.)


def wall_rays(pose, half=ARENA_HALF):
    """Distances to the first wall in forward, left, back, right order."""
    x, y, heading = pose.unbind(dim=-1)
    c, s = heading.cos(), heading.sin()
    directions = torch.stack([c, s, -s, c, -c, -s, s, -c], dim=-1).unflatten(-1, (4, 2))
    xy = torch.stack([x, y], dim=-1).unsqueeze(-2)
    distance = (half - directions.sign() * xy) / directions.abs()
    return distance.masked_fill(directions == 0., math.inf).amin(dim=-1).clamp_min(0.)


def local_velocity(velocity, heading):
    vx, vy = velocity.unbind(dim=-1)
    c, s = heading.cos(), heading.sin()
    return torch.stack([c * vx + s * vy, -s * vx + c * vy], dim=-1)


def chaser_observation(state, goal, goal_vel, last_unit, history, arena_half,
                       runner_vel_history=None, runner_turn=None, tilt=None, tilt_change=None):
    base = obs_from(state, goal, goal_vel, last_unit)
    base[:, (3, 7, 8)] *= 0.7 / SPEED_RANGE[1]
    # Retain the legacy axis clearances in base for warm-start compatibility.
    walls = (wall_rays(state[:, :3], arena_half) / 10.).clamp_max(1.5)
    parts = [base, history.flatten(1), walls]
    if runner_vel_history is not None:
        local = local_velocity(runner_vel_history, state[:, 2:3])
        parts.extend((local.flatten(1) / 0.7, runner_turn[:, None]))
    if tilt is not None:
        parts.append(torch.stack([tilt, tilt_change], dim=-1) / 0.3)
    return torch.cat(parts, dim=-1)


def limit_scale(mode, iteration, iterations, fraction):
    """Fraction of the old intervention applied, from 1 (old) to 0 (free)."""
    if mode != "anneal":
        return float(mode == "old")
    return max(0., 1. - iteration / (iterations * fraction))


def command_from(raw, prev, scale):
    unit = raw.tanh()
    lo, hi = SPEED_RANGE
    speed = lo + (unit[:, 0] + 1) * 0.5 * (hi - lo)
    free = torch.stack([speed, unit[:, 1] * TURN_LIMIT], dim=-1)
    if scale == 0.:
        return free, unit

    def fast(v):
        return ((v - hi / 2) / (hi / 2)).clamp(0., 1.)

    turn_max = TURN_LIMIT * (1. - 0.75 * fast(speed))
    turn_max *= 1. - 0.5 * (-speed / 0.15).clamp(0., 1.)
    turn_step = TURN_STEP - (TURN_STEP - TURN_STEP_FAST) * fast(prev[:, 0])
    turn = prev[:, 1] + (unit[:, 1] * turn_max - prev[:, 1]).clamp(-turn_step, turn_step)
    speed_step = SPEED_STEP * hi / 0.6
    floor = torch.where(prev[:, 0] > 0., prev[:, 0] - speed_step, lo)
    ceiling = prev[:, 0].clamp_min(0.) + speed_step
    old = torch.stack([speed.clamp(floor, ceiling), turn], dim=-1)
    return torch.lerp(free, old, scale), unit


def move_runner(goal, vel, mode, chaser, rand, randn):
    """Existing runner modes with rate-limited dodges and rare moving-runner reversals."""
    n = len(goal)
    speed = vel.norm(dim=-1)
    old = torch.atan2(vel[:, 1], vel[:, 0])
    dodge = (mode == 2) & (rand(n) < 0.15)
    wander = old + torch.where(dodge, (2. * rand(n) - 1.) * 2., 0.)
    away = goal - chaser
    away = away / away.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    margin = 0.8
    wall = -goal.sign() * ((goal.abs() - (SAFE_HALF - margin)) / margin).clamp(0., 1.) * 1.5
    flee = away + wall
    flee_angle = torch.atan2(flee[:, 1], flee[:, 0]) + 0.3 * randn(n)
    want = torch.where(mode == 3, flee_angle, wander)
    step = wrap(want - old).clamp(-RUNNER_TURN * CYCLE_S, RUNNER_TURN * CYCLE_S)
    angle = old + step + math.pi * ((mode >= 2) & (rand(n) < 0.02))
    vel = speed[:, None] * torch.stack([angle.cos(), angle.sin()], dim=-1)
    new = goal + vel * CYCLE_S
    return new.clamp(-SAFE_HALF, SAFE_HALF), torch.where(new.abs() > SAFE_HALF, -vel, vel)


def clamped_mean(mean, std):
    """Mean of clamp(x, -1, 1) for normal x."""
    lo, hi = (-1 - mean) / std, (1 - mean) / std
    cdf, pdf = torch.special.ndtr, lambda z: torch.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    return 1 - cdf(hi) - cdf(lo) + mean * (cdf(hi) - cdf(lo)) + std * (pdf(lo) - pdf(hi))


def smooth_joints(actor, joints):
    """Without noise, send each joint the average of its clamped noisy target instead of the clamped mean,
    which flips abruptly between its two ends. Sampled actions are unchanged."""
    plain, std = actor.forward, actor.distribution.std_param.detach()[:joints]

    def forward(obs, *args, stochastic_output=False, **kwargs):
        out = plain(obs, *args, stochastic_output=stochastic_output, **kwargs)
        if stochastic_output:
            return out
        out = out.clone()
        out[:, :joints] = clamped_mean(out[:, :joints], std)
        return out

    actor.forward = forward


class WalkerWorld:
    """Physics and cycle measurements shared by training, evaluation and hazard sampling."""
    def __init__(self, n, device, checkpoint, seed, *, trace_physics=False, trace_qpos=0,
                 model_path=None, tunnel=None):
        import env as clock_env
        import play
        from walker import CYCLE_STEPS

        configured_model = Path(os.environ["TAKEUMA_MODEL"]).resolve()
        if model_path is None and clock_env.MODEL.resolve() != configured_model:
            raise RuntimeError(f"ClockEnv already loaded with {clock_env.MODEL}, "
                               f"but TAKEUMA_MODEL is {configured_model}")
        self.cycle_steps = CYCLE_STEPS
        self.fall_causes = clock_env.FALL_CAUSES
        self.heading_motion = clock_env.heading_motion
        self.n, self.dev = n, torch.device(device)
        if self.dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this process")
        self.gen = torch.Generator(device=self.dev).manual_seed(seed + 7)
        self.env = clock_env.ClockEnv(n, self.dev, seed=seed, m4c=True, trace_physics=trace_physics,
                                      trace_qpos=trace_qpos, tunnel=tunnel, model_path=model_path)
        model = self.env.rig.model
        if model_path is None:
            half = abs(model.geom("wall_east").pos[0]) - model.geom("wall_east").size[0]
        else:
            half = model.geom("floor").size[0]
        self.arena_half = float(half)
        saved = torch.load(checkpoint, map_location=self.dev, weights_only=True)
        cfg = play.training_config(hips=self.env.rig.hip_pitch, m4b=True, m4c=True)
        actor_class, actor_cfg = resolve_class(cfg["actor"])
        self.actor = actor_class(self.env.get_observations(), cfg["obs_groups"], "actor",
                                 self.env.num_actions, **actor_cfg).to(self.dev)
        play.load_steering_weights(self.actor, saved["actor_state_dict"])
        self.actor.eval().requires_grad_(False)
        if saved.get("smooth_joints"):
            smooth_joints(self.actor, self.env.rig.model.nu)

    def rand(self, *shape):
        return torch.rand(*shape, device=self.dev, generator=self.gen)

    def randn(self, n):
        return torch.randn(n, device=self.dev, generator=self.gen)

    def pose(self):
        d, r = self.env.data, self.env.rig
        xy = wp.to_torch(d.xpos)[:, r.rider, :2]
        fwd = wp.to_torch(d.xmat)[:, r.rider, :2, 0]
        return torch.cat([xy, torch.atan2(fwd[:, 1], fwd[:, 0])[:, None]], dim=-1)

    def motion(self):
        """Instantaneous forward speed, projected heading rate and torso tilt."""
        d, r = self.env.data, self.env.rig
        rotation = wp.to_torch(d.xmat)[:, r.rider]
        base_velocity = wp.to_torch(d.qvel)[:, r.base_dof:r.base_dof + 6]
        forward = nn.functional.normalize(rotation[:, :2, 0], dim=-1)
        speed, turn, _ = self.heading_motion(rotation, base_velocity, forward)
        tilt = rotation[:, 2, 2].clamp(-1., 1.).acos()
        return torch.stack([speed, turn, tilt], dim=-1)

    def reset(self, mask, start_half=None):
        k = int(mask.sum())
        if k == 0:
            return None
        e, r = self.env, self.env.rig
        e.reset(mask)
        safe_start_half = self.arena_half - 1.1
        if start_half is None:
            start_half = safe_start_half
        if not 0. < start_half <= safe_start_half:
            raise ValueError(f"start-half must be in (0, {safe_start_half:g}] for this arena")
        start = (2. * self.rand(k, 2) - 1.) * start_half
        with e.scope():
            q = wp.to_torch(e.data.qpos)
            base = r.model.joint("rider_base").qposadr[0]
            q[mask, base:base + 2] = start
            mjw.kinematics(e.model, e.data)
            mjw.forward(e.model, e.data)
        return start

    @torch.no_grad()
    def cycle(self, cmd, *, step_samples=None, on_policy_step=None):
        e = self.env
        e.command.copy_(cmd[:, 0].clamp(*SPEED_RANGE))
        e.yaw_command.copy_(cmd[:, 1].clamp(-TURN_LIMIT, TURN_LIMIT))
        cause = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        state = torch.cat([self.pose(), self.motion()], dim=-1)
        obs = e.get_observations()
        for _ in range(self.cycle_steps):
            obs, _, _, extra = e.step(self.actor(obs), auto_reset=False)
            current = torch.cat([self.pose(), self.motion()], dim=-1)
            # Keep the first fall sample, even while other worlds finish the cycle.
            live = cause == 0
            if step_samples is not None:
                # A fall on an earlier step rules out a catch on this sample.
                step_samples.append((current[:, :2], live & torch.isfinite(current[:, :2]).all(dim=-1)))
            state = torch.where(live[:, None] & torch.isfinite(current), current, state)
            cause = torch.where(live, extra["fall_cause"], cause)
            if on_policy_step is not None:
                on_policy_step(extra)
        return cause, state[:, :3], state[:, 3:]


class RealNav(WalkerWorld):
    def __init__(self, n, device, checkpoint, seed=0, speeds=RUNNER_SPEED, catch_bonus=15.,
                 time_cost=0.15, fall_f0=20., fall_k=30., fall_kw=0., tilt_obs="none", *,
                 catch_radius=DEFAULT_CATCH_RADIUS, catch_check=DEFAULT_CATCH_CHECK, runner_obs="history"):
        super().__init__(n, device, checkpoint, seed)
        self.speeds = speeds
        self.catch_bonus, self.time_cost = catch_bonus, time_cost
        self.catch_radius, self.catch_check = catch_radius, catch_check
        self.fall_f0, self.fall_k, self.fall_kw = fall_f0, fall_k, fall_kw
        self.goal = torch.zeros(n, 2, device=self.dev)
        self.goal_vel = torch.zeros_like(self.goal)
        self.mode = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.runner_mix = torch.tensor(RUNNER_MIX, device=self.dev)
        self.meas = torch.zeros_like(self.goal)
        self.last_unit = torch.zeros_like(self.goal)
        self.last_cmd = torch.zeros_like(self.goal)
        self.history = torch.zeros(n, HISTORY, 4, device=self.dev)
        self.runner_obs = runner_obs
        if runner_obs == "history":
            self.runner_vel_history = torch.zeros(n, 2, 2, device=self.dev)
            self.runner_turn = torch.zeros(n, device=self.dev)
        if catch_check == "step":
            self.step_fractions = (torch.arange(1, self.cycle_steps + 1, device=self.dev)
                                   / self.cycle_steps)[:, None, None]
        self.tilt_obs = tilt_obs
        self.tilt = torch.zeros(n, device=self.dev)
        self.tilt_change = torch.zeros_like(self.tilt)
        self.t = torch.zeros_like(self.mode)
        self.reset(torch.ones(n, dtype=torch.bool, device=self.dev))

    def reset(self, mask):
        start = super().reset(mask)
        if start is None:
            return
        k = len(start)
        goal = start * 0.9
        todo = torch.ones(k, dtype=torch.bool, device=self.dev)
        for _ in range(20):
            dist = 1. + 4. * self.rand(k)
            angle = (2. * self.rand(k) - 1.) * math.pi
            candidate = start + dist[:, None] * torch.stack([angle.cos(), angle.sin()], dim=-1)
            ok = todo & (candidate.abs() <= SAFE_HALF).all(dim=-1)
            goal[ok] = candidate[ok]
            todo &= ~ok
            if not todo.any():
                break
        mode = torch.multinomial(self.runner_mix, k, replacement=True, generator=self.gen)
        lo, hi = self.speeds
        speed = lo + (hi - lo) * self.rand(k)
        angle = (2. * self.rand(k) - 1.) * math.pi
        vel = speed[:, None] * torch.stack([angle.cos(), angle.sin()], dim=-1)
        self.goal[mask], self.mode[mask] = goal, mode
        self.goal_vel[mask] = torch.where((mode == 0)[:, None], 0., vel)
        self.meas[mask] = self.last_unit[mask] = self.last_cmd[mask] = 0.
        self.history[mask] = 0.
        if self.runner_obs == "history":
            self.runner_vel_history[mask] = self.goal_vel[mask, None, :]
            self.runner_turn[mask] = 0.
        if self.tilt_obs != "none":
            self.tilt[mask] = self.motion()[mask, 2]
            self.tilt_change[mask] = 0.
        self.t[mask] = 0

    def obs(self):
        state = torch.cat([self.pose(), self.meas], dim=-1)
        return chaser_observation(
            state, self.goal, self.goal_vel, self.last_unit, self.history, self.arena_half,
            getattr(self, "runner_vel_history", None), getattr(self, "runner_turn", None),
            self.tilt if self.tilt_obs != "none" else None, self.tilt_change,
        )

    def target_geometry(self, pose):
        delta = self.goal - pose[:, :2]
        return delta.norm(dim=-1), wrap(torch.atan2(delta[:, 1], delta[:, 0]) - pose[:, 2])

    def step(self, raw, scale):
        cmd, unit = command_from(raw, self.last_cmd, scale)
        p0 = self.pose()
        dist0, bear0 = self.target_geometry(p0)
        step_samples = [] if self.catch_check == "step" else None
        cause, p1, motion = self.cycle(cmd, step_samples=step_samples)
        if self.tilt_obs != "none":
            self.tilt_change = motion[:, 2] - self.tilt
            self.tilt = motion[:, 2]
        speed = ((p1[:, 0] - p0[:, 0]) * p0[:, 2].cos()
                 + (p1[:, 1] - p0[:, 1]) * p0[:, 2].sin()) / CYCLE_S
        turn = wrap(p1[:, 2] - p0[:, 2]) / CYCLE_S
        self.meas = torch.stack([speed, turn], dim=-1)
        normalized = torch.cat([self.meas, cmd - self.meas], dim=-1)
        normalized[:, (0, 2)] /= SPEED_RANGE[1]
        normalized[:, (1, 3)] /= TURN_LIMIT
        self.history = torch.cat([normalized[:, None], self.history[:, :-1]], dim=1)
        goal_old, vel_old = self.goal, self.goal_vel
        self.goal, self.goal_vel = move_runner(goal_old, vel_old, self.mode, p1[:, :2], self.rand, self.randn)
        if self.runner_obs == "history":
            self.runner_vel_history = torch.cat([vel_old[:, None], self.runner_vel_history[:, :1]], dim=1)
            old_heading = torch.atan2(vel_old[:, 1], vel_old[:, 0])
            new_heading = torch.atan2(self.goal_vel[:, 1], self.goal_vel[:, 0])
            # Reversals and wall bounces jump by up to pi; clamp so they don't swamp the input.
            turn = (wrap(new_heading - old_heading) / (RUNNER_TURN * CYCLE_S)).clamp(-3., 3.)
            self.runner_turn = torch.where(vel_old.ne(0.).any(dim=-1), turn, 0.)
        self.t += 1
        dist, bearing = self.target_geometry(p1)
        physics_fell = cause != 0
        if step_samples is None:
            reached = (dist < self.catch_radius) & ~physics_fell
        else:
            # Fleeing uses p1 to pick the endpoint, so compare the sampled paths once it is known.
            xy, live = map(torch.stack, zip(*step_samples))
            runner_xy = torch.lerp(goal_old, self.goal, self.step_fractions)
            min_dist = (runner_xy - xy).norm(dim=-1).masked_fill(~live, math.inf).amin(dim=0)
            reached = min_dist < self.catch_radius
            cause = cause.masked_fill(reached, 0)
        fell = cause != 0
        timeout = (self.t >= EPISODE_CYCLES) & ~reached & ~fell
        change = (unit - self.last_unit).square().sum(dim=-1)
        progress = 2. * (dist0 - dist) + 0.3 * (bear0.abs() - bearing.abs())
        v, w = motion[:, :2].unbind(dim=-1)
        fall_cost = self.fall_f0 + self.fall_k * v.square() + self.fall_kw * (v * w).abs()
        reward = torch.where(fell, -fall_cost, progress) - self.time_cost - 0.06 * change
        reward += self.catch_bonus * reached
        self.last_cmd, self.last_unit = cmd, unit
        return reward, reached | fell | timeout, dict(
            reached=reached, fell=fell, timeout=timeout, t=self.t.clone(), cmd=cmd, meas=self.meas,
            distance=dist, bearing=bearing, bearing_before=bear0,
            fall_cause=cause, physics_fell=physics_fell, motion=motion,
            clearance_start=wall_clearance(p0[:, :2], self.arena_half),
            clearance_end=wall_clearance(p1[:, :2], self.arena_half),
        )


def load_nav(path, device, *, training=False, tilt_obs=None, runner_obs=None):
    saved = torch.load(path, weights_only=True, map_location=device) if path is not None else {}
    tilt_obs = saved.get("tilt_obs", "none") if tilt_obs is None else tilt_obs
    saved_runner_obs = saved.get("runner_obs", "none")
    runner_obs = saved_runner_obs if runner_obs is None else runner_obs
    net = ActorCritic().to(device)
    net.tilt_obs = tilt_obs
    net.runner_obs = runner_obs
    base_dim = OBS_DIM if runner_obs == "history" else WALL_OBS_DIM
    old_base_dim = OBS_DIM if saved_runner_obs == "history" else WALL_OBS_DIM
    old_dims = (old_base_dim, old_base_dim + TILT_DIM)
    if saved_runner_obs == "none":
        old_dims += (LEGACY_DIM, HISTORY_DIM)
    net.actor_dim = base_dim + TILT_DIM * (tilt_obs == "both")
    net.critic_dim = base_dim + TILT_DIM * (tilt_obs != "none")
    for key, dim in (("actor", net.actor_dim), ("critic", net.critic_dim)):
        mlp = getattr(net, key)
        mlp[0] = nn.Linear(dim, mlp[0].out_features, device=device)
        if key not in saved:
            continue
        state = saved[key]
        weight = state["0.weight"]
        old_dim = weight.shape[1]
        if old_dim not in old_dims:
            raise ValueError(f"Unsupported {key} input dimension {old_dim}")
        shared_dim = min(base_dim, old_base_dim, old_dim)
        old_cols = list(range(shared_dim))
        new_cols = old_cols.copy()
        if dim > base_dim and old_dim > old_base_dim:
            old_cols.extend(range(old_base_dim, old_dim))
            new_cols.extend(range(base_dim, dim))
        expanded = weight.new_zeros((weight.shape[0], dim))
        expanded[:, new_cols] = weight[:, old_cols]
        mlp.load_state_dict({**state, "0.weight": expanded})
        if old_dim < dim and len(old_cols) == old_dim:
            with torch.no_grad():
                old = getattr(ActorCritic().to(device), key)
                old[0] = nn.Linear(old_dim, mlp[0].out_features, device=device)
                old.load_state_dict(state)
                obs = torch.randn(1024, dim, device=device)
                diff = (mlp(obs) - old(obs[:, new_cols].contiguous())).abs().max().item()
                assert diff < 1e-4, f"Warm-start {key} max difference: {diff:.9g}"
                print(f"Warm-start {key} max difference: {diff:.9g}", flush=True)
    with torch.no_grad():
        if "log_std" in saved:
            net.log_std.copy_(saved["log_std"].clamp(max=-1.2) if training else saved["log_std"])
        elif saved and training:
            net.log_std.fill_(-1.2)
    return net


def straight_mask(info):
    return (info["cmd"][:, 1].abs() < STRAIGHT_TURN) & (info["bearing_before"].abs() < STRAIGHT_BEARING)


def advantages(rewards, values, next_values, dones, gamma, lam=0.95):
    # next_values uses the actual successor before reset and is zero only at catches/falls.
    adv = torch.empty_like(values)
    gae = torch.zeros_like(values[0])
    for t in reversed(range(len(values))):
        delta = rewards[t] + gamma * next_values[t] - values[t]
        # A timeout bootstraps the TD error but never carries advantage from the next episode.
        gae = delta + gamma * lam * (~dones[t]) * gae
        adv[t] = gae
    return adv


def train(a):
    torch.manual_seed(a.seed)
    net = load_nav(a.init, a.device, training=True, tilt_obs=a.tilt_obs, runner_obs=a.runner_obs)
    world = RealNav(a.envs, a.device, a.checkpoint, a.seed, a.runner_speed,
                    a.catch_bonus, a.time_cost, a.fall_f0, a.fall_k, a.fall_kw, a.tilt_obs,
                    catch_radius=a.catch_radius, catch_check=a.catch_check, runner_obs=net.runner_obs)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    out = run_path(a.name)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    def save(path, scale):
        torch.save(dict(actor=net.actor.state_dict(), critic=net.critic.state_dict(),
                        log_std=net.log_std.detach().cpu(), obs_dim=net.actor_dim, tilt_obs=net.tilt_obs, limit_scale=scale,
                        runner_speed=a.runner_speed, catch_radius=a.catch_radius,
                        catch_check=a.catch_check, runner_obs=net.runner_obs), path)

    with (out / "log.jsonl").open("w") as log:
        obs = world.obs()
        for it in range(a.iters):
            scale = limit_scale(a.limits, it, a.iters, a.anneal_frac)
            transitions, stats, commands, rewards = [], [], [], []
            for _ in range(a.cycles):
                with torch.no_grad():
                    dist = net.dist(obs[:, :net.actor_dim])
                    raw = dist.sample()
                    logp = dist.log_prob(raw).sum(-1)
                    value = net.critic(obs).squeeze(-1)
                    reward, done, info = world.step(raw, scale)
                    successor = world.obs()
                    next_value = net.critic(successor).squeeze(-1)
                    next_value.masked_fill_(info["reached"] | info["fell"], 0.)
                    transitions.append((obs, raw, logp, value, next_value, done))
                    rewards.append(reward)
                    stats.append(info)
                    commands.append(straight_mask(info))
                    world.reset(done)
                    obs = world.obs() if done.any() else successor
            obs_b, raw_b, logp_b, values, next_values, dones = map(torch.stack, zip(*transitions))
            rews = torch.stack(rewards)
            adv = advantages(rews, values, next_values, dones, a.gamma)
            returns = (adv + values).flatten()
            adv = adv.flatten()
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
            obs_b, raw_b, logp_b = (item.flatten(0, 1) for item in (obs_b, raw_b, logp_b))
            warm = it < a.critic_warmup
            for _ in range(5):
                for idx in torch.randperm(len(adv), device=a.device).chunk(4):
                    vl = (net.critic(obs_b[idx]).squeeze(-1) - returns[idx]).square().mean()
                    loss = 0.5 * vl
                    if not warm:
                        dist = net.dist(obs_b[idx, :net.actor_dim])
                        ratio = (dist.log_prob(raw_b[idx]).sum(-1) - logp_b[idx]).exp()
                        loss -= torch.minimum(ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx]).mean()
                        loss -= 0.002 * dist.entropy().sum(-1).mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                    opt.step()
            caught, fell, timeout = (int(torch.stack([row[key] for row in stats]).sum())
                                     for key in ("reached", "fell", "timeout"))
            ended = caught + fell + timeout
            t_catch = torch.stack([row["t"] * row["reached"] for row in stats]).sum().item()
            cmd = torch.stack([row["cmd"] for row in stats])
            straight = cmd[..., 0][torch.stack(commands)]
            row = dict(iter=it, limit_scale=scale, caught=caught / max(1, ended),
                       fell=fell / max(1, ended), fall_rate=fell / max(1, ended),
                       timeout=timeout / max(1, ended), episodes=ended,
                       mean_time_to_catch_s=t_catch * CYCLE_S / max(1, caught),
                       mean_speed_cmd=cmd[..., 0].mean().item(), mean_abs_turn_cmd=cmd[..., 1].abs().mean().item(),
                       mean_straight_speed_cmd=straight.mean().item() if len(straight) else None,
                       straight_cycles=len(straight), mean_reward=rews.mean().item(),
                       std=net.log_std.exp().tolist(), critic_warmup=warm,
                       elapsed_s=time.perf_counter() - started)
            line = json.dumps(row, allow_nan=False)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)
            if (it + 1) % 25 == 0:
                save(out / f"navigator-{it + 1}.pt", scale)
    save(out / "navigator.pt", scale)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_world_args(parser)
    parser.add_argument("--init", type=lambda value: None if value == "none" else Path(value),
                        default=DEFAULT_INIT)
    parser.add_argument("--tilt-obs", choices=TILT_OBS, default="none")
    parser.add_argument("--name", default="brake-nav")
    parser.add_argument("--iters", type=int, default=150)
    parser.add_argument("--envs", type=int, default=2048)
    parser.add_argument("--cycles", type=int, default=8)
    parser.add_argument("--critic-warmup", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--limits", choices=("old", "anneal", "free"), default="anneal")
    parser.add_argument("--anneal-frac", type=float, default=0.3)
    parser.add_argument("--catch-bonus", type=float, default=15.)
    parser.add_argument("--time-cost", type=float, default=0.15)
    parser.add_argument("--fall-f0", type=float, default=20.)
    parser.add_argument("--fall-k", type=float, default=30.)
    parser.add_argument("--fall-kw", type=float, default=0.)
    parser.add_argument("--gamma", type=float, default=0.99)
    args = parser.parse_args()
    if min(args.iters, args.envs, args.cycles) < 1 or not 0. < args.anneal_frac <= 1. or not 0. < args.gamma <= 1.:
        parser.error("iters, envs and cycles must be positive, anneal-frac and gamma must be in (0, 1]")
    train(args)
