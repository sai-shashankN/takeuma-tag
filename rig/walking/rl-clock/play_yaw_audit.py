"""Check simulator parity or replay a clock-policy checkpoint in CPU MuJoCo."""

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
import warp as wp
from rsl_rl.utils import resolve_class

from env import (
    ACTION_SCALE, BACK_ANGLE, BACK_HOLD_ANGLE, CONTACT_N, DECIMATION, DT, EPISODE_STEPS,
    FALL_CAUSES, HERE, HOLD_STEPS, LIFTOFF_CLEARANCE_M, M3_COMMAND_MIN, M3_COMMAND_SPAN,
    M3_EDGE_X, M3_EPISODE_STEPS, M4_MAX_YAW_RATE, M4B_PLACEMENT_ACTIONS, M4B_YAW_FILTER,
    M4B_YAW_LEVELS,
    MODEL, PERIOD_S, POLICY_DT, SWING_RATIO, TILT_COS,
    ClockEnv, IterationMetrics, Observation, PushSchedule, Rig, heading_motion, heading_reference,
    directional_yaw_weight, placement_offsets, reward_terms, walking_turn_offsets,
)
from steering import load_steering_weights
from train import training_config


class CpuWorld:
    def __init__(self, rig, q, v, command, *, m3=False, yaw_command=None, push_seed=None,
                 m4b=False, m4c=False, yaw_weight=None):
        self.rig = rig
        self.m4c = m4c
        self.m4b = m4b = m4b or m4c
        self.yaw_weight = directional_yaw_weight([0, 0]) if m4c and yaw_weight is None else yaw_weight
        self.num_actions = rig.model.nu + (M4B_PLACEMENT_ACTIONS if m4b else 0) + int(m4c)
        self.filtered_yaw_rate = torch.zeros(1)
        self.m4 = yaw_command is not None or m4b
        self.m3 = m3 or self.m4
        self.yaw_command = torch.tensor([float(yaw_command or 0.)]) if self.m4 else None
        self.last_landing_xy = [None, None]
        self.strides = [[], []]
        self.landing_lengths = []
        self.step_widths = [[], []]
        self.pushes = PushSchedule(1, "cpu", push_seed) if push_seed is not None else None
        if self.pushes is not None:
            self.pushes.reset(torch.ones(1, dtype=torch.bool))
        self.push_events = []
        self.mid_swing_clearance = []
        self.floor_end = False
        self.observe = Observation(rig, "cpu")
        self.data = rig.mounted_data()
        self.data.qpos[:] = q
        self.data.qvel[:] = v
        mujoco.mj_forward(rig.model, self.data)
        self.command = torch.tensor([float(command)])
        self.action = torch.zeros(1, rig.model.nu)
        self.steps = 0
        self.cause = 0
        self.dwell = np.zeros(2, dtype=int)
        self.force = np.empty(6)
        self.airborne = np.zeros(2, dtype=bool)
        self.seen_ground = np.zeros(2, dtype=bool)
        self.catches = []
        self.phase_events = []
        self.phase_moments = np.zeros((4, 3))
        self.loads = np.zeros(2)

    def obs(self):
        d = self.data
        return self.observe(
            *(torch.as_tensor(np.asarray(a)[None], dtype=torch.float32)
              for a in (d.qpos, d.qvel, d.xpos, d.xmat.reshape(-1, 3, 3), d.geom_xpos)),
            self.action, torch.tensor([self.steps]), self.command, self.yaw_command,
            heading_feedback=self.m4c,
        )

    def contact_state(self):
        r, d = self.rig, self.data
        self.loads.fill(0.)
        hit = False
        for i in range(d.ncon):
            contact = d.contact[i]
            if contact.efc_address < 0 or r.floor not in contact.geom:
                continue
            other = contact.geom[1] if contact.geom[0] == r.floor else contact.geom[0]
            mujoco.mj_contactForce(r.model, d, i, self.force)
            if other in r.tips:
                self.loads[r.tips.index(other)] += self.force[0]
            else:
                hit |= self.force[0] > 0
        return hit

    def substep_metrics(self, t):
        r, d = self.rig, self.data
        hit = self.contact_state()
        grounded = self.loads >= CONTACT_N
        pole_axis = d.xmat[r.poles].reshape(-1, 3, 3)[..., 2]
        forward = d.xmat[r.rider, [0, 3]]
        forward /= max(np.linalg.norm(forward), 1e-3)
        fore_lean = pole_axis[:, :2] @ forward if self.m4 else pole_axis[:, 0]
        lean = np.arctan2(-fore_lean, pole_axis[:, 2])
        self.dwell = np.where(grounded & (lean > BACK_HOLD_ANGLE), self.dwell + 1, 0)
        if not self.cause:
            if d.xmat[r.rider, 8] < TILT_COS:
                self.cause = 1
            elif d.xpos[r.rider, 2] < r.minimum_height:
                self.cause = 2
            elif hit:
                self.cause = 3
            elif np.any(grounded & (lean > BACK_ANGLE)):
                self.cause = 4
            elif np.any(self.dwell > HOLD_STEPS):
                self.cause = 5
        if self.cause:
            return
        clearance = d.geom_xpos[r.tips, 2] - r.radii - r.floor_z
        self.seen_ground |= grounded
        liftoff = self.seen_ground & ~self.airborne & ~grounded & (clearance >= LIFTOFF_CLEARANCE_M)
        self.airborne |= liftoff
        landings = np.flatnonzero(self.airborne & grounded)
        for kind, sides in enumerate((np.flatnonzero(liftoff), landings)):
            for side in sides:
                phase = (t / PERIOD_S + side * .5) % 1.
                angle = 2 * np.pi * phase
                self.phase_moments[kind * 2 + side] += (1, np.sin(angle), np.cos(angle))
                self.phase_events.append(dict(event=("liftoff", "touchdown")[kind], side=int(side),
                                              t_s=t, phase_cycles=float(phase)))
        if len(landings):
            if self.m4:
                for side in landings:
                    point = d.geom_xpos[r.tips[side], :2].copy()
                    previous = self.last_landing_xy[side]
                    if previous is not None:
                        self.strides[side].append(float((point - previous) @ forward))
                    self.last_landing_xy[side] = point
                    if self.m4c:
                        lateral = np.array((-forward[1], forward[0]))
                        other = d.geom_xpos[r.tips[1 - side], :2]
                        self.landing_lengths.append(dict(
                            t_s=t + DT, side=("left", "right")[side],
                            step_length_m=float((point - other) @ forward),
                            same_tip_stride_m=float((point - previous) @ forward) if previous is not None else None,
                        ))
                        self.step_widths[side].append(abs(float((point - other) @ lateral)))
            side = int(landings[np.argmax(self.loads[landings])])
            if not self.catches or self.catches[-1]["side"] != side:
                self.catches.append(dict(t_s=t, side=side))
        self.airborne[grounded] = False

    def frame(self):
        return dict(q=self.data.qpos.copy(), t=float(self.data.time), caps_N=self.loads.copy())

    def step(self, action, frames=None, *, ctrl_offset=None):
        r, d = self.rig, self.data
        last_action = self.action
        action = action.reshape(1, -1).clamp(-1, 1)
        self.action = action[:, :r.model.nu]
        lo, hi = r.model.actuator_ctrlrange.T
        targets = r.ctrl0 + ACTION_SCALE * self.action[0].numpy()
        if self.m4b:
            steps = torch.tensor([self.steps])
            end = r.model.nu + M4B_PLACEMENT_ACTIONS
            pitch, hip_yaw = placement_offsets(steps, self.yaw_command, action[:, r.model.nu:end])
            if self.m4c:
                load = torch.as_tensor(self.loads[None] / r.weight, dtype=torch.float32)
                length, turn = walking_turn_offsets(steps, self.yaw_command, load, action[:, end])
                pitch += length
                hip_yaw += turn
            targets[r.hip_pitch] += pitch[0].numpy()
            targets[r.hip_yaw] += hip_yaw[0].numpy()
        if ctrl_offset is not None:
            targets += ctrl_offset
        d.ctrl[:] = np.clip(targets, lo, hi)
        if self.pushes is not None:
            force, start = self.pushes.step(torch.tensor([self.steps]))
            d.xfrc_applied[r.rider, :2] = force[0].numpy()
            if start.item():
                self.push_events.append(dict(t_s=self.steps * POLICY_DT, force_xy_n=force[0].tolist(),
                                             duration_s=(int(self.pushes.end_step[0]) - self.steps) * POLICY_DT))
        for _ in range(DECIMATION):
            t = float(d.time)
            mujoco.mj_step(r.model, d)
            self.substep_metrics(t)
            if not np.isfinite(d.qpos).all() or d.time < t + DT / 2:
                self.cause = 6
                break
            if frames is not None:
                frames.append(self.frame())
        mujoco.mj_forward(r.model, d)
        self.contact_state()
        self.steps += 1
        if self.m3 and not self.cause:
            if self.m4:
                offset = np.abs(d.xpos[r.rider, :2] - r.floor_xy)
                tips = np.abs(d.geom_xpos[r.tips, :2] - r.floor_xy)
                self.floor_end = bool(np.any(offset > r.floor_half_size - .2) or np.any(tips > r.floor_half_size))
            else:
                self.floor_end = bool(d.xpos[r.rider, 0] > M3_EDGE_X)
            cycle_steps = round(PERIOD_S / POLICY_DT)
            mid_swing_step = round(cycle_steps * SWING_RATIO / 2)
            phase_step = self.steps % cycle_steps
            if phase_step in (mid_swing_step, mid_swing_step + cycle_steps // 2):
                side = int(phase_step != mid_swing_step)
                self.mid_swing_clearance.append(max(0., d.geom_xpos[r.tips[side], 2]
                                                    - r.radii[side] - r.floor_z))
        return self.rewards(last_action)

    def rewards(self, last_action):
        r, d = self.rig, self.data
        spatial = d.cvel[r.poles]
        offset = d.geom_xpos[r.tips] - d.subtree_com[r.model.body_rootid[r.poles]]
        tip_v = spatial[:, 3:] + np.cross(spatial[:, :3], offset)
        speed = torch.tensor([d.qvel[r.base_dof]], dtype=torch.float32)
        yaw_rate, heading_cos = None, None
        if self.m4:
            reference = heading_reference(torch.tensor([self.steps]), self.yaw_command)
            speed, yaw_rate, heading_cos = heading_motion(
                torch.from_numpy(d.xmat[r.rider].reshape(1, 3, 3)),
                torch.from_numpy(d.qvel[None, r.base_dof:r.base_dof + 6]), reference)
            if self.m4b:
                yaw_rate = self.filtered_yaw_rate.lerp_(yaw_rate.float(), M4B_YAW_FILTER)
        return reward_terms(
            torch.tensor([self.steps]), self.command, speed.float(),
            torch.tensor(self.loads[None] / r.weight, dtype=torch.float32),
            torch.tensor(tip_v[None, :, :2], dtype=torch.float32),
            torch.tensor([d.xmat[r.rider, 8]], dtype=torch.float32),
            torch.tensor([d.xpos[r.rider, 2] - r.floor_z - r.height], dtype=torch.float32),
            torch.tensor(d.actuator_force[None], dtype=torch.float32),
            torch.tensor(d.qvel[None, r.dadr], dtype=torch.float32),
            self.action - last_action, torch.tensor([float(not self.cause)]),
            clearance=torch.tensor((d.geom_xpos[r.tips, 2] - r.radii - r.floor_z)[None],
                                   dtype=torch.float32) if self.m3 else None,
            yaw_rate=yaw_rate.float() if self.m4 else None, yaw_command=self.yaw_command,
            heading_cos=heading_cos.float() if self.m4 else None, m4b=self.m4b, yaw_weight=self.yaw_weight,
        )


def parity(device, count, steps, *, m3=False, m4=False, m4b=False, m4c=False):
    """Compare identical seeded states/actions over a short contact-rich rollout."""
    env = ClockEnv(count, device, m3=m3, m4=m4, m4b=m4b, m4c=m4c)
    m3, m4 = env.m3, env.m4
    r = env.rig
    rng = torch.Generator().manual_seed(137)
    sample = r.reset_sample(rng, count, torch.device("cpu"), m3=m3)
    env.reset(torch.ones(count, dtype=torch.bool, device=env.device),
              sample=tuple(a.to(env.device) for a in sample))
    if m4c:
        env.yaw_command[::2].fill_(.1)
        env.yaw_command[1::2].fill_(-.1)
    elif m4b:
        env.yaw_command.fill_(env.curriculum.limit)
    yaw = env.yaw_command.tolist() if m4 else [None] * count
    native = [CpuWorld(r, q.numpy(), v.numpy(), c, m3=m3, yaw_command=w, m4b=m4b, m4c=m4c)
              for q, v, c, w in zip(*sample, yaw, strict=True)]
    if m3:
        # Apply one scheduled pulse early enough for a short paired rollout.
        env.pushes.next_step.fill_(10)
    errors = dict(qpos=0., base_xyz_m=0., qvel=0., obs=0.)
    settled = dict(qvel=0., obs=0.)
    settle_steps = 5
    mismatches = 0
    actions = .03 * torch.randn((steps, count, env.num_actions), generator=rng)
    start = perf_counter()
    for tick, action in enumerate(actions, 1):
        obs, _, _, extra = env.step(action.to(env.device), auto_reset=False)
        if m3:
            applied = wp.to_torch(env.data.xfrc_applied)[:, r.rider, :2].cpu().numpy()
            for world, force in zip(native, applied, strict=True):
                world.data.xfrc_applied[r.rider, :2] = force
        native_terms = torch.cat([world.step(cmd) for world, cmd in zip(native, action, strict=True)])
        tick_errors = {}
        for key in ("qpos", "qvel"):
            ref = np.stack([getattr(world.data, key) for world in native])
            actual = wp.to_torch(getattr(env.data, key)).cpu().numpy()
            delta = np.abs(ref - actual)
            tick_errors[key] = float(np.max(delta))
            if key == "qpos":
                tick_errors["base_xyz_m"] = float(np.max(delta[:, :3]))
        ref_obs = torch.cat([world.obs()["policy"] for world in native])
        tick_errors["obs"] = float((ref_obs - obs["policy"].cpu()).abs().max())
        for key, value in tick_errors.items():
            errors[key] = max(errors[key], value) if np.isfinite(value) else float("inf")
        if tick >= settle_steps:
            for key in settled:
                settled[key] = max(settled[key], tick_errors[key])
        mismatches += sum(a != world.cause for a, world in zip(extra["fall_cause"].tolist(), native, strict=True))
        if m3:
            errors["reward_terms"] = max(errors.get("reward_terms", 0.),
                                         float((extra["reward_terms"].cpu() - native_terms).abs().max()))
            mismatches += sum(a != world.floor_end for a, world in zip(extra["floor_end"].tolist(), native, strict=True))
    elapsed = perf_counter() - start
    # Allow a larger contact-velocity transient when noise first settles against the welds.
    limits = dict(qpos=.01, base_xyz_m=.005, qvel=.5, obs=.5)
    if m3:
        limits["reward_terms"] = .005
    settled_limit = .15
    matched = (mismatches == 0 and steps >= settle_steps
               and all(v <= limits[k] for k, v in errors.items())
               and all(v <= settled_limit for v in settled.values()))
    mount = mount_hold(env)
    result = dict(device=str(env.device), worlds=count, steps_per_world=steps, max_abs_error=errors,
                  limits=limits, settled_from_s=settle_steps * DECIMATION * DT, settled_max_abs_error=settled,
                  settled_velocity_and_obs_limit=settled_limit, fall_cause_mismatches=mismatches,
                  paired_env_steps_per_s=count * steps / elapsed, parity_passed=matched,
                  zero_mount=mount, passed=matched and mount["warp_survived"] == count and mount["native_survived"])
    print(json.dumps(result, indent=2), flush=True)
    return result["passed"]


def mount_hold(env):
    r = env.rig
    env.reset(torch.ones(env.num_envs, dtype=torch.bool, device=env.device), noisy=False)
    q0 = wp.to_torch(env.data.qpos).clone()
    action = torch.zeros((env.num_envs, env.num_actions), device=env.device)
    native_q0 = q0[0].cpu().numpy() if env.m3 else r.q0
    native = CpuWorld(r, native_q0, np.zeros(r.model.nv), .35, m3=env.m3,
                      yaw_command=0. if env.m4 else None, m4b=env.m4b, m4c=env.m4c)
    drift = torch.zeros((), device=env.device)
    steps = round(1 / (DECIMATION * DT))
    for _ in range(steps):
        _, _, done, _ = env.step(action, auto_reset=False)
        native.step(torch.zeros((1, native.num_actions)))
        drift = torch.maximum(drift, (wp.to_torch(env.data.qpos) - q0).abs().max())
    return dict(duration_s=1., warp_survived=int((~done).sum()), warp_max_qpos_drift=float(drift),
                native_survived=native.cause == 0,
                native_final_qpos_drift=float(np.max(abs(native.data.qpos - native_q0))))


def replay(ckpt, name, *, m3=False, m4=False, m4b=False, m4c=False, m4c_gate=False):
    m4b = m4b or m4c
    m4 = m4 or m4b
    m3 = m3 or m4
    r = Rig()
    actor = None
    rows, traces = [], []
    yaw_ticks, landings = [], []
    metrics = IterationMetrics("cpu", m3=m3, m4=m4)
    episode_steps = M3_EPISODE_STEPS if m3 else EPISODE_STEPS
    all_clearance = []
    clearance_by_run = []
    phases = np.zeros((4, 3))
    saved = torch.load(ckpt, map_location="cpu", weights_only=True) if ckpt else None
    info = (saved.get("infos") or {}) if saved else {}
    checkpoint_iteration = info.get("completed_updates", saved["iter"]) if saved else None
    started = perf_counter()
    seed_count = 8
    yaw_commands = (0., .3, -.3, -.1, .1, .2, -.2, 0.)
    yaw_weight = None
    if m4b:
        base_level = info.get("yaw_curriculum_level", 0)
        levels = info.get("yaw_curriculum_levels", [base_level, base_level])
        yaw_limits = [M4B_YAW_LEVELS[level] for level in levels]
        yaw_commands = tuple(yaw_limits[int(f >= 0.)] * f for f in (0., 1., -1., -.5, .5, .75, -.75, 0.))
        if m4c:
            yaw_weight = directional_yaw_weight(levels)
    cases = list(enumerate(yaw_commands))
    if m4c_gate:
        cases = [(seed, yaw) for yaw in (0., .1, -.1) for seed in range(seed_count)]
    for seed, yaw in cases:
        rng = torch.Generator().manual_seed(seed)
        q, v, command = r.reset_sample(rng, 1, torch.device("cpu"), noisy=ckpt is not None, m3=m3)
        if m3:
            # Use one seeded draw per speed band so every checkpoint covers the command range.
            command = M3_COMMAND_MIN + (seed * M3_COMMAND_SPAN + command - M3_COMMAND_MIN) / seed_count
        world = CpuWorld(r, q[0].numpy(), v[0].numpy(), command[0], m3=m3,
                         yaw_command=yaw if m4 else None,
                         push_seed=seed + 1000 if m3 else None, m4b=m4b, m4c=m4c, yaw_weight=yaw_weight)
        if saved and actor is None:
            cfg = training_config(hips=r.hip_pitch if m4 else None, m4b=m4b, m4c=m4c)
            actor_class, actor_cfg = resolve_class(cfg["actor"])
            actor = actor_class(world.obs(), cfg["obs_groups"], "actor", world.num_actions, **actor_cfg)
            if m4:
                load_steering_weights(actor, saved["actor_state_dict"])
            else:
                actor.load_state_dict(saved["actor_state_dict"])
            actor.eval()
        frames = [world.frame()]
        episode_ticks = []
        while not world.cause and not world.floor_end and world.steps < episode_steps:
            cmd = actor(world.obs()) if actor is not None else torch.zeros((1, world.num_actions))
            terms = world.step(cmd, frames)
            if m4c_gate:
                episode_ticks.append(dict(
                    t_s=float(world.data.time),
                    filtered_yaw_rad_s=float(world.filtered_yaw_rate[0]),
                    left_placement=float(cmd[0, -4]), right_placement=float(cmd[0, -3]),
                    left_yaw_assist=float(cmd[0, -2]), paired_turn=float(cmd[0, -1]),
                ))
            timeout = world.steps >= episode_steps and not world.cause and not world.floor_end
            metrics.add(terms, torch.tensor([world.cause]), torch.tensor([timeout]), torch.tensor([world.steps]),
                        torch.tensor([world.floor_end]) if m3 else None)
        phases += world.phase_moments
        elapsed = float(world.data.time)
        one_second = next((frame for frame in frames if frame["t"] >= 1 - DT / 2), None)
        rows.append(dict(seed=seed, catches=len(world.catches), touchdowns=world.catches,
                         command_mps=float(command[0]), end_s=elapsed,
                         mean_speed_mps=float((world.data.qpos[0] - q[0, 0]) / elapsed),
                         fall_cause=FALL_CAUSES[world.cause] if world.cause else None,
                         phase_events=world.phase_events,
                         held_one_second=one_second is not None and (not world.cause or elapsed > 1 + DT / 2),
                         max_mount_drift_1s=(
                             float(np.max(np.abs(np.stack([f["q"] for f in frames if f["t"] <= 1 + DT / 2])
                                                 - (q[0].numpy() if m3 else r.q0))))
                             if one_second is not None else None)))
        if m3:
            all_clearance.extend(world.mid_swing_clearance)
            clearance_by_run.append(world.mid_swing_clearance)
            rows[-1].update(
                start_x_m=float(q[0, 0]), end_x_m=float(world.data.xpos[r.rider, 0]),
                termination=FALL_CAUSES[world.cause] if world.cause else "floor_end" if world.floor_end else "timeout",
                pushes=world.push_events, mid_swing_samples=len(world.mid_swing_clearance),
                mean_mid_swing_clearance_m=mean(world.mid_swing_clearance) if world.mid_swing_clearance else None,
            )
        if m4:
            rows[-1].update(steering_metrics(world, frames))
        if m4c_gate:
            yaw_ticks.extend(yaw_tick_rows(seed, yaw, frames, episode_ticks))
            landings.extend(dict(seed=seed, command_rad_s=yaw,
                                 turn_side=("neutral" if not yaw else
                                            "inside" if (yaw > 0) == (event["side"] == "left") else "outside"),
                                 **event) for event in world.landing_lengths)
        traces.append(frames)
    best = max(rows, key=lambda row: (row["catches"], row["end_s"]))
    out = HERE / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    report = dict(checkpoint=str(ckpt) if ckpt else None, iteration=checkpoint_iteration,
                  **metrics.report(perf_counter() - started, phases), runs=rows, replay_seed=best["seed"])
    if m3:
        report["summary"] = dict(
            seeds=len(rows), no_fall=sum(row["fall_cause"] is None for row in rows),
            full_20_s=sum(row["termination"] == "timeout" for row in rows),
            floor_ends=sum(row["termination"] == "floor_end" for row in rows),
            at_least_8_catches=sum(row["catches"] >= 8 for row in rows),
            mean_catches=mean(row["catches"] for row in rows),
            mean_speed_mps=mean(row["mean_speed_mps"] for row in rows),
            mean_abs_command_error_mps=mean(abs(row["mean_speed_mps"] - row["command_mps"]) for row in rows),
            mean_mid_swing_clearance_m=mean(all_clearance) if all_clearance else None,
            mean_pushes=mean(len(row["pushes"]) for row in rows),
        )
    if m4:
        report["track_plot"] = "track.png"
        report["turn_radius_method"] = "pelvis path length divided by absolute net heading change; null below 0.1 rad"
        report["summary"].update(
            mean_heading_rmse_rad=mean(row["heading_rmse_rad"] for row in rows),
            mean_abs_yaw_rate_error_rad_s=mean(abs(row["mean_yaw_rate_rad_s"] - row["yaw_command_rad_s"])
                                              for row in rows),
        )
        if not m4c_gate:
            track_image(r, rows, traces).save(out / report["track_plot"])
    if m4b:
        turns = [row for row in rows if row["yaw_command_rad_s"]]
        report["yaw_limit_rad_s"] = max(yaw_limits)
        if m4c:
            report["yaw_limits_rad_s"] = dict(zip(("right", "left"), yaw_limits, strict=True))
        report["summary"].update(
            commanded_turns=len(turns),
            tracked_turns=sum(row["fall_cause"] is None and row["end_s"] >= 4.
                              and abs(row["mean_yaw_rate_rad_s"] - row["yaw_command_rad_s"])
                              <= .45 * abs(row["yaw_command_rad_s"]) for row in turns),
        )
    if m4c_gate:
        report["evaluation_stage"] = "pre-training"
        selections = fixed_yaw_summary(r, out, "m4c-a", report, traces, clearance_by_run, seed_count)
        del report["replay_seed"]
        for filename, diagnostics in (("yaw_policy_steps.csv", yaw_ticks), ("yaw_touchdowns.csv", landings)):
            with (out / filename).open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(diagnostics[0]))
                writer.writeheader()
                writer.writerows(diagnostics)
    (out / "replay.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if m4c_gate:
        for replay_name, index in selections:
            caption = "Pre-training warm start. " + turn_caption(rows[index])
            publish(r, out, replay_name, traces[index], caption, DT, follow=True)
        return

    if m4:
        caption = turn_caption(best)
    elif m3:
        caption = (f"Seed {best['seed']} made {best['catches']} alternating catches in {best['end_s']:.2f} seconds "
                   f"with a {best['command_mps']:.2f} m/s command and {len(best['pushes'])} pushes.")
    elif ckpt:
        caption = f"Seed {best['seed']} made {best['catches']} alternating catches in {best['end_s']:.2f} seconds."
    else:
        caption = f"With zero action, the unpushed mount held for {best['end_s']:.2f} seconds."
    publish(r, out, name, traces[best["seed"]], caption, DT, follow=m3)


def turn_caption(row):
    return (f"Seed {row['seed']} made {row['catches']} alternating catches in {row['end_s']:.2f} seconds "
            f"with a yaw command of {row['yaw_command_rad_s']:+.2f} rad/s "
            f"and measured {row['mean_yaw_rate_rad_s']:+.2f} rad/s.")


def turn_replay_rank(row):
    yaw = row["yaw_command_rad_s"]
    rate = row["mean_yaw_rate_rad_s"]
    at_pace = .2 <= row["mean_speed_mps"] <= .6
    clear = (row["mean_mid_swing_clearance_m"] or 0.) >= .05
    return (row["fall_cause"] is None, rate / yaw >= .5, at_pace and clear,
            -abs(rate - yaw), row["end_s"], row["catches"])


def fixed_yaw_summary(rig, out, name, report, traces, clearance_by_run, seed_count):
    from PIL import Image

    panels, selections = [], []
    report["fixed_yaw"] = {}
    for group, (direction, yaw) in enumerate((("straight", 0.), ("left", .1), ("right", -.1))):
        start = group * seed_count
        stop = start + seed_count
        rows = report["runs"][start:stop]
        rates = [row["mean_yaw_rate_rad_s"] for row in rows]
        samples = [sample for run in clearance_by_run[start:stop] for sample in run]
        summary = dict(command_rad_s=yaw, seeds=len(rows),
                       falls=sum(row["fall_cause"] is not None for row in rows),
                       mean_yaw_rad_s=mean(rates), mean_abs_yaw_rad_s=mean(map(abs, rates)),
                       clearance_cm=100 * mean(samples) if samples else None,
                       speed_mps=mean(row["mean_speed_mps"] for row in rows))
        summary["passed"] = (summary["falls"] == 0
                             and (yaw == 0 or summary["mean_yaw_rad_s"] / yaw >= .5)
                             and summary["clearance_cm"] is not None and summary["clearance_cm"] >= 5.
                             and .2 <= summary["speed_mps"] <= .6)
        report["fixed_yaw"][direction] = summary
        panels.append(track_image(rig, rows, traces[start:stop],
                                  title=f"{direction.title()} pelvis tracks ({yaw:+.2f} rad/s)"))
        if yaw:
            best = max(rows, key=turn_replay_rank)
            replay_name = f"{name}-best-{direction}"
            selections.append((replay_name, start + best["seed"]))
            summary.update(replay=replay_name, replay_seed=best["seed"])
    panel_width, panel_height = panels[0].size
    track = Image.new("RGB", (panel_width, panel_height * len(panels)), "#ffffff")
    for index, panel in enumerate(panels):
        track.paste(panel, (0, index * panel_height))
    track.save(out / report["track_plot"])
    return selections


def yaw_trace(frames):
    poses = np.stack([frame["q"] for frame in frames])
    t = np.array([frame["t"] for frame in frames])
    w, x, y, z = poses[:, 3:7].T
    yaw = np.unwrap(np.arctan2(2. * (w * z + x * y), 1. - 2. * (y * y + z * z)))
    return poses, t, yaw - yaw[0]


def yaw_tick_rows(seed, command, frames, ticks):
    _, t, heading = yaw_trace(frames)
    tick_times = np.array([0., *(tick["t_s"] for tick in ticks)])
    heading = np.interp(tick_times, t, heading)
    rates = np.divide(np.diff(heading), np.diff(tick_times), out=np.zeros(len(ticks)),
                      where=np.diff(tick_times) > 0)
    for tick, angle, rate in zip(ticks, heading[1:], rates, strict=True):
        yield dict(seed=seed, command_rad_s=command, achieved_yaw_rad_s=rate, heading_change_rad=angle,
                   heading_drift_rad=angle - command * tick["t_s"],
                   yaw_kernel=np.exp(-((tick["filtered_yaw_rad_s"] - command) ** 2) / .10), **tick)


def steering_metrics(world, frames):
    poses, t, turn = yaw_trace(frames)
    command = float(world.yaw_command[0])
    error = (turn - command * t + np.pi) % (2 * np.pi) - np.pi
    distance = float(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum())
    duration = max(float(t[-1]), DT)
    mean_rate = float(turn[-1] / duration)
    target = command * (t[1:] + t[:-1]) / 2
    direction = np.column_stack((np.cos(target), np.sin(target)))
    forward_speed = float((np.diff(poses[:, :2], axis=0) * direction).sum() / duration)
    left, right = [mean(strides) if strides else None for strides in world.strides]
    result = dict(yaw_command_rad_s=command, mean_yaw_rate_rad_s=mean_rate,
                heading_rmse_rad=float(np.sqrt(np.mean(error ** 2))), final_heading_error_rad=float(error[-1]),
                turn_radius_m=distance / abs(turn[-1]) if abs(turn[-1]) >= .1 else None,
                commanded_turn_radius_m=float(world.command[0]) / abs(command) if command else None,
                path_length_m=distance, end_y_m=float(poses[-1, 1]), mean_speed_mps=forward_speed,
                mean_left_stride_m=left, mean_right_stride_m=right,
                right_minus_left_stride_m=right - left if right is not None and left is not None else None)
    if world.m4c:
        widths = world.step_widths[int(command > 0)] if command else []
        result["mean_outside_touchdown_width_m"] = mean(widths) if widths else None
    return result


def track_image(rig, rows, traces, *, title="Pelvis tracks"):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (910, 650), "#ffffff")
    draw = ImageDraw.Draw(image)
    label = ImageFont.load_default(size=16)
    heading = ImageFont.load_default(size=24)
    colors = ("#36454f", "#995008", "#115caa", "#5a70ae", "#ad650c", "#a33631", "#177669", "#77746a")
    origin_x, origin_y, scale = 330., 320., 60.

    def pixels(x, y):
        return (origin_x + scale * x, origin_y - scale * y)

    low, high = rig.floor_xy - rig.floor_half_size, rig.floor_xy + rig.floor_half_size
    draw.rectangle((pixels(low[0], high[1]), pixels(high[0], low[1])), fill="#f1f5f2", outline="#343d37", width=2)
    for tick in range(-4, 5):
        draw.line((pixels(tick, low[1]), pixels(tick, high[1])), fill="#c9d3ce")
        draw.line((pixels(low[0], tick), pixels(high[0], tick)), fill="#c9d3ce")
        draw.text(pixels(tick, low[1] - .25), str(tick), fill="#27322e", anchor="mt", font=label)
        draw.text(pixels(low[0] - .2, tick), str(tick), fill="#27322e", anchor="rm", font=label)
    draw.text((90, 26), title, fill="#20302a", font=heading)
    draw.text((origin_x, 610), "World x (m)", fill="#27322e", anchor="mt", font=label)
    draw.text((22, 60), "World y (m)", fill="#27322e", font=label)
    draw.text((596, 78), "Seed / yaw command", fill="#27322e", font=label)
    for index, (color, row, trace) in enumerate(zip(colors, rows, traces, strict=True)):
        xy = [pixels(*frame["q"][:2]) for frame in trace[::10]]
        xy.append(pixels(*trace[-1]["q"][:2]))
        draw.line(xy, fill=color, width=3)
        px, py = xy[-1]
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=color, outline="#ffffff")
        legend_y = 112 + 35 * index
        draw.line((596, legend_y + 9, 620, legend_y + 9), fill=color, width=3)
        draw.text((632, legend_y), f"{row['seed']}   {row['yaw_command_rad_s']:+.2f} rad/s", fill="#27322e", font=label)
    px, py = pixels(*traces[0][0]["q"][:2])
    draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill="#ffffff", outline="#27322e", width=2)
    draw.text((596, 420), "Open circle  Start", fill="#27322e", font=label)
    draw.text((596, 447), "Filled circle  End", fill="#27322e", font=label)
    return image


def publish(rig, out, name, frames, caption, frame_dt, *, follow=False):
    # The v4 replay helper expects one pose per 12 ms.
    sys.path[:0] = [str(HERE.parent / "v4"), str(HERE.parents[1])]
    import step_event

    step_event.OUT = out
    if abs(step_event.TICK / frame_dt - round(step_event.TICK / frame_dt)) < 1e-9:
        trace = frames[::round(step_event.TICK / frame_dt)]
    else:
        trace = []
        v = np.empty(rig.model.nv)
        for t in np.arange(0., (len(frames) - 1) * frame_dt + 1e-9, step_event.TICK):
            index = min(int(t / frame_dt), len(frames) - 2)
            before, after = frames[index:index + 2]
            q = np.array(before["q"], dtype=np.float64)
            mujoco.mj_differentiatePos(rig.model, v, frame_dt, q, np.asarray(after["q"], dtype=np.float64))
            mujoco.mj_integratePos(rig.model, q, v, t - index * frame_dt)
            trace.append(dict(q=q, t=t, caps_N=before["caps_N"]))
    if follow:
        publish_following(rig, out / name, trace, caption, step_event.TICK, step_event.HOLD_FRAMES)
    else:
        step_event.publish(SimpleNamespace(m=rig.model, model_path=MODEL), name, trace, caption)


def publish_following(rig, path, trace, caption, frame_dt, hold_frames):
    from PIL import Image, ImageDraw

    trace = trace + [trace[-1]] * hold_frames
    poses = np.stack([frame["q"] for frame in trace])
    times = np.arange(len(poses)) * frame_dt
    data = mujoco.MjData(rig.model)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance, camera.azimuth, camera.elevation = 3.1, -110., -8.
    images = []
    stride = 3
    with mujoco.Renderer(rig.model, width=540, height=540) as renderer:
        for q, t in zip(poses[::stride], times[::stride], strict=True):
            data.qpos[:] = q
            mujoco.mj_forward(rig.model, data)
            camera.lookat[:] = (*data.xpos[rig.rider, :2], .88)
            renderer.update_scene(data, camera=camera)
            frame = Image.fromarray(renderer.render())
            ImageDraw.Draw(frame).text((10, 10), f"{min(t, trace[-1]['t']):.2f} s", fill="white")
            images.append(frame)
    images[0].save(path.parent / f"{path.name}.gif", save_all=True, append_images=images[1:],
                   duration=round(1000 * frame_dt * stride), loop=0)
    (path.parent / f"{path.name}.gif.txt").write_text(caption + "\n", encoding="utf-8")
    np.savez_compressed(path.parent / f"{path.name}.qpos.npz", qpos=poses, t=times,
                        caption=caption, model=str(MODEL))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--zero-action", action="store_true")
    mode.add_argument("--parity-only", action="store_true")
    parser.add_argument("--name", default="replay")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--m3", action="store_true", help="20 s robustness environment")
    variants.add_argument("--m4", action="store_true", help="20 s steering environment")
    variants.add_argument("--m4b", action="store_true", help="swing placement and turn-command curriculum")
    variants.add_argument("--m4c", action="store_true", help="loaded-hip turning with per-direction curriculum")
    parser.add_argument("--m4c-gate", action="store_true", help="replay eight seeds each at 0 and ±0.1 rad/s")
    parser.add_argument("--device", default="cpu", help="Warp device for parity")
    parser.add_argument("--envs", type=int, default=2, help="worlds for parity")
    parser.add_argument("--steps", type=int, default=50, help="policy steps per parity world")
    args = parser.parse_args()
    if args.envs < 1 or args.steps < 5:
        parser.error("--envs must be positive and --steps must be at least 5")
    if Path(args.name).name != args.name or args.name in ("", ".", ".."):
        parser.error("--name must be one directory name")
    if args.m4c_gate and not (args.m4c and args.checkpoint):
        parser.error("--m4c-gate requires --m4c and --checkpoint")
    torch.set_num_threads(1)
    if args.parity_only:
        if not parity(args.device, args.envs, args.steps, m3=args.m3, m4=args.m4, m4b=args.m4b, m4c=args.m4c):
            raise SystemExit(1)
    else:
        with torch.inference_mode():
            replay(args.checkpoint, args.name, m3=args.m3, m4=args.m4, m4b=args.m4b, m4c=args.m4c,
                   m4c_gate=args.m4c_gate)


if __name__ == "__main__":
    main()
