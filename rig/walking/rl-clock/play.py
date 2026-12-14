"""Check simulator parity or replay a clock-policy checkpoint in CPU MuJoCo."""

import argparse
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
from rsl_rl.models import MLPModel

from env import (
    ACTION_SCALE, BACK_ANGLE, BACK_HOLD_ANGLE, CONTACT_N, DECIMATION, DT, EPISODE_STEPS,
    FALL_CAUSES, HERE, HOLD_STEPS, LIFTOFF_CLEARANCE_M, M3_COMMAND_MIN, M3_COMMAND_SPAN,
    M3_EDGE_X, M3_EPISODE_STEPS,
    MODEL, PERIOD_S, POLICY_DT, SWING_RATIO, TILT_COS,
    ClockEnv, IterationMetrics, Observation, PushSchedule, Rig, reward_terms,
)
from train import training_config


class CpuWorld:
    def __init__(self, rig, q, v, command, *, m3=False, push_seed=None):
        self.rig = rig
        self.m3 = m3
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
            self.action, torch.tensor([self.steps]), self.command,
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
        lean = np.arctan2(-pole_axis[:, 0], pole_axis[:, 2])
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
            side = int(landings[np.argmax(self.loads[landings])])
            if not self.catches or self.catches[-1]["side"] != side:
                self.catches.append(dict(t_s=t, side=side))
        self.airborne[grounded] = False

    def frame(self):
        return dict(q=self.data.qpos.copy(), t=float(self.data.time), caps_N=self.loads.copy())

    def step(self, action, frames=None):
        r, d = self.rig, self.data
        last_action = self.action
        self.action = action.reshape(1, -1).clamp(-1, 1)
        lo, hi = r.model.actuator_ctrlrange.T
        d.ctrl[:] = np.clip(r.ctrl0 + ACTION_SCALE * self.action[0].numpy(), lo, hi)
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
        return reward_terms(
            torch.tensor([self.steps]), self.command, torch.tensor([d.qvel[r.base_dof]], dtype=torch.float32),
            torch.tensor(self.loads[None] / r.weight, dtype=torch.float32),
            torch.tensor(tip_v[None, :, :2], dtype=torch.float32),
            torch.tensor([d.xmat[r.rider, 8]], dtype=torch.float32),
            torch.tensor([d.xpos[r.rider, 2] - r.floor_z - r.height], dtype=torch.float32),
            torch.tensor(d.actuator_force[None], dtype=torch.float32),
            torch.tensor(d.qvel[None, r.dadr], dtype=torch.float32),
            self.action - last_action, torch.tensor([float(not self.cause)]),
            clearance=torch.tensor((d.geom_xpos[r.tips, 2] - r.radii - r.floor_z)[None],
                                   dtype=torch.float32) if self.m3 else None,
        )


def parity(device, count, steps, *, m3=False):
    """Compare identical seeded states/actions over a short contact-rich rollout."""
    env = ClockEnv(count, device, m3=m3)
    r = env.rig
    rng = torch.Generator().manual_seed(137)
    sample = r.reset_sample(rng, count, torch.device("cpu"), m3=m3)
    env.reset(torch.ones(count, dtype=torch.bool, device=env.device),
              sample=tuple(a.to(env.device) for a in sample))
    native = [CpuWorld(r, q.numpy(), v.numpy(), c, m3=m3) for q, v, c in zip(*sample, strict=True)]
    if m3:
        # Apply one scheduled pulse early enough for a short paired rollout.
        env.pushes.next_step.fill_(10)
    errors = dict(qpos=0., base_xyz_m=0., qvel=0., obs=0.)
    settled = dict(qvel=0., obs=0.)
    settle_steps = 5
    mismatches = 0
    actions = .03 * torch.randn((steps, count, r.model.nu), generator=rng)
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
    action = torch.zeros_like(env.last_action)
    native_q0 = q0[0].cpu().numpy() if env.m3 else r.q0
    native = CpuWorld(r, native_q0, np.zeros(r.model.nv), .35, m3=env.m3)
    drift = torch.zeros((), device=env.device)
    steps = round(1 / (DECIMATION * DT))
    for _ in range(steps):
        _, _, done, _ = env.step(action, auto_reset=False)
        native.step(torch.zeros_like(native.action))
        drift = torch.maximum(drift, (wp.to_torch(env.data.qpos) - q0).abs().max())
    return dict(duration_s=1., warp_survived=int((~done).sum()), warp_max_qpos_drift=float(drift),
                native_survived=native.cause == 0,
                native_final_qpos_drift=float(np.max(abs(native.data.qpos - native_q0))))


def replay(ckpt, name, *, m3=False):
    r = Rig()
    actor = None
    rows, traces = [], []
    metrics = IterationMetrics("cpu", m3=m3)
    episode_steps = M3_EPISODE_STEPS if m3 else EPISODE_STEPS
    all_clearance = []
    phases = np.zeros((4, 3))
    checkpoint_iteration = None
    started = perf_counter()
    seed_count = 8
    for seed in range(seed_count):
        rng = torch.Generator().manual_seed(seed)
        q, v, command = r.reset_sample(rng, 1, torch.device("cpu"), noisy=ckpt is not None, m3=m3)
        if m3:
            # Use one seeded draw per speed band so every checkpoint covers the command range.
            command = M3_COMMAND_MIN + (seed * M3_COMMAND_SPAN + command - M3_COMMAND_MIN) / seed_count
        world = CpuWorld(r, q[0].numpy(), v[0].numpy(), command[0], m3=m3,
                         push_seed=seed + 1000 if m3 else None)
        if ckpt and actor is None:
            cfg = training_config()
            actor_cfg = dict(cfg["actor"])
            actor_cfg.pop("class_name")
            actor = MLPModel(world.obs(), cfg["obs_groups"], "actor", r.model.nu, **actor_cfg)
            saved = torch.load(ckpt, map_location="cpu", weights_only=True)
            checkpoint_iteration = (saved.get("infos") or {}).get("completed_updates", saved["iter"])
            actor.load_state_dict(saved["actor_state_dict"])
            actor.eval()
        frames = [world.frame()]
        while not world.cause and not world.floor_end and world.steps < episode_steps:
            cmd = actor(world.obs()) if actor is not None else torch.zeros_like(world.action)
            terms = world.step(cmd, frames)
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
            rows[-1].update(
                start_x_m=float(q[0, 0]), end_x_m=float(world.data.xpos[r.rider, 0]),
                termination=FALL_CAUSES[world.cause] if world.cause else "floor_end" if world.floor_end else "timeout",
                pushes=world.push_events, mid_swing_samples=len(world.mid_swing_clearance),
                mean_mid_swing_clearance_m=mean(world.mid_swing_clearance) if world.mid_swing_clearance else None,
            )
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
    (out / "replay.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)

    if m3:
        caption = (f"Seed {best['seed']} made {best['catches']} alternating catches in {best['end_s']:.2f} seconds "
                   f"with a {best['command_mps']:.2f} m/s command and {len(best['pushes'])} pushes.")
    elif ckpt:
        caption = f"Seed {best['seed']} made {best['catches']} alternating catches in {best['end_s']:.2f} seconds."
    else:
        caption = f"With zero action, the unpushed mount held for {best['end_s']:.2f} seconds."
    publish(r, out, name, traces[best["seed"]], caption, DT, follow=m3)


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
    parser.add_argument("--m3", action="store_true", help="20 s robustness environment")
    parser.add_argument("--device", default="cpu", help="Warp device for parity")
    parser.add_argument("--envs", type=int, default=2, help="worlds for parity")
    parser.add_argument("--steps", type=int, default=50, help="policy steps per parity world")
    args = parser.parse_args()
    if args.envs < 1 or args.steps < 5:
        parser.error("--envs must be positive and --steps must be at least 5")
    if Path(args.name).name != args.name or args.name in ("", ".", ".."):
        parser.error("--name must be one directory name")
    torch.set_num_threads(1)
    if args.parity_only:
        if not parity(args.device, args.envs, args.steps, m3=args.m3):
            raise SystemExit(1)
    else:
        with torch.inference_mode():
            replay(args.checkpoint, args.name, m3=args.m3)


if __name__ == "__main__":
    main()
