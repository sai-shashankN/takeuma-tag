"""Check sagittal reflection on the frozen rig without training."""

import argparse
import json
from pathlib import Path
from statistics import mean
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

from env import DT, MODEL, ClockEnv, Rig
import env_mirror as env
import warp as wp
from mirror import POLAR, mirror, mirror_maps
from play import steering_metrics
from play_mirror import MirrorWorld
from rsl_rl.utils import resolve_class
from train_mirror import mirror_config, load_warm_start
from play import publish_following

def dof_names(model):
    pose = ["base_x", "base_y", "base_z", "base_qw", "base_qx", "base_qy", "base_qz"]
    velocity = ["base_vx", "base_vy", "base_vz", "base_wx", "base_wy", "base_wz"]
    for joint in range(1, model.njnt):
        name = model.joint(joint).name
        assert model.jnt_qposadr[joint] == len(pose) and model.jnt_dofadr[joint] == len(velocity)
        pose.append(name)
        velocity.append(name)
    return pose, velocity


def physics_report(rig):
    model = rig.model
    qmap, vmap, amap = mirror_maps(model)
    q = .5 * (rig.q0 + mirror(rig.q0, qmap))
    mujoco.mj_normalizeQuat(model, q)
    assert np.array_equal(q, mirror(q, qmap))
    ctrl = .5 * (rig.ctrl0 + mirror(rig.ctrl0, amap))
    left, right = [[model.body(side + "_" + suffix).id for suffix in ("pole", "foot", "hand")]
                   for side in ("left", "right")]
    data, reflected = [mujoco.MjData(model) for _ in range(2)]
    for world in (data, reflected):
        world.qpos[:] = q
        world.ctrl[:] = ctrl
        mujoco.mj_forward(model, world)
    qerrors, verrors, dof_errors = [], [], []
    pose_trace, snapshots, pole_errors = [], [], []
    scripted = np.zeros_like(ctrl)
    scripted[rig.hip_pitch] = .015
    for step in range(round(.5 / DT) + 1):
        tangent = np.empty(model.nv)
        mujoco.mj_differentiatePos(model, tangent, 1., mirror(data.qpos, qmap), reflected.qpos)
        dof_errors.append(tangent)
        qerrors.append(np.abs(reflected.qpos - mirror(data.qpos, qmap)))
        verrors.append(np.abs(reflected.qvel - mirror(data.qvel, vmap)))
        mujoco.mj_kinematics(model, data)
        mujoco.mj_kinematics(model, reflected)
        a = data.xmat[left].reshape(-1, 3, 3)
        b = reflected.xmat[right].reshape(-1, 3, 3)
        rotations = b @ (a * POLAR[:, None] * POLAR).transpose(0, 2, 1)
        angles = np.arccos(np.clip((np.trace(rotations, axis1=1, axis2=2) - 1.) / 2., -1., 1.))
        pole_errors.append(np.column_stack((
            np.linalg.norm(reflected.xpos[right] - data.xpos[left] * POLAR, axis=1), angles)))
        pose_trace.append(dict(q=data.qpos.copy(), t=float(data.time)))
        if step in (0, round(.5 / DT)):
            snapshots.append(data.qpos.copy())
        if step < round(.5 / DT):
            data.ctrl[:] = ctrl + np.sin(2 * np.pi * step * DT) * scripted
            reflected.ctrl[:] = mirror(data.ctrl, amap)
            for world in (data, reflected):
                mujoco.mj_step(model, world)
    pose_names, velocity_names = dof_names(model)
    body_max = np.max(pole_errors, axis=0)
    body_start = pole_errors[0]
    errors = np.asarray(dof_errors)
    window = round(.1 / DT)
    peak = np.abs(errors).max(axis=0)
    first = np.sqrt(np.mean(errors[:window] ** 2, axis=0))
    last = np.sqrt(np.mean(errors[-window:] ** 2, axis=0))
    dofs = {
        name: dict(peak=float(p), first_rms=float(f), last_rms=float(l),
                   growth=float(l / f) if f else (0. if l == 0 else None),
                   passed=bool(p <= 1e-4 and l <= 3 * f),
                   stop_owner=bool(p > 1e-4 and l >= 10 * f))
        for name, p, f, l in zip(velocity_names, peak, first, last, strict=True)
    }
    joints = velocity_names[6:]
    wrist_joints = [name for name in joints if "_wrist_" in name]
    gated_joints = [name for name in joints if name not in wrist_joints]
    assert len(gated_joints) == 18 and len(wrist_joints) == 4
    report = dict(
        threshold=1e-4,
        passed=all(dofs[name]["passed"] for name in gated_joints),
        stop_owner=[name for name in gated_joints if dofs[name]["stop_owner"]],
        joints={name: dofs[name] for name in gated_joints},
        wrists={name: dofs[name] for name in wrist_joints},
        base={name: {key: value for key, value in dofs[name].items() if key not in ("passed", "stop_owner")}
              for name in velocity_names[:6]},
        pose_by_dimension=dict(zip(pose_names, np.max(qerrors, axis=0).tolist(), strict=True)),
        velocity_by_dimension=dict(zip(velocity_names, np.max(verrors, axis=0).tolist(), strict=True)),
        bodies={name: dict(start_translation_m=body_start[i, 0], start_rotation_rad=body_start[i, 1],
                           max_translation_m=body_max[i, 0], max_rotation_rad=body_max[i, 1])
                for i, name in enumerate(("pole", "foot", "hand"))},
    )
    return report, pose_trace, snapshots


def save_stills(rig, snapshots, out):
    data = mujoco.MjData(rig.model)
    sheet = Image.new("RGB", (1080, 1068), "white")
    draw = ImageDraw.Draw(sheet)
    with mujoco.Renderer(rig.model, width=540, height=500) as renderer:
        for row, pose in enumerate(snapshots):
            data.qpos[:] = pose
            mujoco.mj_forward(rig.model, data)
            for column, (side, azimuth) in enumerate((("Left", 65.), ("Right", -65.))):
                camera = mujoco.MjvCamera()
                camera.type = mujoco.mjtCamera.mjCAMERA_FREE
                camera.lookat[:] = (0., 0., .95)
                camera.azimuth, camera.elevation, camera.distance = azimuth, -8., 3.4
                renderer.update_scene(data, camera=camera)
                y = row * 534
                sheet.paste(Image.fromarray(renderer.render()), (column * 540, y + 34))
                draw.text((column * 540 + 16, y + 10), f"{side} view, {row * .5:.2f} s", fill="black")
    sheet.save(out / "mirror-gate-stills.png")


def count_resets(world):
    samples = []
    remaining = 10_000
    while remaining:
        count = min(99 if len(samples) % 2 == 0 else 98, remaining)
        mask = torch.arange(world.num_envs) < count
        world.reset(mask)
        samples.append(world.yaw_command[mask].clone())
        remaining -= count
    values, counts = torch.cat(samples).unique(return_counts=True)
    expected = values.new_tensor([-env.YAW_CMD, env.YAW_CMD])
    labels = ("-0.10", "+0.10") if torch.equal(values, expected) else tuple(map(str, values.tolist()))
    return dict(zip(labels, counts.tolist(), strict=True))


def assist_table():
    steps = torch.arange(round(env.PERIOD_S / env.POLICY_DT))
    action = torch.zeros((len(steps), 3))
    action[:, 2] = 1.
    offsets = [env.placement_offsets(steps, torch.full_like(steps, yaw, dtype=torch.float32), action)[1]
               for yaw in (.1, -.1)]
    assert torch.equal(offsets[0], -offsets[1])
    return [dict(t_s=step * env.POLICY_DT, positive=plus, negative=minus)
            for step, (plus, minus) in enumerate(zip(*(x.tolist() for x in offsets), strict=True))]


def transition_report(world):
    r, d = world.rig, world.data
    qmap, vmap, amap = mirror_maps(r.model)
    reflect = world.reflection
    rng = torch.Generator().manual_seed(48)
    q, v, speed = r.reset_sample(rng, world.num_envs, "cpu", m3=True)
    q[1] = torch.as_tensor(mirror(q[0].numpy(), qmap))
    v[1] = torch.as_tensor(mirror(v[0].numpy(), vmap))
    speed[1] = speed[0]
    world.reset(torch.arange(world.num_envs) < 2, sample=(q, v, speed))
    world.yaw_command[:2] = torch.tensor([.1, -.1])
    world.phase_offset[:2] = torch.tensor([0, env.HALF_CYCLE_STEPS])
    world.episode_length_buf[:2] = round(1.2 / env.POLICY_DT)
    world.pushes = None
    env.mjw.forward(world.model, d)
    world.contacts()
    # Apply a reflected pair of world-frame forces for the whole transition trace.
    wp.to_torch(d.xfrc_applied)[:2, r.rider, :2] = torch.tensor([[12., 10.], [12., -10.]])
    motion = torch.empty((world.num_envs, world.num_actions))
    term_names = [*env.REWARD_TERMS, "clearance", "yaw"]
    rows, obs_errors, servo_error = [], [], 0.
    for step in range(round(.5 / env.POLICY_DT)):
        before = world.get_observations()["policy"][:2]
        obs_errors.append((reflect.observation(before[0]) - before[1]).abs().tolist())
        motion.zero_()
        motion[0].uniform_(-.15, .15, generator=rng)
        motion[1] = reflect.action(motion[0])
        torch.testing.assert_close(reflect.action(motion[1]), motion[0], rtol=0, atol=0)
        torch.testing.assert_close(reflect.observation(reflect.observation(before[0])), before[0],
                                   rtol=0, atol=1e-7)
        next_obs, reward, done, extra = world.step(motion, auto_reset=False)
        control = wp.to_torch(d.ctrl)[:2]
        servo_error = max(servo_error, float((reflect.servo(control[0]) - control[1]).abs().max()))
        axes = wp.to_torch(d.xmat)[:2, r.poles, :, 2]
        forward = torch.nn.functional.normalize(wp.to_torch(d.xmat)[:2, r.rider, :2, 0], dim=-1)
        lean = torch.atan2(-(axes[:, :, :2] * forward[:, None]).sum(-1), axes[:, :, 2])
        rows.append(dict(t_s=(step + 1) * env.POLICY_DT,
                         rewards=dict(zip(term_names, extra["reward_terms"][:2].T.tolist(), strict=True)),
                         total_reward=reward[:2].tolist(), done=done[:2].tolist(),
                         fall_cause=extra["fall_cause"][:2].tolist(),
                         lean=[lean[0].tolist(), lean[1].flip(0).tolist()],
                         dwell=[wp.to_torch(world.dwell)[0].tolist(),
                                wp.to_torch(world.dwell)[1].flip(0).tolist()]))
    after = next_obs["policy"][:2]
    obs_errors.append((reflect.observation(after[0]) - after[1]).abs().tolist())
    names, _ = dof_names(r.model)
    joints = [r.model.actuator(i).name for i in range(r.model.nu)]
    features = [f"{feature}_{axis}" for feature in ("gravity", "angular_velocity", "body_velocity") for axis in "xyz"]
    features += [f"{feature}_{joint}" for feature in ("q_offset", "qvel", "action") for joint in joints]
    features += ["left_phase_sin", "right_phase_sin", "left_phase_cos", "right_phase_cos",
                 "left_clearance", "right_clearance", "left_tip_x", "right_tip_x", "speed_cmd", "yaw_cmd",
                 "heading_error_sin", "heading_error_cos", "left_pitch_action", "right_pitch_action",
                 "inherited_yaw_action", "bilateral_action", "hip_heading_action", "step_length_action"]
    pos = wp.to_torch(d.qpos)[:2].numpy()
    return dict(rows=rows, start_episode_clock_s=1.2, max_ctrl_error=servo_error,
                max_obs_by_dimension=dict(zip(features, np.max(obs_errors, axis=0).tolist(), strict=True)),
                final_qpos_by_dimension=dict(zip(names, np.abs(mirror(pos[0], qmap) - pos[1]).tolist(), strict=True)),
                max_reward_error={name: max(abs(a - b) for a, b in (row["rewards"][name] for row in rows))
                                  for name in term_names},
                same_outcomes=all(row["done"][0] == row["done"][1] and row["fall_cause"][0] == row["fall_cause"][1]
                                  for row in rows))


@torch.inference_mode()
def probe_seed(work):
    checkpoint, seed, yaw = work
    torch.set_num_threads(1)
    rig = Rig()
    q, v, speed = rig.reset_sample(torch.Generator().manual_seed(seed), 1, "cpu", m3=True)
    speed = env.M3_COMMAND_MIN + (seed * env.M3_COMMAND_SPAN + speed - env.M3_COMMAND_MIN) / 8
    cfg = mirror_config()
    actor_class, actor_cfg = resolve_class(cfg["actor"])
    actor = None
    results = {}
    for label, channel, value in (("baseline", None, 0.), ("assist_off", 2, 0.),
                                  ("hip_heading", 4, 1.), ("step_length", 5, 1.),
                                  ("combined_quarter", None, .25), ("combined_half", None, .5),
                                  ("combined", None, 1.)):
        world = MirrorWorld(rig, q[0].numpy(), v[0].numpy(), speed[0], m4c=True,
                            yaw_command=yaw, push_seed=seed + 1000)
        if actor is None:
            actor = actor_class(world.obs(), cfg["obs_groups"], "actor", world.num_actions, **actor_cfg)
            source = torch.load(checkpoint, map_location="cpu", weights_only=True)
            load_warm_start(actor, source["actor_state_dict"])
            actor.eval()
        frames = [world.frame()]
        while not world.cause and not world.floor_end and world.steps < env.M3_EPISODE_STEPS:
            action = actor(world.obs())
            if channel is not None:
                action[:, rig.model.nu + channel] = value
            elif label.startswith("combined"):
                action[:, -2:] = value
            world.step(action, frames)
        results[label] = dict(fall=bool(world.cause), end_s=world.steps * env.POLICY_DT,
                              **steering_metrics(world, frames))
    return dict(seed=seed, yaw=yaw, cases=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--probe", type=Path, help="M4b warm-start checkpoint for the authority ablation")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.probe:
        from multiprocessing import get_context

        cases = [(args.probe, seed, yaw) for yaw in (.1, -.1) for seed in range(8)]
        with ProcessPoolExecutor(8, mp_context=get_context("spawn")) as pool:
            rows = list(pool.map(probe_seed, cases))
        for yaw in (.1, -.1):
            group = [row["cases"] for row in rows if row["yaw"] == yaw]
            for name in group[0]:
                rates = [cases[name]["mean_yaw_rate_rad_s"] for cases in group]
                delta = [rate - cases["baseline"]["mean_yaw_rate_rad_s"] for rate, cases in zip(rates, group)]
                print(yaw, name, mean(rates), mean(delta), sum(cases[name]["fall"] for cases in group))
        (args.out / "authority.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
        return
    rig = Rig()
    physical, trace, snapshots = physics_report(rig)
    (args.out / "physical.json").write_text(json.dumps(physical, indent=2) + "\n")
    if args.render:
        caption = "Both mirror-test worlds follow a symmetric hip-pitch pulse for half a second."
        publish_following(rig, args.out / "mirror-physics", trace[::6], caption, 6 * DT, hold_frames=0)
        if physical["stop_owner"]:
            save_stills(rig, snapshots, args.out)
    if physical["stop_owner"]:
        raise SystemExit(f"STOP-OWNER: {', '.join(physical['stop_owner'])}")
    world = env.ClockEnv(100, "cpu", seed=0, m4c=True)
    software = dict(histogram=count_resets(world), hip_assist=assist_table(), transitions=transition_report(world))
    (args.out / "software.json").write_text(json.dumps(software, indent=2, allow_nan=False) + "\n")
    print("Physical PASS:", physical["passed"], "histogram:", software["histogram"])
    print("Reward residuals:", software["transitions"]["max_reward_error"])


if __name__ == "__main__":
    main()
