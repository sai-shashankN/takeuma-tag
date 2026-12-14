"""Replay frozen straight-gait mean actions while perturbing one signed steering input."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from statistics import mean

import mujoco
import numpy as np
import torch
from rsl_rl.utils import resolve_class

import env_mirror as env
from play import publish, publish_following
from play_mirror import MirrorWorld
from train_mirror import load_warm_start, mirror_config
from yaw_sym_check import physics_report, save_stills

DURATION = 10.
WINDOW_START = 2.
SPEED_COMMAND = .35
CHANNELS = ("hip-yaw", "shoulder-yaw", "step-length")
SCALES = (1., .5)


def initial_world(rig, seed):
    q, v, _ = rig.reset_sample(torch.Generator().manual_seed(seed), 1, "cpu", m3=True)
    return MirrorWorld(rig, q[0].numpy(), v[0].numpy(), SPEED_COMMAND, yaw_command=0., m4c=True)


def run(world, actor=None, frozen_actions=None, channel=None, delta=0., render=False, baseline_yaw=None):
    rig = world.rig
    steps = round(DURATION / env.POLICY_DT)
    frames = [world.frame()] if render else None
    actions = []
    heading = [np.arctan2(world.data.xmat[rig.rider, 3], world.data.xmat[rig.rider, 0])]
    for i in range(steps):
        action = actor(world.obs()) if actor is not None else frozen_actions[i]
        if actor is not None:
            actions.append(action.clone())
        offset = np.zeros(rig.model.nu)
        if channel in ("hip-yaw", "step-length"):
            tick = torch.tensor([i])
            load = torch.as_tensor(world.loads[None] / rig.weight, dtype=torch.float32)
            hip = torch.tensor([delta if channel == "hip-yaw" else 0.])
            length = torch.tensor([delta if channel == "step-length" else 0.])
            pitch, yaw = env.steering_authority_offsets(tick, tick, load, hip, length)
            offset[rig.hip_pitch], offset[rig.hip_yaw] = pitch[0].numpy(), yaw[0].numpy()
        world.step(action, frames, ctrl_offset=offset)
        rot = world.data.xmat[rig.rider]
        heading.append(np.arctan2(rot[3], rot[0]))
        if world.cause or world.floor_end:
            break
    yaw = np.unwrap(heading)
    start = round(WINDOW_START / env.POLICY_DT)
    elapsed = float(world.data.time)
    rate = float((yaw[-1] - yaw[start]) / (elapsed - WINDOW_START)) if len(yaw) > start + 1 else None
    reference = (float((np.interp(elapsed, np.arange(len(baseline_yaw)) * env.POLICY_DT, baseline_yaw)
                        - baseline_yaw[start]) / (elapsed - WINDOW_START))
                 if baseline_yaw is not None and rate is not None else None)
    row = dict(yaw_rad_s=rate, baseline_yaw_rad_s=reference,
               delta_yaw_rad_s=rate - reference if reference is not None else None, complete=world.steps == steps and not world.cause and not world.floor_end,
               time_s=elapsed, fall=env.FALL_CAUSES[world.cause] or None, floor_end=world.floor_end)
    return row, actions, frames, yaw


@torch.inference_mode()
def probe(work):
    seed, checkpoint, render_case = work
    torch.set_num_threads(1)
    rig = env.Rig()
    assert all(mujoco.mj_name2id(rig.model, mujoco.mjtObj.mjOBJ_ACTUATOR,
                                side + "_shoulder_yaw") == -1 for side in ("left", "right"))
    world = initial_world(rig, seed)
    cfg = mirror_config()
    cls, options = resolve_class(cfg["actor"])
    actor = cls(world.obs(), cfg["obs_groups"], "actor", world.num_actions, **options)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    load_warm_start(actor, saved["actor_state_dict"])
    actor.eval()
    baseline, actions, _, baseline_yaw = run(world, actor=actor)
    if not baseline["complete"]:
        return dict(seed=seed, baseline=baseline, cases={})
    if render_case is not None:
        channel, delta = render_case
        outcome, _, frames, _ = run(initial_world(rig, seed), frozen_actions=actions,
                                    channel=channel, delta=delta, render=True, baseline_yaw=baseline_yaw)
        return outcome, frames
    cases = {}
    for channel in CHANNELS:
        cases[channel] = {}
        for delta in (1., -1., .5, -.5):
            measured = (run(initial_world(rig, seed), frozen_actions=actions, channel=channel, delta=delta,
                            baseline_yaw=baseline_yaw)[0] if channel != "shoulder-yaw" else
                        dict(baseline, baseline_yaw_rad_s=baseline["yaw_rad_s"], delta_yaw_rad_s=0.))
            cases[channel][delta] = measured
    return dict(seed=seed, baseline=baseline, cases=cases)


def summarize(rows):
    results = {}
    for channel in CHANNELS:
        results[channel] = {}
        for scale in SCALES:
            groups = {}
            for delta in (scale, -scale):
                runs = [row["cases"].get(channel, {}).get(delta) for row in rows]
                measured = [run for run in runs if run is not None and run["yaw_rad_s"] is not None]
                groups[delta] = dict(
                    yaw=mean(run["yaw_rad_s"] for run in measured) if measured else None,
                    delta=mean(run["delta_yaw_rad_s"] for run in measured) if measured else None,
                    falls=sum(run is not None and run["fall"] is not None for run in runs),
                    complete=sum(run is not None and run["complete"] for run in runs))
            plus, minus = groups[scale]["delta"], groups[-scale]["delta"]
            residual = abs(plus + minus) if plus is not None and minus is not None else None
            limit = .2 * (abs(plus) + abs(minus)) if residual is not None else None
            results[channel][scale] = dict(groups=groups, symmetry_residual=residual, symmetry_limit=limit,
                passed=channel != "shoulder-yaw" and residual is not None and plus >= .05 and minus <= -.05
                and residual <= limit and all(group["complete"] == len(rows) for group in groups.values()))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/m4c-authority-49"))
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/m4b-a/updates_1500.pt"))
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    rig = env.Rig()
    mirror, trace, snapshots = physics_report(rig)
    (args.out / "mirror.json").write_text(json.dumps(mirror, indent=2) + "\n")
    if args.render:
        caption = "The paired worlds follow reflected hip-pitch targets during the half-second joint mirror test."
        publish_following(rig, args.out / "mirror-joints", trace[::6], caption, env.DT * 6, hold_frames=0)
    if mirror["stop_owner"]:
        if args.render:
            save_stills(rig, snapshots, args.out)
        raise SystemExit(f"STOP-OWNER: {mirror['stop_owner']}")

    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(probe, [(seed, args.checkpoint, None) for seed in range(8)]))
    summary = summarize(rows)
    report = dict(mirror_passed=mirror["passed"], baseline=[row["baseline"] for row in rows],
                  summary=summary, seeds=rows)
    if args.render:
        eligible = [(channel, delta, row, result) for channel in ("hip-yaw", "step-length")
                    for row in rows for delta, result in row["cases"].get(channel, {}).items()
                    if result["delta_yaw_rad_s"] is not None]
        if eligible:
            def rank(candidate):
                channel, delta, row, result = candidate
                gate = summary[channel][abs(delta)]
                plus = gate["groups"][abs(delta)]["delta"]
                minus = gate["groups"][-abs(delta)]["delta"]
                two_sided = min(plus, -minus) if plus is not None and minus is not None else -np.inf
                return (gate["passed"], result["complete"], two_sided,
                        result["delta_yaw_rad_s"] * np.sign(delta), result["time_s"])

            channel, delta, row, _ = max(eligible, key=rank)
            outcome, frames = probe((row["seed"], args.checkpoint, (channel, delta)))
            name = f"authority-{channel}"
            end = "completed ten seconds" if outcome["complete"] else f"fell at {outcome['time_s']:.2f} s"
            caption = (f"authority probe: Seed {row['seed']} {end} with a {delta:+.2f} {channel} offset "
                       f"and averaged {outcome['yaw_rad_s']:+.3f} rad/s after second two.")
            publish(rig, args.out, name, frames, caption, env.DT, follow=True)
            report["replay"] = dict(name=name, seed=row["seed"], delta=delta, **outcome)
    (args.out / "authority.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
