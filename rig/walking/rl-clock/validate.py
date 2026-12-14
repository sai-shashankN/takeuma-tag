"""Run the M0 random-action, scripted-reward and analytic lean gates on Warp CPU."""

import json
from time import perf_counter

import mujoco
import numpy as np
import torch
import warp as wp
from scipy.optimize import lsq_linear

from env import (
    ACTION_SCALE, BACK_ANGLE, BACK_HOLD_ANGLE, CONTACT_N, DT, FALL_CAUSES, HERE, HOLD_STEPS,
    POLICY_DT, REWARD_TERMS, TERMINATIONS, TILT_COS, ClockEnv, detect_fall,
)
from play import publish

SEEDS = 8
RANDOM_HORIZON_S = 3.
SCRIPT_HORIZON_S = 1.
LEAN_OFFSET = .12
SWING_TIP_DELTA_M = (.06, 0., .19)
STANCE_SHIFT_M = .14


def initial_samples(rig, repeat=0):
    samples = []
    for seed in range(SEEDS):
        generator = torch.Generator().manual_seed(seed)
        for _ in range(repeat + 1):
            sample = rig.reset_sample(generator, 1, "cpu")
        samples.append(sample)
    return tuple(torch.cat(values) for values in zip(*samples, strict=True))


def rollout(env, sample, horizon_s, action_at, record=False):
    env.max_episode_length = round(horizon_s / POLICY_DT)
    env.reset(torch.ones(env.num_envs, dtype=torch.bool), sample=sample)
    active = torch.ones(env.num_envs, dtype=torch.bool)
    counts = torch.zeros(env.num_envs, dtype=torch.long)
    causes = torch.zeros(env.num_envs, dtype=torch.long)
    returns = torch.zeros((env.num_envs, len(REWARD_TERMS)))
    poses = []
    qpos = wp.to_torch(env.data.qpos)
    loads = wp.to_torch(env.loads)
    r = env.rig
    geom = wp.to_torch(env.data.geom_xpos)
    xmat = wp.to_torch(env.data.xmat)
    xpos = wp.to_torch(env.data.xpos)
    tip_x0 = geom[:, r.tips, 0].clone()
    radii = torch.as_tensor(r.radii, dtype=geom.dtype)
    peak_clearance = geom[:, r.tips, 2] - r.floor_z - radii
    peak_advance = torch.zeros_like(peak_clearance)
    pelvis_end = xpos[:, r.rider, 2].clone()
    pitch_240ms = torch.full_like(pelvis_end, float("nan"))
    if record:
        poses.append((qpos.clone(), torch.zeros_like(loads)))
    for tick in range(env.max_episode_length):
        _, _, done, extra = env.step(action_at(tick * POLICY_DT, env), auto_reset=False)
        terms = extra["reward_terms"]
        if not torch.isfinite(terms[active]).all():
            raise ValueError("Nonfinite reward term in active validation episode")
        counts += active
        returns += torch.where(active[:, None], terms, 0.)
        causes[active] = extra["fall_cause"][active].long()
        peak_clearance[active] = torch.maximum(
            peak_clearance[active], (geom[:, r.tips, 2] - r.floor_z - radii)[active])
        peak_advance[active] = torch.maximum(peak_advance[active], (geom[:, r.tips, 0] - tip_x0)[active])
        pelvis_end[active] = xpos[active, r.rider, 2]
        if round((tick + 1) * POLICY_DT * 1000) == 240:
            pitch_240ms[active] = torch.atan2(xmat[active, r.rider, 0, 2], xmat[active, r.rider, 2, 2]).rad2deg()
        active &= ~done
        if record:
            poses.append((qpos.clone(), loads.clone()))
        if not active.any():
            break
    return [
        dict(seed=seed, end_s=int(steps) * POLICY_DT, steps=int(steps),
             termination=FALL_CAUSES[int(cause)] if cause else "timeout",
             episode_return=float(terms.sum()),
             terminal_pelvis_height_m=float(pelvis_end[seed]),
             torso_pitch_at_240ms_deg=float(pitch_240ms[seed]) if torch.isfinite(pitch_240ms[seed]) else None,
             peak_tip_clearance_m=peak_clearance[seed].tolist(),
             peak_tip_advance_m=peak_advance[seed].tolist(),
             reward_term_returns=dict(zip(REWARD_TERMS, terms.tolist(), strict=True)))
        for seed, (steps, cause, terms) in enumerate(zip(counts, causes, returns, strict=True))
    ], poses


def summarize(rows):
    steps = sum(row["steps"] for row in rows)
    return dict(
        episodes=len(rows), mean_episode_length_s=float(np.mean([r["end_s"] for r in rows])),
        mean_episode_return=float(np.mean([r["episode_return"] for r in rows])),
        termination_counts={key: sum(row["termination"] == key for row in rows) for key in TERMINATIONS},
        mean_reward_terms={key: sum(row["reward_term_returns"][key] for row in rows) / steps
                           for key in REWARD_TERMS},
    )


def drive_offsets(rig):
    """Fit a fixed right swing pose at the mount within the action bounds."""
    m, d = rig.model, rig.mounted_data()
    equality = d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
    weld = d.efc_J.reshape(-1, m.nv)[equality]
    tip_jacs = []
    for tip in rig.tips:
        jac = np.empty((3, m.nv))
        mujoco.mj_jacGeom(m, d, jac, None, tip)
        tip_jacs.append(jac)
    dof_basis = np.eye(m.nv)
    base = dof_basis[rig.base_dof:rig.base_dof + 6]
    matrix = np.vstack((500 * weld, 100 * tip_jacs[0], 70 * tip_jacs[1], 12 * base, dof_basis))
    goal = np.r_[np.zeros(len(weld) + 3), 70 * np.asarray(SWING_TIP_DELTA_M),
                 [0., 12 * STANCE_SHIFT_M, 0., 0., 0., 0.], np.zeros(m.nv)]
    lo = np.full(m.nv, -np.inf)
    hi = -lo
    lo[rig.dadr] = -ACTION_SCALE
    hi[rig.dadr] = ACTION_SCALE * (1 - LEAN_OFFSET)
    fit = lsq_linear(matrix, goal, bounds=(lo, hi))
    if not fit.success:
        raise RuntimeError(fit.message)
    return torch.tensor(fit.x[rig.dadr] / ACTION_SCALE, dtype=torch.float32)


def scripted_action(arm, age, env, offsets):
    action = torch.zeros_like(env.last_action)
    if arm == "A":
        return action
    r = env.rig
    lean = min(age / .25, 1.)
    for side in ("left", "right"):
        action[:, r.model.actuator(f"{side}_hip_pitch").id] = LEAN_OFFSET * lean
    if arm == "C":
        # Lead the right pole's first swing window to allow for servo response.
        pulse = np.clip(min((age - .25) / .20, (.80 - age) / .20), 0., 1.)
        moving = wp.to_torch(env.data.qvel)[:, r.base_dof] > 0.
        action += pulse * moving[:, None] * offsets
    return action


def lean_timing():
    # The analytic oracle starts its stopwatch at fixture onset, independent of the device dwell counter.
    names = ("instant", "held", "lift_resets_hold", "below_hold_angle", "unplanted")
    expected = [(20, 4), (172, 5), (272, 5), (None, 0), (None, 0)]
    n = len(names)
    pos = torch.zeros(n, 3, 3)
    pos[:, 0, 2] = 1.2
    mat = torch.eye(3).expand(n, 3, 3, 3).clone()
    loads = torch.zeros(n, 2)
    hit, overflow, cause = (torch.zeros(n, dtype=torch.int32) for _ in range(3))
    dwell = torch.zeros(n, 2, dtype=torch.int32)
    actual = [None] * n
    wp_arrays = (wp.from_torch(pos, dtype=wp.vec3), wp.from_torch(mat, dtype=wp.mat33),
                 wp.from_torch(loads), wp.from_torch(hit), wp.from_torch(overflow))
    for ms in range(0, 302, round(DT * 1000)):
        degrees = torch.tensor([6.1, 3., 3., 1.99, 7.]) if ms >= 20 else torch.zeros(n)
        grounded = torch.tensor([True, True, not 90 <= ms < 120, True, False])
        angle = degrees.deg2rad()
        mat[:, 1, 0, 2] = -angle.sin()
        mat[:, 1, 2, 2] = angle.cos()
        loads[:, 0] = 20 * grounded
        wp.launch(detect_fall, n, inputs=[
            *wp_arrays, 0, 1, 2, .75 * 1.2, TILT_COS, BACK_ANGLE, BACK_HOLD_ANGLE,
            HOLD_STEPS, CONTACT_N, False, wp.from_torch(dwell), wp.from_torch(cause),
        ], device="cpu")
        for i, code in enumerate(cause.tolist()):
            if actual[i] is None and code:
                actual[i] = ms + round(1000 * DT)
    return [
        dict(case=name, expected_ms=t, actual_ms=a,
             error_ms=a - t if a is not None and t is not None else None,
             reason=FALL_CAUSES[c], passed=code == c and (
                 a is None if t is None else a is not None and abs(a - t) <= 10))
        for name, (t, code), a, c in zip(names, expected, actual, cause.tolist(), strict=True)
    ]


def main():
    torch.set_num_threads(1)
    out = HERE / "runs" / "m0-39-validation"
    out.mkdir(parents=True, exist_ok=True)
    env = ClockEnv(SEEDS, "cpu")
    start = perf_counter()
    random_rows = []
    for repeat in range(2):
        generators = [torch.Generator().manual_seed(10000 + 100 * repeat + seed) for seed in range(SEEDS)]

        def random_action(_age, world):
            return 2 * torch.stack([torch.rand(world.num_actions, generator=g) for g in generators]) - 1

        rows, _ = rollout(env, initial_samples(env.rig, repeat), RANDOM_HORIZON_S, random_action)
        random_rows.extend(dict(row, repeat=repeat) for row in rows)
    scripts = {}
    offsets = drive_offsets(env.rig)
    for arm in ("A", "B", "C"):
        rows, poses = rollout(env, initial_samples(env.rig), SCRIPT_HORIZON_S,
                              lambda age, world: scripted_action(arm, age, world, offsets), record=arm == "C")
        scripts[arm] = dict(summary=summarize(rows), episodes=rows)
    ordering = []
    for seed, (a, b, c) in enumerate(zip(*(s["episodes"] for s in scripts.values()), strict=True)):
        ra, rb, rc = (ep["episode_return"] for ep in (a, b, c))
        ordering.append(dict(seed=seed, A=ra, B=rb, C=rc, passed=rc > rb > ra))
    random_summary = summarize(random_rows)
    reasons = random_summary["termination_counts"]
    lean = lean_timing()
    survivors = [r for r in scripts["C"]["episodes"] if r["termination"] == "timeout"]
    best = max(survivors, key=lambda r: r["episode_return"], default=None)
    report = dict(
        mount_height_m=env.rig.height, floor_z_m=env.rig.floor_z, pelvis_cutoff_m=env.rig.minimum_height,
        random_horizon_s=RANDOM_HORIZON_S, random_summary=random_summary, random_episodes=random_rows,
        random_mix_gate=(reasons["pelvis_height"] > 0 and reasons["timeout"] > 0
                         and reasons["back_lean_angle"] + reasons["back_lean_hold"] > 0),
        script_horizon_s=SCRIPT_HORIZON_S, scripted=scripts, ordering=ordering,
        drive_target_tip_dx_dy_dz_m=SWING_TIP_DELTA_M, drive_target_stance_shift_m=STANCE_SHIFT_M,
        drive_action_offsets=offsets.tolist(),
        ordering_pass_count=sum(row["passed"] for row in ordering),
        ordering_gate=sum(row["passed"] for row in ordering) >= 7,
        lean_timing=lean, lean_timing_gate=all(row["passed"] for row in lean),
        replay_seed=best["seed"] if best else None, wall_s=perf_counter() - start,
    )
    (out / "gates.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    if best:
        seed = best["seed"]
        frames = [dict(q=q[seed].numpy(), caps_N=force[seed].numpy())
                  for q, force in poses[:best["steps"] + 1]]
        publish(env.rig, out, "lean-drive", frames,
                f"Seed {seed} stayed upright through the {SCRIPT_HORIZON_S:.1f}-second lean-and-drive test.",
                POLICY_DT)
    if not all(report[key] for key in ("random_mix_gate", "ordering_gate", "lean_timing_gate")):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
