"""Physics-only checks for the learned-reference plumbing."""

import mujoco
import numpy as np

from lift_bc_targets import motor_targets
from lift_gaussian import MEAN_BOUND_WEIGHT, mean_bound_gradient
from lift_task_v8 import decode_motor_action, require_raw_profile, smooth_ctrl, window_ticks


def check_phase_machine(env):
    bias_before = env.bias_by_tick
    centre_before = env.centre_by_tick
    shift_before = env.action_bias_shift
    ticks = window_ticks(env)
    row = .4 * env.residual_limit * np.where(np.arange(env.m.nu) % 2, -1., 1.)
    raw = np.where(row < 0., -3.6, 4.5)
    samples = np.tile(row, (len(ticks), 1))
    np.testing.assert_allclose(smooth_ctrl(samples), samples)
    profile = {"schema": 2, "actuator_names": [env.m.actuator(i).name for i in range(env.m.nu)],
               "period_s": env.period, "ticks": ticks, "reference_ctrl_rad": samples.tolist(),
               "lift_hold_raw_mean_action": raw.tolist()}
    env.load_bias(profile)
    try:
        require_raw_profile({**profile, "schema": 1})
    except ValueError:
        pass
    else:
        raise AssertionError("obsolete clipped-mean profile was accepted")
    tick = ticks[len(ticks) // 2]
    q_ref = env.orbit["qpos"][0].copy()
    v_ref = np.zeros(env.m.nv)
    u_ref = np.zeros(env.m.nu)
    env.adjust_reference(tick, q_ref, v_ref, u_ref)
    q_delta = np.empty(env.m.nv)
    mujoco.mj_differentiatePos(env.m, q_delta, 1., env.orbit["qpos"][0], q_ref)
    np.testing.assert_allclose(q_delta, 0., atol=1e-12)
    np.testing.assert_allclose(u_ref, 0.)
    np.testing.assert_allclose(v_ref, 0.)
    np.testing.assert_array_equal(env.action_bias_shift, raw)
    assert np.all(np.abs(raw - np.clip(raw, -1., 1.)) > 1.)
    np.testing.assert_array_equal(np.clip(raw - env.action_bias_shift, -1., 1.), 0.)
    assert np.linalg.norm(env.bias_by_tick[ticks[0]]) < np.linalg.norm(row)
    np.testing.assert_allclose(env.bias_by_tick[tick], row)
    env.legacy_linear_oracle = True
    env.adjust_reference(tick, q_ref, v_ref, u_ref)
    np.testing.assert_allclose(u_ref, row)
    env.legacy_linear_oracle = False
    env.adjust_reference(ticks[-1] + 1, q_ref, v_ref, u_ref)
    np.testing.assert_allclose(u_ref, row)
    env.bias_by_tick = bias_before
    env.centre_by_tick = centre_before
    env.action_bias_shift = shift_before
    probe = np.array([[-3.6, -1., -.7], [.4, 1., 4.5]])
    direction = np.array([[1., -1., 1.], [-1., 1., -1.]])

    def regularizer(x):
        return MEAN_BOUND_WEIGHT * np.mean((x - np.clip(x, -1., 1.)) ** 2)

    eps = 1e-6
    numerical = (regularizer(probe + eps * direction) - regularizer(probe - eps * direction)) / (2. * eps)
    np.testing.assert_allclose(np.sum(mean_bound_gradient(probe) * direction), numerical, atol=1e-8)
    np.testing.assert_array_equal(mean_bound_gradient(probe).ravel()[1:5], 0.)
    # Asymmetric room reconstructs even opposite-signed commands.
    target, raw = motor_targets(np.array([.25, -.25, .12]), np.array([.20, .20, -.03]),
                                np.array([.25, .25, .15]))
    np.testing.assert_allclose(raw, [.20, -1.8, 1.])
    np.testing.assert_allclose(target, [1., -1., 5. / 6.])
    effective = decode_motor_action(target, np.array([.8, .8, -.2]))
    envelope = .7
    np.testing.assert_allclose(envelope * effective * [.25, .25, .15], envelope * np.array([.25, -.25, .12]))
    for centre in (-1., 0., 1.):
        original = np.array([-1., -.3, 0., .4, 1.])
        bounded, _ = motor_targets(original, centre, 1.)
        np.testing.assert_allclose(decode_motor_action(bounded, centre), original, atol=1e-12)
    return ["time_table_and_single_envelope", "lqr_references_unchanged",
            "servo_only_legacy_path", "raw_saturated_means_recenter_to_zero",
            "bias_inactive_outside_window", "clipped_mean_profile_rejected", "mean_bound_gradient",
            "asymmetric_labels_reconstruct_full_teacher_range"]
