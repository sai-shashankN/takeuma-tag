"""Lift v8 folds measured joint residuals into the lift reference."""

import json
from hashlib import file_digest
from pathlib import Path

import numpy as np

from lift_task_v7 import LiftTaskV7
from lift_task import LQR_ALPHA, RES_SCALE, RES_ZERO_HOLD
from seat_supervisor import PullGovernor, SeatAbort, right_shoe_geometry


def require_nominal_feedback():
    if LQR_ALPHA != 1. or RES_SCALE != 1. or RES_ZERO_HOLD:
        raise ValueError("v8 requires full LQR and nominal residual diagnostics")


def policy_digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_policy(profile_path, checkpoint):
    profile = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    require_raw_profile(profile)
    if profile["policy_sha256"] != policy_digest(checkpoint):
        raise ValueError("v8 warm start must use the checkpoint that measured the bias")


def require_raw_profile(profile):
    if profile.get("schema") != 2 or "lift_hold_raw_mean_action" not in profile:
        raise ValueError("v8 requires a raw-mean bias profile; rerun measure_lift_bias.py")


def window_time(task, offset):
    return (offset + task.peak) * task.period - (1. + task.pull_start)


def window_ticks(task):
    return [tick for tick in task.shift_table if 0. <= window_time(task, tick) < task.window]


def encode_motor_action(teacher_action, centre):
    """Map the old bounded command into the residual box around the bias."""
    delta = np.clip(teacher_action, -1., 1.) - centre
    room = np.where(delta >= 0., 1. - centre, 1. + centre)
    return np.clip(np.divide(delta, room, out=np.zeros_like(delta), where=room > 0.), -1., 1.)


def decode_motor_action(action, centre):
    room = np.where(action >= 0., 1. - centre, 1. + centre)
    return np.clip(centre + room * action, -1., 1.)


def smooth_ctrl(rows):
    padded = np.pad(rows, ((2, 2), (0, 0)), mode="edge")
    weights = np.array([1., 4., 6., 4., 1.]) / 16.
    return sum(weight * padded[i:i + len(rows)] for i, weight in enumerate(weights))


class LiftTaskV8(LiftTaskV7):
    seat_abort_spec = None
    seat_abort = None
    pull_governor_spec = None
    pull_governor = None
    reference_profile = None
    authority_extra = None
    dwell_release_at_s = None

    def __init__(self, pull_tau_ms=0, bias_profile=None, legacy_linear_oracle=False, shoe_gap_ticks=0,
                 seat_abort_force_N=None, seat_abort_ticks=2, pull_governor_force_N=None,
                 pull_governor_scale=.5, pull_governor_separating_mm_per_s=None, pull_governor_peak_N=None,
                 reference_profile=None):
        require_nominal_feedback()
        super().__init__(pull_tau_ms, shoe_gap_ticks=shoe_gap_ticks)
        self.bias_by_tick = {}
        self.centre_by_tick = {}
        self.legacy_centre_by_tick = {}
        self.legacy_linear_oracle = legacy_linear_oracle
        self.action_bias_shift = np.zeros(self.m.nu)
        if seat_abort_force_N is not None:
            if legacy_linear_oracle:
                raise ValueError("seat abort requires the current v8 action mapping")
            options = SeatAbort(seat_abort_force_N, seat_abort_ticks)
            self.seat_abort_spec = (options.force_N, options.consecutive_ticks)
        if pull_governor_force_N is None:
            if pull_governor_separating_mm_per_s is not None or pull_governor_peak_N is not None:
                raise ValueError("set the pull governor load threshold before adding optional limits")
        else:
            if seat_abort_force_N is not None:
                raise ValueError("choose either seat abort or a pull governor")
            self.pull_governor_spec = (pull_governor_force_N, pull_governor_scale,
                                       pull_governor_separating_mm_per_s, pull_governor_peak_N)
            PullGovernor(*self.pull_governor_spec)
        if bias_profile is not None:
            self.load_bias(json.loads(Path(bias_profile).read_text(encoding="utf-8")))
        if reference_profile is not None:
            self.set_reference_profile(reference_profile)

    def set_reference_profile(self, reference_profile):
        from lift_reference_v9 import apply_profile

        apply_profile(self, reference_profile)

    def load_bias(self, profile):
        require_raw_profile(profile)
        ticks = window_ticks(self)
        names = [self.m.actuator(i).name for i in range(self.m.nu)]
        rows = np.asarray(profile["reference_ctrl_rad"], dtype=float)
        raw_mean = np.asarray(profile["lift_hold_raw_mean_action"], dtype=float)
        if (profile["actuator_names"] != names or profile["ticks"] != ticks
                or not np.isclose(profile["period_s"], self.period) or rows.shape != (len(ticks), self.m.nu)
                or raw_mean.shape != (self.m.nu,) or not np.isfinite(rows).all() or not np.isfinite(raw_mean).all()
                or np.any(np.abs(rows) > self.residual_limit + 1e-9)):
            raise ValueError("lift bias profile does not match this rig and control window")
        # The file stores the policy residual before window ramping.
        t = np.array([window_time(self, tick) for tick in ticks])
        envelope = np.clip(np.minimum(t, self.window - t) / .12, 0., 1.)
        position = rows * envelope[:, None]
        self.bias_by_tick = dict(zip(ticks, position))
        centre = rows / self.residual_limit
        self.centre_by_tick = dict(zip(ticks, np.clip(centre, -1., 1.)))
        if self.legacy_linear_oracle:
            self.legacy_centre_by_tick = dict(zip(ticks, centre))
        self.action_bias_shift = raw_mean

    def reset(self, rng, options=None):
        self.effective_motor_history = None
        self.dwell_release_at_s = None
        if self.seat_abort_spec is not None:
            self.seat_abort = SeatAbort(*self.seat_abort_spec)
            self.seat_abort_command = None
        if self.pull_governor_spec is not None:
            self.pull_governor = PullGovernor(*self.pull_governor_spec)
        obs, info = super().reset(rng, options)
        if self.reference_profile is not None:
            scale = self.reference_profile["parameters"]["lift_height_scale"]
            if scale != 1.:
                self.lift_height *= scale
                obs = self.observation()
        return obs, info

    def step_authority(self, action):
        from lift_v8g import oracle_action

        bounded = np.clip(action, -1., 1.)
        extra = action[:-1] - bounded[:-1]
        self.authority_extra = extra if np.any(extra) else None
        try:
            return self.step(oracle_action(self, bounded))
        finally:
            self.authority_extra = None

    def commands(self, a, window_t, level, rate):
        abort = self.seat_abort
        if abort is not None and abort.trigger_tick is not None:
            force, height, residual, motor_history = self.seat_abort_command
            fast, fast_rate = abort.remaining(self.k, self.period, 8)
            slow, _ = abort.remaining(self.k, self.period, 16)
            force *= fast
            self.record_pull(force, 0., window_t)
            self.effective_motor_history = (residual * slow) / self.residual_limit
            return (force, height * fast, height * fast_rate, residual * slow,
                    np.r_[motor_history * slow, force / 80.])
        result = self.policy_commands(a, window_t, level, rate)
        if self.authority_extra is not None:
            force, height, height_v, residual, current = result
            envelope = np.clip(min(window_t / .12, (self.window - window_t) / .12), 0., 1.)
            extra = envelope * self.authority_extra
            residual = residual + self.residual_limit * extra
            if self.effective_motor_history is not None:
                self.effective_motor_history += extra
            current[:-1] += extra
            result = force, height, height_v, residual, current
        if abort is not None:
            force, height, _, residual, current = result
            self.seat_abort_command = force, height, residual.copy(), current[:-1].copy()
        return result

    def policy_commands(self, a, window_t, level, rate):
        if self.dwell_release_at_s is not None:
            from lift_reference_v9 import dwell_level

            level, rate = dwell_level(window_t, level, rate, self.delay + self.baseline[5],
                                      self.dwell_release_at_s, self.baseline[6])
        centre = self.centre_by_tick.get(self.k - self.peak_tick)
        if centre is None or self.legacy_linear_oracle:
            self.effective_motor_history = None
            return super().commands(a, window_t, level, rate)
        effective = a.copy()
        effective[:-1] = decode_motor_action(a[:-1], centre).astype(np.float32)
        force, height, height_v, residual, current = super().commands(effective, window_t, level, rate)
        self.effective_motor_history = current[:-1].copy()
        envelope = np.clip(min(window_t / .12, (self.window - window_t) / .12), 0., 1.)
        # Rewards still charge the learned residual; the observation sees the total motor command.
        current[:-1] = envelope * a[:-1]
        return force, height, height_v, residual, current

    def shift_reference(self, dq, dv):
        abort = self.seat_abort
        if abort is None or abort.trigger_tick is None:
            return dq, dv
        scale, speed = abort.remaining(self.k, self.period, 16)
        return dq * scale, dv * scale + dq * speed

    def govern_pull(self, command, window_t):
        governor = self.pull_governor
        if governor is None:
            return command
        gap = right_shoe_geometry(self)[1] if governor.separating_mm_per_s is not None else None
        # Include the first in-window command, before phase_rewards advances approach to lift.
        active = 0. <= window_t < self.window and self.phase in ("approach", "lift", "hold")
        return governor.apply(tick=self.k, dt=self.period, active=active, grounded=self.caps[1] >= 5.,
                              onset=self.phase != "hold", shoe_N=self.shoes[1], command=command, gap_mm=gap)

    def phase_rewards(self, window_t, clearance, good, fell):
        abort = self.seat_abort
        if abort is not None:
            active = (self.phase in ("lift", "hold") and 0. <= window_t < self.window
                      and not fell and self.caps[1] < 5. and clearance > 0.)
            if abort.observe(self.k, active, self.shoes[1]):
                self.phase = "place"
                self.place_reached = True
                self.seated_hold_ticks = self.shoe_dip_ticks = 0
                self.previous_place_potential = (np.clip(self.caps[1] / 20., 0., 1.)
                                                 - np.clip(clearance / .012, 0., 1.))
        result = super().phase_rewards(window_t, clearance, good, fell)
        if (self.phase == "hold" and not fell and self.dwell_release_at_s is None
                and self.reference_profile is not None and self.reference_profile["schema"] == 2):
            from lift_reference_v9 import dwell_release_at

            self.dwell_release_at_s = dwell_release_at(
                window_t + self.period, self.hold_s, self.reference_profile["parameters"]["dwell_margin_s"],
                self.delay + self.baseline[5], self.baseline[6], self.window, self.place_deadline)
        return result

    def add_phase_info(self, info):
        super().add_phase_info(info)
        if self.seat_abort is not None:
            info.update(self.seat_abort.info())
        if self.pull_governor is not None:
            info.update(self.pull_governor.info())
        if self.dwell_release_at_s is not None:
            info["reference_release_start_s"] = self.dwell_release_at_s

    def action_history(self):
        if self.effective_motor_history is None:
            return super().action_history()
        history = self.previous.copy()
        history[:-1] = self.effective_motor_history
        return history

    def adjust_reference(self, offset, q_ref, v_ref, u_ref):
        if self.legacy_linear_oracle and offset in self.bias_by_tick:
            u_ref += self.bias_by_tick[offset]
