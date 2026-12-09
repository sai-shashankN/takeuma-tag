"""Lift v5 with a bounded, filtered hand-pull command."""

import numpy as np

from contact_geometry import cap_floor_clearance
from lift_task_v4 import LiftTaskV4


PULL_MAX_N = 45.
PULL_TAU_S = .07


def filter_pull(previous_offset, command, dt, reference=0.):
    """Smooth the policy's Newton command relative to the scripted feedforward."""
    desired_offset = np.clip(command, 0., PULL_MAX_N) - reference
    offset = previous_offset + dt / (PULL_TAU_S + dt) * (desired_offset - previous_offset)
    return float(np.clip(reference + offset, 0., PULL_MAX_N))


def pull_slew_cost(delta):
    return -.01 * (delta / 5.) ** 2


def useful_pull(force, cap, shoe, clearance, up_speed, slip_speed, phase):
    if (force <= 0. or cap >= 5. or shoe < 20. or clearance <= 0.
            or phase not in ("lift", "hold")):
        return 0.
    progress = .025 * np.clip(up_speed / .08, 0., 1.)
    supported = .010 if phase == "hold" and shoe <= 40. and up_speed >= -.02 else 0.
    return float(min(force / 5., 1.) * (progress + supported) * np.exp(-slip_speed / .05))


class LiftTaskV5(LiftTaskV4):
    def __init__(self, shoe_gap_ticks=0):
        super().__init__(shoe_gap_ticks=shoe_gap_ticks)
        self.sample_above_goal = False
        self.observation_shape = (self.observation_shape[0] + 2,)

    def reset(self, rng, options=None):
        self.pull_force = self.pull_offset = self.pull_delta = self.pull_slew_square_sum = 0.
        self.pull_slew_ticks = 0
        obs, info = super().reset(rng, options)
        self.previous_clearance = cap_floor_clearance(self.m, self.d, self.rig.tips[1], self.rig.floor)
        return obs, info

    def observation(self):
        # Keep the first 217 signals in their v4 positions for the warm start.
        return np.r_[super().observation(), self.pull_force / PULL_MAX_N,
                     self.pull_delta / 5.].astype(np.float32)

    def commands(self, a, window_t, level, rate):
        envelope = np.clip(min(window_t / .12, (self.window - window_t) / .12), 0., 1.)
        baseline = self.pull_reference(level)
        # Retain the v4 action-history feature. The motor uses only the Newton-domain filter.
        self.filtered[0] += self.period / (.04 + self.period) * (a[-1] - self.filtered[0])
        pull = a[-1]
        command = baseline + envelope * pull * (PULL_MAX_N - baseline if pull >= 0. else baseline)
        command = self.govern_pull(command, window_t)
        force = self.filter_command(command, baseline)
        self.record_pull(force, baseline, window_t)
        residual = envelope * a[:-1]
        return (force, self.lift_height * level, self.lift_height * rate / .001,
                self.residual_limit * residual, np.r_[residual, force / 80.])

    def record_pull(self, force, baseline, window_t):
        self.pull_offset = force - baseline
        self.pull_delta = force - self.pull_force
        self.pull_force = force
        if window_t >= 0. and (window_t < self.window or force > .01):
            self.pull_slew_square_sum += (self.pull_delta / self.period) ** 2
            self.pull_slew_ticks += 1

    def govern_pull(self, command, window_t):
        return command

    def pull_reference(self, level):
        return float(np.clip(level * self.baseline[3], 0., PULL_MAX_N))

    def filter_command(self, command, reference):
        return filter_pull(self.pull_offset, command, self.period, reference)

    def shape_rewards(self, terms, force, clearance, speeds, fell):
        super().shape_rewards(terms, force, clearance, speeds, fell)
        terms.pop("pull_over_45N", None)
        terms.pop("pull_unloads_shoe", None)
        self.pull_rewards(terms, force, clearance, speeds, fell)
        self.previous_clearance = clearance

    def pull_rewards(self, terms, force, clearance, speeds, fell):
        terms["pull_slew"] = pull_slew_cost(self.pull_delta)
        up_speed = (clearance - self.previous_clearance) / self.period
        terms["useful_pull"] = 0. if fell else useful_pull(
            force, self.caps[1], self.shoes[1], clearance, up_speed, speeds[1], self.phase,
        )

    def add_phase_info(self, info):
        super().add_phase_info(info)
        info.update(filtered_pull_N=self.pull_force, pull_delta_N=self.pull_delta,
                    pull_slew_rms_N_s=float(np.sqrt(self.pull_slew_square_sum /
                                                   max(1, self.pull_slew_ticks))))
