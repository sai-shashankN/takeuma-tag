"""Lift v7 adds observable hand-pull assistance to the v6 task."""

import numpy as np

from lift_task_v5 import PULL_MAX_N
from lift_task_v6 import LiftTaskV6
from lift_v7_rules import ASSIST_START_N


class LiftTaskV7(LiftTaskV6):
    def __init__(self, pull_tau_ms=0, shoe_gap_ticks=0):
        if pull_tau_ms != 0:
            raise ValueError("v7 uses a 0 ms pull filter")
        super().__init__(pull_tau_ms=0, shoe_gap_ticks=shoe_gap_ticks)
        self.next_assist_N = 0.
        self.observation_shape = (self.observation_shape[0] + 4,)

    def set_pull_assist(self, extra_N):
        self.next_assist_N = float(np.clip(extra_N, 0., ASSIST_START_N))

    def reset(self, rng, options=None):
        self.assist_N = self.next_assist_N
        return super().reset(rng, options)

    def pull_reference(self, level):
        return float(np.clip(level * (self.baseline[3] + self.assist_N), 0., PULL_MAX_N))

    def observation(self):
        # Force magnitude and slew are already in the v6 prefix. Express world up in rider axes.
        up_in_rider = self.d.xmat[self.rig.body].reshape(3, 3)[2]
        return np.r_[super().observation(), up_in_rider, self.assist_N / ASSIST_START_N].astype(np.float32)

    def add_phase_info(self, info):
        super().add_phase_info(info)
        info.update(pull_assist_N=self.assist_N, clear_seated_hold_s=self.best_hold_ticks * self.period)
