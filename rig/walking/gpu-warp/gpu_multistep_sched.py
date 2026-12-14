"""Batched per-step schedules for the v4.2 multi-step walker."""
import numpy as np

import gpu_multistep as gm
from step_multistep_sched import K, SCHEDULE_KEYS

N_FIXED = gm.MultiStepRollout.n_params
P_SCHED = len(SCHEDULE_KEYS)


class ScheduledRollout(gm.MultiStepRollout):
    """Use a separate (world, step, setting) schedule for each world."""
    n_params = N_FIXED + K * P_SCHED

    def run(self, fixed, schedules, seeds, *, record_phase=False, record_q=()):
        fixed = np.asarray(fixed, dtype=float)
        schedules = np.asarray(schedules, dtype=float)
        if fixed.shape != (self.N, N_FIXED):
            raise ValueError(f"expected fixed parameters shaped ({self.N}, {N_FIXED})")
        if schedules.shape != (self.N, K, P_SCHED) or not np.isfinite(schedules).all():
            raise ValueError(f"expected finite schedules shaped ({self.N}, {K}, {P_SCHED})")
        if len(seeds) != self.N:
            raise ValueError(f"expected {self.N} seeds")
        packed = np.concatenate((fixed, schedules.reshape(self.N, -1)), axis=1)
        return super().run(packed, seeds, record_phase=record_phase, record_q=record_q)

    def _init_controller(self, packed):
        super()._init_controller(packed[:, :N_FIXED])
        self.schedules = packed[:, N_FIXED:].reshape(self.N, K, P_SCHED)
        self._select_step()

    def _select_step(self):
        rows = self.schedules[self.ar, self.n_steps.clamp_max(K - 1)]
        for key, col in zip(SCHEDULE_KEYS, rows.unbind(1)):
            setattr(self, "p_" + key, col)

    def advance(self, t, com, v, tips, caps, active):
        super().advance(t, com, v, tips, caps, active)
        # Catch detection used the outgoing row; accepted catches have now incremented n_steps.
        self._select_step()
