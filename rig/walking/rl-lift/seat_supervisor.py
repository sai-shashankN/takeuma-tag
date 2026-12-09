"""Opt-in swing-shoe loss detector and replant ramp."""

from dataclasses import dataclass
from math import isfinite
from operator import index

import numpy as np


@dataclass
class SeatAbort:
    force_N: float
    consecutive_ticks: int
    seated: bool = False
    low_ticks: int = 0
    trigger_tick: int | None = None

    def __post_init__(self):
        self.consecutive_ticks = index(self.consecutive_ticks)
        if not isfinite(self.force_N) or not 0. < self.force_N < 20. or self.consecutive_ticks < 2:
            raise ValueError("seat abort requires 0 < trigger force < 20 N and at least two ticks")

    def observe(self, tick, active, shoe_N):
        if self.trigger_tick is not None:
            return False
        self.seated |= active and 20. <= shoe_N <= 40.
        self.low_ticks = self.low_ticks + 1 if self.seated and active and shoe_N < self.force_N else 0
        if self.low_ticks >= self.consecutive_ticks:
            self.trigger_tick = tick
            return True
        return False

    def remaining(self, tick, period, ticks):
        # Start at the command already applied on the trigger tick.
        u = min(1., (tick - self.trigger_tick + 1) / ticks)
        return 1. - u**3 * (10. - 15. * u + 6. * u**2), -30. * u**2 * (1. - u)**2 / (ticks * period)

    def info(self):
        return {"supervisor_triggered": self.trigger_tick is not None, "supervisor_trigger_tick": self.trigger_tick,
                "supervisor_response": "abort" if self.trigger_tick is not None else None}


@dataclass
class PullGovernor:
    force_N: float
    scale: float
    separating_mm_per_s: float | None = None
    onset_peak_N: float | None = None
    previous_gap_mm: float | None = None
    trigger_tick: int | None = None
    limited_ticks: int = 0
    removed_N_s: float = 0.

    def __post_init__(self):
        if not (isfinite(self.force_N) and 0. < self.force_N and 0. <= self.scale <= 1.):
            raise ValueError("pull governor requires a positive load threshold and scale in [0, 1]")
        for optional in (self.separating_mm_per_s, self.onset_peak_N):
            if optional is not None and (not isfinite(optional) or optional <= 0.):
                raise ValueError("optional pull governor limits must be finite and positive")

    def apply(self, *, tick, dt, active, grounded, onset, shoe_N, command, gap_mm=None):
        previous_gap = self.previous_gap_mm
        self.previous_gap_mm = gap_mm
        if not active:
            return command
        separating = (grounded and previous_gap is not None and gap_mm is not None
                      and self.separating_mm_per_s is not None
                      and (gap_mm - previous_gap) / dt >= self.separating_mm_per_s)
        limited = command * self.scale if shoe_N < self.force_N or separating else command
        if grounded and onset and self.onset_peak_N is not None:
            limited = min(limited, self.onset_peak_N)
        if limited < command:
            if self.trigger_tick is None:
                self.trigger_tick = tick
            self.limited_ticks += 1
            self.removed_N_s += (command - limited) * dt
        return limited

    def info(self):
        return {"supervisor_triggered": self.trigger_tick is not None, "supervisor_trigger_tick": self.trigger_tick,
                "supervisor_response": "governor" if self.trigger_tick is not None else None,
                "governor_limited_ticks": self.limited_ticks, "governor_removed_N_s": self.removed_N_s}


def right_shoe_geometry(task):
    """Shoe box center in the pad frame and signed distance of its lowest corner from the pad plane."""
    shoe, pad = task.rig.shoes[1], task.rig.pads[1]
    m, d = task.m, task.d
    frame = d.geom_xmat[pad].reshape(3, 3)
    xyz = frame.T @ (d.geom_xpos[shoe] - d.geom_xpos[pad])
    axis = frame[:, 2] @ d.geom_xmat[shoe].reshape(3, 3)
    gap = xyz[2] - m.geom_size[pad, 2] - np.abs(axis) @ m.geom_size[shoe]
    return xyz * 1000., float(gap * 1000.)
