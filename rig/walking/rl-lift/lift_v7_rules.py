"""Physics-independent seed, assist, and stopping rules for lift v7."""

from math import sqrt
from operator import index

from lift_v5_training import REPORT_SEEDS as TEST_SEEDS


VALIDATION_SEEDS = tuple(range(2701, 2821))
TRAIN_SEED_MIN, TRAIN_SEED_MAX = 1_000_000_000, 2_000_000_000
INITIAL_GOAL = .15
ASSIST_START_N = 4.
ASSIST_ANNEAL_STEPS = 500_000
AGGRESSIVE_STEPS = 250_000
AGGRESSIVE = (1e-4, .025, .005)
CALM = (3e-5, .015, 5e-4)


def assist_at(step):
    return ASSIST_START_N * max(0., 1. - step / ASSIST_ANNEAL_STEPS)


def sample_train_seed(rng):
    return int(rng.integers(TRAIN_SEED_MIN, TRAIN_SEED_MAX))


def wilson_lcb(successes, total):
    z = 1.959963984540054
    p = successes / total
    z2 = z * z
    return max(0., (p + z2 / (2 * total) - z * sqrt((p * (1 - p) + z2 / (4 * total)) / total))
               / (1 + z2 / total))


class ValidationRules:
    def __init__(self, falls_allowed=0):
        self.falls_allowed = index(falls_allowed)
        if not 0 <= self.falls_allowed <= len(VALIDATION_SEEDS):
            raise ValueError("invalid curriculum fall allowance")
        self.goal = INITIAL_GOAL
        self.qualifying_evals = 0
        self.best_lcb = -1.
        self.best_rank = None
        self.best_step = None
        self.stale_evals = 0

    def record(self, current, reference, step):
        """Gate at the training goal and compare checkpoints at the fixed reference goal."""
        lcb = reference["wilson_lcb"]
        if lcb > self.best_lcb + 1e-12:
            self.best_lcb = lcb
            self.stale_evals = 0
        elif step:
            self.stale_evals += 1
        rank = (lcb, -reference["falls"], -reference["mean_pull_slew_rms_N_s"])
        improved = self.best_rank is None or rank > self.best_rank
        if improved:
            self.best_rank, self.best_step = rank, step
        if step:
            qualified = current["wilson_lcb"] >= .60 and current["falls"] <= self.falls_allowed
            self.qualifying_evals = self.qualifying_evals + 1 if qualified else 0
            if self.qualifying_evals == 2:
                self.goal = round(min(.30, self.goal + .02), 2)
                self.qualifying_evals = 0
        return improved, self.stale_evals >= 3


class PPOStage:
    def __init__(self):
        self.switch = None
        self.previous_falls = None

    @property
    def settings(self):
        return CALM if self.switch is not None else AGGRESSIVE

    def __call__(self, progress_remaining):
        return self.settings[0]

    def update(self, step, clip_fraction=None, falls=None):
        rising_falls = falls is not None and self.previous_falls is not None and falls > self.previous_falls
        if falls is not None:
            self.previous_falls = falls
        if self.switch is None:
            if clip_fraction is not None and clip_fraction > .25:
                self.switch = {"step": step, "reason": "clip_fraction_above_0.25"}
            elif rising_falls:
                self.switch = {"step": step, "reason": "validation_falls_increased"}
            elif step >= AGGRESSIVE_STEPS:
                self.switch = {"step": step, "reason": "scheduled_250k_transition"}
        return self.settings
