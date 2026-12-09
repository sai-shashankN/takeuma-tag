"""Torch-free configuration and guards for optional v8e PPO."""

from dataclasses import dataclass
from math import isfinite, prod

import numpy as np


MIN_STD, MAX_STD = .02, .20
ACTOR_PREFIXES = ("features_extractor.", "pi_features_extractor.",
                  "mlp_extractor.policy_net.", "action_net.")


@dataclass(frozen=True)
class V8EOptions:
    init_std: float = .10
    init_std_from_demos: bool = False
    critic_warmup_steps: int = 100_000
    bc_beta: float = 5.
    bc_beta_min: float = .5
    bc_decay_steps: int = 300_000

    def __post_init__(self):
        if not MIN_STD <= self.init_std <= MAX_STD:
            raise ValueError("init std must be in [0.02, 0.20]")
        if self.critic_warmup_steps < 0 or self.bc_decay_steps <= 0:
            raise ValueError("warm-up must be nonnegative and anchor decay must be positive")
        if not all(isfinite(x) for x in (self.bc_beta, self.bc_beta_min)) or not (
            self.bc_beta == self.bc_beta_min == 0. or 0. < self.bc_beta_min <= self.bc_beta
        ):
            raise ValueError("use 0 < beta-min <= beta, or set both to zero for the ablation")

    def actor_frozen(self, rollout_start):
        return rollout_start < self.critic_warmup_steps

    def beta_at(self, rollout_start):
        elapsed = rollout_start - self.critic_warmup_steps
        if elapsed < 0:
            return 0.
        fraction = min(1., elapsed / self.bc_decay_steps)
        return self.bc_beta + (self.bc_beta_min - self.bc_beta) * fraction

    def std_vector(self, checkpoint, n_act):
        if not self.init_std_from_demos:
            return np.full(n_act, self.init_std)
        with np.load(checkpoint.with_suffix(".npz")) as data:
            targets, mask = data["target"], data["active"].astype(bool)
            if (targets.ndim != 2 or targets.shape[1] != n_act or mask.shape != (len(targets),)
                    or mask.sum() < 2 or not np.isfinite(targets[mask]).all()):
                raise ValueError("BC dataset needs at least two finite active targets with matching action width")
            return targets[mask].std(axis=0)


class FallGuard:
    def __init__(self):
        self.baseline = None
        self.consecutive = 0

    def observe(self, falls, step):
        if step == 0:
            self.baseline = falls
            return False
        if self.baseline is None:
            raise RuntimeError("fall guard requires the step-zero validation result")
        self.consecutive = self.consecutive + 1 if falls > 2 * self.baseline else 0
        return self.consecutive >= 2


def actor_key(name):
    return name.startswith(ACTOR_PREFIXES)


def anchor_gradient(raw_mean, bc_mean, beta):
    return (2. * beta / (prod(raw_mean.shape) * raw_mean.shape[-1])) * (raw_mean - bc_mean)
