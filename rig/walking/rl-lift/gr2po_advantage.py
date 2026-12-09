"""Backend-independent advantage estimates over padded time-by-worker rollouts."""

import numpy as np


def generalized_advantage(rewards, alive, values, last_value, terminal, gamma, gae_lambda):
    """Bootstrap the final live transition at a time limit, but not a true terminal."""
    advantages = np.zeros_like(rewards, dtype=np.float64)
    future = np.zeros(rewards.shape[1])
    next_alive = np.zeros(rewards.shape[1], dtype=bool)
    next_value = last_value * ~terminal
    for t in range(len(rewards) - 1, -1, -1):
        delta = rewards[t] + gamma * next_value - values[t]
        future = np.where(alive[t], delta + gamma * gae_lambda * next_alive * future, 0.)
        advantages[t] = future
        next_value = np.where(alive[t], values[t], last_value * ~terminal)
        next_alive = alive[t]
    return advantages


def blend_advantages(group, gae, weight, epsilon):
    """Normalize each live signal over the same batch before weighting it."""
    def standardize(signal):
        return (signal - signal.mean()) / max(float(signal.std()), epsilon)

    relative = standardize(group)
    report = {"group_mean": float(group.mean()), "group_std": float(group.std()),
              "group_normalized_std": float(relative.std()), "gae_mean": None,
              "gae_std": None, "gae_normalized_std": None, "advantage_correlation": None}
    if gae is None:
        if weight != 1.:
            raise ValueError("a critic signal is required when --adv-mix is below one")
        return relative, report
    estimated = standardize(gae)
    group_std, gae_std = report["group_std"], float(gae.std())
    correlation = float(np.corrcoef(group, gae)[0, 1]) if min(group_std, gae_std) >= epsilon else None
    report.update(gae_mean=float(gae.mean()), gae_std=gae_std, gae_normalized_std=float(estimated.std()),
                  advantage_correlation=correlation)
    return (1. - weight) * estimated + weight * relative, report
