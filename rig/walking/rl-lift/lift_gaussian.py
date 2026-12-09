"""Raw Gaussian action means and the v8 training regularizer."""

from math import prod


MEAN_BOUND_WEIGHT = .005


def gaussian_mean(model, observation):
    import torch

    if model.policy.squash_output:
        raise ValueError("lift recentering expects the unsquashed Gaussian checkpoint")
    tensor, vectorized = model.policy.obs_to_tensor(observation)
    with torch.no_grad():
        mean = model.policy.get_distribution(tensor).distribution.mean.cpu().numpy()
    return mean if vectorized else mean[0]


def mean_bound_gradient(mean, weight=MEAN_BOUND_WEIGHT):
    """Gradient of weight * mean(max(0, abs(raw_mean) - 1)^2)."""
    return (2. * weight / prod(mean.shape)) * (mean - mean.clip(-1., 1.))
