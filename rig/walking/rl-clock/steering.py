"""Route the yaw command to opposite sagittal swing adjustments."""

import math

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization, MLP
from rsl_rl.modules.distribution import GaussianDistribution
from torch import nn
from torch.distributions import Normal

from env import M4_MAX_YAW_RATE, M4B_PLACEMENT_ACTIONS, M4C_PLACEMENT_ACTIONS, RHYTHM, SWING_RATIO


class PlacementGaussian(GaussianDistribution):
    """Keep exploration for the bounded steering channels near their effective targets."""

    def update(self, mlp_output):
        split = -M4C_PLACEMENT_ACTIONS
        gait, placement = mlp_output[..., :split], mlp_output[..., split:]
        center = placement.clamp(-1., 1.).detach() + (placement - placement.detach())
        gait_std = self.std_param[:split].clamp(*self.std_range)
        placement_std = self.std_param[split:].clamp(.08, .45)
        self._distribution = Normal(torch.cat((gait, center), dim=-1),
                                    torch.cat((gait_std, placement_std), dim=-1))


class SteeringNormalization(EmpiricalNormalization):
    def forward(self, obs):
        normalized = (obs - self._mean) / (self._std + self.eps)
        # The policy observation ends with clock sin/cos, four tip features, speed and yaw.
        phase_sin, phase_cos = obs[..., -10:-8], obs[..., -8:-6]
        center = math.pi * SWING_RATIO
        edge = math.cos(center)
        swing = ((phase_sin * math.sin(center) + phase_cos * math.cos(center) - edge)
                 / (1. - edge)).clamp(0., 1.)
        return torch.cat((normalized[..., :-1], obs[..., -1:], swing), dim=-1)


class SteeringMLP(MLP):
    def __init__(self, input_dim, output_dim, *, hips, **kwargs):
        super().__init__(input_dim - 1, output_dim, **kwargs)
        mask = torch.zeros((2, output_dim))
        mask[0, hips[0]], mask[1, hips[1]] = -1., 1.
        self.register_buffer("pitch_mask", mask, persistent=False)
        self.register_buffer("pitch_channels", mask.abs().sum(dim=0).bool(), persistent=False)
        self.yaw_gain = nn.Parameter(torch.zeros(2))

    def forward(self, x):
        gait = x[..., :-3]
        for layer in self:
            gait = layer(gait)
        # The inherited hip means can be far past the servo limits. Steer from the
        # effective targets so a new swing correction is visible to the actuators.
        gait = torch.where(self.pitch_channels, gait.clamp(-1., 1.), gait)
        request = x[..., -3:-2] / M4_MAX_YAW_RATE
        # Positive yaw lengthens the right swing and shortens the left swing.
        gain = torch.where(self.yaw_gain >= 0., self.yaw_gain, -self.yaw_gain).clamp_max(2.)
        gain = torch.where(request >= 0., gain[0], gain[1])
        return gait + gain * request * (x[..., -2:] @ self.pitch_mask)


class SteeringActor(MLPModel):
    def __init__(self, *args, hips, hidden_dims, activation, **kwargs):
        network = dict(class_name=SteeringMLP, hips=hips, hidden_dims=hidden_dims, activation=activation)
        super().__init__(*args, hidden_dims=hidden_dims, activation=activation, network_cfg=network, **kwargs)
        self.obs_normalizer = SteeringNormalization(self.obs_dim)


class PlacementNetwork(nn.Module):
    """Learn two swing-target offsets and a paired hip-yaw correction."""

    def __init__(self, input_dim, output_dim, *, hidden_dims, activation, m4c=False, steering_history=0):
        super().__init__()
        self.heading_features = 2 if m4c else 0
        self.gait_features = input_dim - 1 - self.heading_features - steering_history
        steering_actions = steering_history or (M4B_PLACEMENT_ACTIONS + int(m4c) + int(RHYTHM and m4c))
        self.gait = MLP(self.gait_features, output_dim - steering_actions, hidden_dims, activation)
        self.placement = MLP(input_dim, steering_actions, [32], activation)
        nn.init.zeros_(self.placement.output_layer.weight)
        nn.init.zeros_(self.placement.output_layer.bias)

    def forward(self, obs):
        gait_obs = obs[..., :self.gait_features]
        yaw = obs[..., self.gait_features:self.gait_features + 1]
        heading = obs[..., self.gait_features + 1:]
        steering_obs = torch.cat((gait_obs, 5. * yaw, heading), dim=-1)
        return torch.cat((self.gait(gait_obs), self.placement(steering_obs)), dim=-1)


class PlacementActor(MLPModel):
    def __init__(self, *args, hidden_dims, activation, m4c=False, steering_history=0, **kwargs):
        network = dict(class_name=PlacementNetwork, hidden_dims=hidden_dims, activation=activation, m4c=m4c,
                       steering_history=steering_history)
        super().__init__(*args, hidden_dims=hidden_dims, activation=activation, network_cfg=network, **kwargs)


def load_steering_weights(model, state):
    """Load an M4 network or extend an M3 input with neutral yaw parameters."""
    target = model.state_dict()
    state = dict(state)
    if "mlp.gait.0.weight" in target and "mlp.0.weight" in state:
        if "mlp.yaw_gain" in state:
            raise ValueError("Warm-start the placement actor from the M3 gait checkpoint")
        for key in list(state):
            if key.startswith("mlp."):
                state[f"mlp.gait.{key[4:]}"] = state.pop(key)
        for key in target:
            if key.startswith("mlp.placement."):
                state[key] = target[key]
    for key in ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std",
                "mlp.0.weight", "mlp.placement.0.weight"):
        if key not in target:
            continue
        old, new = state[key], target[key]
        if old.shape[:-1] == new.shape[:-1] and 0 < new.shape[-1] - old.shape[-1] <= 3:
            extension = new[..., old.shape[-1]:]
            state[key] = torch.cat((old, torch.zeros_like(extension) if key.endswith("weight")
                                    else extension), dim=-1)
    for key in ("distribution.std_param", "mlp.placement.2.weight", "mlp.placement.2.bias"):
        if key not in target:
            continue
        old, new = state[key], target[key]
        if old.shape[1:] == new.shape[1:] and 0 < new.shape[0] - old.shape[0] <= 4:
            state[key] = torch.cat((old, new[old.shape[0]:]), dim=0)
    if "mlp.yaw_gain" in target and "mlp.yaw_gain" not in state:
        state["mlp.yaw_gain"] = torch.zeros_like(target["mlp.yaw_gain"])
    model.load_state_dict(state)
