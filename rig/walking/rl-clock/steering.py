"""Route the yaw command to opposite sagittal swing adjustments."""

import math

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization, MLP
from torch import nn

from env import M4_MAX_YAW_RATE, SWING_RATIO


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


def load_steering_weights(model, state):
    """Load an M4 network or extend an M3 input with neutral yaw parameters."""
    target = model.state_dict()
    state = dict(state)
    for key in ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std", "mlp.0.weight"):
        old, new = state[key], target[key]
        if old.shape[:-1] == new.shape[:-1] and old.shape[-1] + 1 == new.shape[-1]:
            state[key] = torch.cat((old, new[..., -1:] if key != "mlp.0.weight"
                                    else torch.zeros_like(new[..., -1:])), dim=-1)
    if "mlp.yaw_gain" in target and "mlp.yaw_gain" not in state:
        state["mlp.yaw_gain"] = torch.zeros_like(target["mlp.yaw_gain"])
    model.load_state_dict(state)
