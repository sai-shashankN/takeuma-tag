"""SB3 actor with a straight-through cap in teacher Gaussian coordinates."""

import torch
from torch.nn import functional as F

from lift_v8e_policy import LiftV8EPolicy


class CappedMean(torch.nn.Linear):
    def __init__(self, layer, mask, cap):
        super().__init__(layer.in_features, layer.out_features, bias=layer.bias is not None, device=layer.weight.device, dtype=layer.weight.dtype)
        self.load_state_dict(layer.state_dict())
        self.register_buffer("compression_mask", torch.as_tensor(mask, dtype=torch.bool, device=layer.weight.device))
        self.cap = cap

    def forward(self, features):
        raw = super().forward(features)
        bounded = torch.where(self.compression_mask, raw.clamp(-self.cap, self.cap), raw)
        return bounded.detach() + (raw - raw.detach())


class PrefixLinear(torch.nn.Linear):
    """Preserve the teacher's original-width matrix multiply at initialization."""

    def __init__(self, layer, prefix_width):
        super().__init__(layer.in_features, layer.out_features, bias=layer.bias is not None, device=layer.weight.device, dtype=layer.weight.dtype)
        self.load_state_dict(layer.state_dict())
        self.prefix_width = prefix_width

    def forward(self, features):
        width = self.prefix_width
        prefix = F.linear(features[..., :width].contiguous(), self.weight[:, :width].contiguous(), self.bias)
        return prefix + F.linear(features[..., width:], self.weight[:, width:])


class LiftV8GPolicy(LiftV8EPolicy):
    def __init__(self, *args, compression_mask, mean_cap, teacher_width, **kwargs):
        self.compression_mask = tuple(compression_mask)
        self.mean_cap = mean_cap
        self.teacher_width = teacher_width
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        if self.use_sde or self.squash_output or len(self.compression_mask) != self.action_net.out_features:
            raise ValueError("v8g expects an unsquashed diagonal Gaussian and one cap flag per action")
        first = self.mlp_extractor.policy_net[0]
        if not isinstance(first, torch.nn.Linear) or first.in_features != self.teacher_width + 4:
            raise ValueError("v8g expects a flat v6 observation prefix followed by four v8 features")
        self.mlp_extractor.policy_net[0] = PrefixLinear(first, self.teacher_width)
        self.action_net = CappedMean(self.action_net, self.compression_mask, self.mean_cap)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_constructor_parameters(self):
        data = super()._get_constructor_parameters()
        return {**data, "compression_mask": self.compression_mask, "mean_cap": self.mean_cap,
                "teacher_width": self.teacher_width}
