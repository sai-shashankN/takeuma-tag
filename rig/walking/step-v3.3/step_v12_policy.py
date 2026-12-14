"""SB3 policy preserving the original observation-prefix matrix multiply."""

from stable_baselines3.common.policies import ActorCriticPolicy
import torch
from torch import nn

from lift_v8g_policy import PrefixLinear


class V12Policy(ActorCriticPolicy):
    def __init__(self, *args, teacher_width, **kwargs):
        self.teacher_width = teacher_width
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        for network in (self.mlp_extractor.policy_net, self.mlp_extractor.value_net):
            network[0] = PrefixLinear(network[0], self.teacher_width)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_constructor_parameters(self):
        return {**super()._get_constructor_parameters(), "teacher_width": self.teacher_width}


class CarryActionHead(nn.Module):
    def __init__(self, features, legacy_actions, extra_actions):
        super().__init__()
        self.legacy = nn.Linear(features, legacy_actions)
        self.extra = nn.Linear(features, extra_actions)
        nn.init.zeros_(self.extra.weight)
        nn.init.zeros_(self.extra.bias)

    def forward(self, features):
        return torch.cat((self.legacy(features), self.extra(features)), dim=-1)


class CarryAuthorityPolicy(V12Policy):
    """Keep the legacy action projection intact and append a zero-mean delta head."""

    def __init__(self, *args, legacy_actions, **kwargs):
        self.legacy_actions = legacy_actions
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        head = self.action_net
        self.action_net = CarryActionHead(head.in_features, self.legacy_actions,
                                           head.out_features - self.legacy_actions)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_constructor_parameters(self):
        return {**super()._get_constructor_parameters(), "legacy_actions": self.legacy_actions}
