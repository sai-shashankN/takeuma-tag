"""SB3 policy preserving the original observation-prefix matrix multiply."""

from stable_baselines3.common.policies import ActorCriticPolicy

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
