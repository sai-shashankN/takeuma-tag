"""The original Gaussian policy with a training-only mean-bound penalty."""

from stable_baselines3.common.policies import ActorCriticPolicy

from lift_gaussian import mean_bound_gradient


class LiftV8Policy(ActorCriticPolicy):
    @staticmethod
    def _regularize_mean(_layer, _inputs, mean):
        if mean.requires_grad:
            penalty_gradient = mean_bound_gradient(mean.detach())
            mean.register_hook(lambda ppo_gradient: ppo_gradient + penalty_gradient)

    def evaluate_actions(self, obs, actions):
        # Add the penalty derivative before PPO's gradient clipping. Rollout,
        # inference and the forward log probability are exactly the usual ones.
        handle = self.action_net.register_forward_hook(self._regularize_mean)
        try:
            return super().evaluate_actions(obs, actions)
        finally:
            handle.remove()
