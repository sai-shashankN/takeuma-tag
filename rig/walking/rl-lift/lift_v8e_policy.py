"""Training-only stabilization for the existing clipped v8 Gaussian."""

import math
import weakref

import torch

from lift_v8_policy import LiftV8Policy
from lift_v8e_training import MAX_STD, MIN_STD, actor_key, anchor_gradient


class LiftV8EPolicy(LiftV8Policy):
    anchor_beta = 0.

    def init_bc_actor(self, teacher, requested_std):
        if self.share_features_extractor and next(self.features_extractor.parameters(), None) is not None:
            raise ValueError("v8e expects the BC checkpoint's parameter-free shared feature extractor")
        source = teacher.state_dict()
        current = self.state_dict()
        for key, value in current.items():
            if actor_key(key):
                if key not in source or value.shape != source[key].shape:
                    raise ValueError(f"BC actor shape mismatch for {key}")
                current[key] = source[key]
        self.load_state_dict(current)
        requested = torch.as_tensor(requested_std, dtype=self.log_std.dtype, device=self.log_std.device)
        with torch.no_grad():
            self.log_std.copy_(requested.log())
            self.clamp_std()
            expected = requested.clamp(MIN_STD, MAX_STD).log()
            if not torch.allclose(self.log_std, expected, rtol=0., atol=1e-6):
                raise RuntimeError("v8e log_std override failed")
        self._bc_ref = weakref.ref(teacher)
        self.anchor_beta = 0.
        self.actor_is_frozen = False
        self.update_grad_norms = []
        self.update_anchor_losses = []
        self.optimizer.register_step_pre_hook(self._record_grad_norm)
        self.optimizer.register_step_post_hook(self._clamp_after_step)

    def set_rollout_phase(self, frozen, beta):
        if frozen != self.actor_is_frozen:
            for key, parameter in self.named_parameters():
                if key == "log_std" or actor_key(key):
                    parameter.requires_grad_(not frozen)
            self.actor_is_frozen = frozen
        self.anchor_beta = beta

    def clamp_std(self):
        with torch.no_grad():
            self.log_std.clamp_(math.log(MIN_STD), math.log(MAX_STD))

    def _clamp_after_step(self, _optimizer, _args, _kwargs):
        self.clamp_std()

    def _record_grad_norm(self, _optimizer, _args, _kwargs):
        grads = [parameter.grad.detach().norm() for parameter in self.parameters() if parameter.grad is not None]
        self.update_grad_norms.append(float(torch.linalg.vector_norm(torch.stack(grads))) if grads else 0.)

    def evaluate_actions(self, obs, actions):
        if self.anchor_beta == 0.:
            return super().evaluate_actions(obs, actions)
        teacher = self._bc_ref()
        if teacher is None:
            raise RuntimeError("frozen BC reference was released")
        with torch.no_grad():
            mu_bc = teacher.get_distribution(obs).distribution.mean
        beta = self.anchor_beta

        def forward_hook(_layer, _inputs, mean):
            raw = mean.detach()
            loss = float(beta * (raw - mu_bc).square().mean() / raw.shape[-1])
            derivative = anchor_gradient(raw, mu_bc, beta)

            def add_anchor(gradient):
                self.update_anchor_losses.append(loss)
                return gradient + derivative

            mean.register_hook(add_anchor)

        handle = self.action_net.register_forward_hook(forward_hook)
        try:
            return super().evaluate_actions(obs, actions)
        finally:
            handle.remove()
