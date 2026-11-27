"""Source DAgger actor wrappers."""

from __future__ import annotations

import torch

from .ppo_modules import PPOActor, PPOActorEncoder, PPOActorVisionTransformerEncoder


class STActor(PPOActor):
    """Deterministic MLP actor used for both student and teacher in DAgger."""

    is_recurrent = False

    def act(self, policy_state_dict):
        self.update_distribution(policy_state_dict["actor_obs"])
        return self.action_mean

    def get_encoder_output(self) -> torch.Tensor | None:
        return None


class STActorEncoder(PPOActorEncoder):
    """Deterministic encoder actor (MLP/CNN encoder + MLP head)."""

    is_recurrent = False

    def act(self, policy_state_dict):
        super().act(policy_state_dict)
        return self.action_mean

    def get_encoder_output(self) -> torch.Tensor:
        return self.actor_encoder_obs


class STActorVisionTransformerEncoder(PPOActorVisionTransformerEncoder):
    """Deterministic vision-transformer actor."""

    is_recurrent = False

    def act(self, policy_state_dict):
        super().act(policy_state_dict)
        return self.action_mean

    def get_encoder_output(self) -> torch.Tensor:
        return self.actor_encoder_obs
