"""Shared PPO-MA actor construction and deterministic inference."""

import torch

from rpl_mjlab._vendor.holosoma.ppo.ppo_modules import setup_ppo_actor_module


def build_expert_actor(config, key, obs_dims, history_length, num_actions, device):
    module = getattr(config.module_dict, f"actor_{key}")
    noise_std = getattr(config, f"init_noise_std_{key}")
    return setup_ppo_actor_module(
        obs_dim_dict=obs_dims,
        module_config=module,
        num_actions=num_actions,
        init_noise_std=noise_std,
        device=device,
        history_length={group: history_length[group] for group in module.input_dim},
    )


def mean_actions(actors, keys, observations_by_body):
    return torch.cat([
        actors[key].act_inference({"actor_obs": observations_by_body[key]})
        for key in keys
    ], dim=1)
