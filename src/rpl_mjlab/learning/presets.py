"""Build the PPO-MA settings captured from the three released experts."""

import json
from copy import deepcopy
from dataclasses import fields
from pathlib import Path

from rpl_mjlab._vendor.holosoma.ppo.config import (
    LayerConfig,
    ModuleConfig,
    PPOMAConfig,
    PPOMultiModuleDictConfig,
)

_PRESETS = json.loads(Path(__file__).with_name("expert_presets.json").read_text())
EXPERTS = _PRESETS["training"]
JOINT_SYMMETRY = _PRESETS["robot"]


def expert_algorithm_settings():
    return deepcopy(_PRESETS["algo"])


def make_module_config(module: dict) -> ModuleConfig:
    layer_settings = module["layer_config"]
    layer = LayerConfig(**{
        field.name: layer_settings[field.name] for field in fields(LayerConfig)
        if field.name in layer_settings
    })
    return ModuleConfig(
        module["type"], list(module["input_dim"]), list(module["output_dim"]), layer
    )


def make_ppo_config(settings: dict) -> PPOMAConfig:
    for name in ("actor_optimizer", "critic_optimizer"):
        if settings[name]["_target_"] != "torch.optim.AdamW":
            raise ValueError(f"Released PPO-MA requires AdamW for {name}")
    module_configs = {name: make_module_config(module) for name, module in settings["module_dict"].items()}
    return PPOMAConfig(
        module_dict=PPOMultiModuleDictConfig(**module_configs),
        log_raw_episode=settings.get("log_raw_episode", False),
        **{
            field.name: settings[field.name]
            for field in fields(PPOMAConfig)
            if field.name not in ("module_dict", "log_raw_episode")
        },
    )
