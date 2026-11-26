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


def make_ppo_config(settings: dict) -> PPOMAConfig:
    for name in ("actor_optimizer", "critic_optimizer"):
        if settings[name]["_target_"] != "torch.optim.AdamW":
            raise ValueError(f"Released PPO-MA requires AdamW for {name}")
    module_configs = {}
    for name, module in settings["module_dict"].items():
        layer = LayerConfig(**{
            field.name: module["layer_config"][field.name] for field in fields(LayerConfig)
        })
        module_configs[name] = ModuleConfig(
            module["type"], list(module["input_dim"]), list(module["output_dim"]), layer
        )
    return PPOMAConfig(
        module_dict=PPOMultiModuleDictConfig(**module_configs),
        **{
            field.name: settings[field.name]
            for field in fields(PPOMAConfig)
            if field.name != "module_dict"
        },
    )
