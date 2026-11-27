"""Create training run directories and save source-compatible policy artifacts."""

import json
from datetime import datetime, timezone
from itertools import count
from pathlib import Path

import onnx
import torch
from torch import nn

from rpl_mjlab.assets import ASSET_ROOT
from rpl_mjlab.learning.presets import EXPERTS
from rpl_mjlab.robots.g1.config import G1, JOINT_NAMES


def create_run_directory(root: Path, training_name: str) -> Path:
    """Reserve a UTC-prefixed run directory, including when launches share a timestamp."""
    root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    stem = f"{timestamp}-{training_name}-locomotion"
    for index in count(1):
        name = stem if index == 1 else f"{stem}-{index:02d}"
        path = root / name
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return path


class DecoupledActorOnnx(nn.Module):
    def __init__(self, actors, keys):
        super().__init__()
        self.keys = keys
        self.actor_modules = nn.ModuleDict({key: actors[key] for key in keys})

    def forward(self, *actor_obs_list):
        return torch.cat([
            self.actor_modules[key].act_inference({"actor_obs": obs})
            for key, obs in zip(self.keys, actor_obs_list, strict=True)
        ], dim=1)


def save_checkpoint(state: dict, path: Path) -> None:
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def export_expert(path: Path, actors, keys, obs_dims, device, checkpoint_metadata) -> None:
    profile = checkpoint_metadata["experiment_config"]["profile"]
    export_policy(path, actors, keys, obs_dims, device, checkpoint_metadata,
                  policy="ppo_ma", opset=13, command_ranges=EXPERTS[profile]["command_ranges"])


def export_policy(path, actors, keys, obs_dims, device, checkpoint_metadata, *, policy, opset, command_ranges):
    urdf = ASSET_ROOT / "robots" / G1["urdf_file"]
    metadata = {
        "dof_names": JOINT_NAMES,
        "kp": G1["kp"],
        "kd": G1["kd"],
        "command_ranges": command_ranges,
        "robot_urdf": urdf.read_text(),
        "robot_urdf_path": str(urdf.relative_to(ASSET_ROOT)),
        "policy": policy,
        "body_keys": list(keys),
        **checkpoint_metadata,
    }
    temporary = path.with_suffix(".onnx.tmp")
    torch.onnx.export(
        DecoupledActorOnnx(actors, keys),
        tuple(torch.zeros(1, obs_dims[key], device=device) for key in keys),
        temporary,
        input_names=[f"actor_obs_{key}" for key in keys],
        output_names=["action"],
        opset_version=opset,
        dynamo=False,
    )
    model = onnx.load(temporary)
    onnx.helper.set_model_props(model, {key: json.dumps(value) for key, value in metadata.items()})
    onnx.checker.check_model(model)
    onnx.save(model, temporary)
    temporary.replace(path)
