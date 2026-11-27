"""Resolve the released checkpoint tree and construct terrain-routed teachers."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from rpl_mjlab._vendor.holosoma.ppo.moe import MoETerrainEncoderActor, MoETerrainMLPActor
from rpl_mjlab._vendor.holosoma.ppo.student_teacher_modules import (
    STActor, STActorVisionTransformerEncoder,
)
from rpl_mjlab.learning.presets import make_module_config


def make_dagger_actor(env, spec, num_actions, noise_std):
    config = make_module_config(spec)
    actor_type = {
        "MLP": STActor,
        "VisionTransformerEncoder": STActorVisionTransformerEncoder,
        "MoEMLP": MoETerrainMLPActor,
        "MoECNNEncoder": MoETerrainEncoderActor,
    }[config.type]
    return actor_type(
        obs_dim_dict=env.observation_dims, module_config_dict=config,
        num_actions=num_actions, init_noise_std=noise_std,
        history_length={key: env.history_length[key] for key in config.input_dim},
    ).to(env.device)


def resolve_teacher_paths(root, routes, overrides, cache_dir):
    paths = {}
    for route in routes:
        source = overrides.get(route)
        if source and source.startswith("wandb://"):
            paths[route] = _cache_wandb_checkpoint(source, cache_dir)
        elif source:
            paths[route] = Path(source)
        else:
            # Match the released first-run-directory / first-.pt selection.
            folder = Path(root) / route
            run = next((p for p in folder.iterdir() if p.is_dir()), None) if folder.is_dir() else None
            path = next((p for p in run.iterdir() if p.suffix == ".pt"), None) if run else None
            if path is None:
                raise FileNotFoundError(f"No teacher checkpoint for {route} under {folder}")
            paths[route] = path
        if not paths[route].is_file():
            raise FileNotFoundError(f"Teacher checkpoint for {route}: {paths[route]}")
    return paths


def _cache_wandb_checkpoint(uri, cache_dir):
    import wandb

    entity, project, run, name = uri.removeprefix("wandb://").split("/", maxsplit=3)
    filename = Path(name)
    if not all((entity, project, run, name)) or filename.is_absolute() or ".." in filename.parts:
        raise ValueError(f"Invalid W&B teacher checkpoint URI: {uri}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / (sha256(uri.encode()).hexdigest() + ".pt")
    if not path.is_file():
        with TemporaryDirectory(dir=cache_dir) as directory:
            remote = wandb.Api().run(f"{entity}/{project}/{run}").file(name)
            remote.download(root=directory, replace=True)
            (Path(directory) / filename).replace(path)
    return path


def load_teacher_weights(teachers, paths):
    for idx, path in enumerate(paths.values()):
        data = torch.load(path, map_location="cpu", weights_only=True)
        states = data["actor_model_state_dict"]
        for key, teacher in teachers.items():
            teacher.experts[idx].load_state_dict(states[key])
    for teacher in teachers.values():
        teacher.eval()
        teacher.requires_grad_(False)
