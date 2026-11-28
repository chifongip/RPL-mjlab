"""Compare both DAgger students and all four routed teachers with pinned Holosoma."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

ROUTES = {"stepping_stones_columns": 0.35, "slopes": 0.15, "stairs_up": 0.25, "stairs_down": 0.25}
KEYS = ("lower_body", "upper_body")
SIZES = (15, 14)
DIMS = {
    "actor_state_obs": 575, "actor_teacher_state_obs": 575, "perception_obs": 5184,
    "perception_obs_wo_noise": 160, "command_lin_vel_obs": 2,
}
HISTORY = {
    "actor_state_obs": 5, "actor_teacher_state_obs": 5, "perception_obs": 2,
    "perception_obs_wo_noise": 1, "command_lin_vel_obs": 1,
}


def checkpoint_paths(root):
    return {name: next((root / name).glob("*/*.pt")) for name in ROUTES}


def build_reference(paths):
    from holosoma.agents.dagger.dagger_ma_moe import DAggerMultiActorMoE
    from holosoma.agents.modules.module_utils import setup_student_teacher_actor_module
    from rpl_training.config_values.experiment import g1_29dof_rpl_distill

    config = g1_29dof_rpl_distill.algo.config
    learner = DAggerMultiActorMoE.__new__(DAggerMultiActorMoE)
    learner.config = config
    learner.is_multi_gpu = False
    learner.use_critic = False
    learner.use_encoder_loss = dict.fromkeys(KEYS, False)
    learner.per_actor_loss_types = dict.fromkeys(KEYS, "mse")
    learner.terrain_types = list(ROUTES)
    learner.expert_ids = torch.arange(len(ROUTES))
    learner.keys = KEYS
    learner.actors = {}
    teachers = {}
    for key, size in zip(KEYS, SIZES):
        student_spec = getattr(config.module_dict, f"actor_{key}")
        teacher_spec = getattr(config.module_dict, f"actor_teacher_{key}")
        teacher_spec = replace(teacher_spec, layer_config=replace(
            teacher_spec.layer_config, terrain_types=list(ROUTES), terrain_proportions=list(ROUTES.values()),
        ))
        noise = getattr(config, f"init_noise_std_{key}")
        learner.actors[key], teachers[key] = (
            setup_student_teacher_actor_module(DIMS, spec, size, noise, "cpu",
                                               {name: HISTORY[name] for name in spec.input_dim})
            for spec in (student_spec, teacher_spec)
        )
    for idx, path in enumerate(paths.values()):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        for key in KEYS:
            teachers[key].experts[idx].load_state_dict(checkpoint["actor_model_state_dict"][key])
            teachers[key].eval()
    learner.actor_learning_rates = dict.fromkeys(KEYS, config.actor_learning_rate)
    learner.actor_optimizers = {
        key: torch.optim.Adam(actor.parameters(), lr=config.actor_learning_rate)
        for key, actor in learner.actors.items()
    }
    learner.critic_optimizers = {}
    learner._setup_schedulers()
    learner._setup_warmup()
    return learner, teachers, learner.actor_optimizers


def build_port(paths):
    from rpl_mjlab.learning.dagger_ma import DAggerMultiActorMoE
    from rpl_mjlab.learning.distill_config import distillation_settings

    preset = distillation_settings()
    learner = DAggerMultiActorMoE.__new__(DAggerMultiActorMoE)
    learner.env = SimpleNamespace(
        observation_dims={**DIMS, "critic_state_obs": 124},
        history_length=HISTORY, device="cpu", num_envs=8,
        robot_config=SimpleNamespace(lower_dof_names=list(range(15)), upper_dof_names=list(range(14))),
    )
    learner.device = "cpu"
    learner.world_size = 1
    learner.keys = KEYS
    learner.config = preset["algo"]
    learner.terrain_types = tuple(ROUTES)
    learner.terrain_proportions = list(ROUTES.values())
    learner.teacher_paths = paths
    learner.setup()
    return learner, learner.teachers, learner.optimizers


def tensors(models):
    return {f"{key}/{name}": tensor.detach().clone() for key, model in models.items()
            for name, tensor in model.state_dict().items()}


def measure(learner, teachers, optimizers, source):
    generator = torch.Generator().manual_seed(929)
    batch_size = 8
    route = torch.tensor([[2], [0], [3], [1], [0], [1], [2], [3]], dtype=torch.float32)
    results = {}
    for key in KEYS:
        actor = learner.actors[key]
        states = torch.randn(batch_size, 575, generator=generator)
        teacher_states = torch.randn(batch_size, 575, generator=generator)
        if key == "lower_body":
            states = torch.cat((states, torch.randn(batch_size, 5186, generator=generator)), dim=1)
            teacher_states = torch.cat((teacher_states, torch.randn(batch_size, 160, generator=generator)), dim=1)
            tokens = actor.actor_module.encoder.vision_pos_encoding
            assert tuple(tokens.shape) == (1, 32, 64)
        with torch.no_grad():
            teacher_input = {"actor_obs": teacher_states, "route_obs": route}
            if not source:
                teacher_input["route_rows"] = {
                    idx: (route[:, 0] == idx).nonzero(as_tuple=True)[0] for idx in range(len(ROUTES))
                }
            target = teachers[key].act(teacher_input)
            for idx, expert in enumerate(teachers[key].experts):
                mask = route[:, 0] == idx
                torch.testing.assert_close(target[mask], expert.act({"actor_obs": teacher_states[mask]}))
            results[f"{key}/teacher"] = target
            results[f"{key}/student"] = actor.act({"actor_obs": states})
        batch = {"actor_obs": states, "actions_teacher": target, "route_obs": route}
        if source:
            metrics = learner._init_loss_dict_at_training_step()
            learner._update_dagger(batch, metrics, key)
            loss = metrics[f"BC_{key}"]
            breakdown = [metrics[f"BC_{key}_{name}"] for name in ROUTES]
        else:
            loss, parts = learner._update_dagger(batch, key)
            breakdown = [parts[i] for i in range(len(ROUTES))]
        results[f"{key}/loss"] = torch.tensor([loss, *breakdown])
        results[f"{key}/warmup_start_lr"] = torch.tensor(optimizers[key].param_groups[0]["lr"])
    if source:
        learner._update_learning_rate(0)
    else:
        for scheduler in learner.warmup.values():
            scheduler.step()
    for key in KEYS:
        results[f"{key}/warmup_next_lr"] = torch.tensor(optimizers[key].param_groups[0]["lr"])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "check"))
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--teacher-root", type=Path, default=Path("src/rpl_mjlab/assets/models"))
    args = parser.parse_args()
    source = args.mode == "capture"
    torch.manual_seed(183)
    paths = checkpoint_paths(args.teacher_root)
    learner, teachers, optimizers = (build_reference if source else build_port)(paths)
    initial = tensors(learner.actors)
    metrics = measure(learner, teachers, optimizers, source)
    packet = {"initial": initial, "actions_and_losses": metrics, "updated": tensors(learner.actors)}
    if source:
        torch.save(packet, args.fixture)
        return
    reference = torch.load(args.fixture, map_location="cpu", weights_only=True)
    for group, values in packet.items():
        assert values.keys() == reference[group].keys()
        err = 0.0
        for key, value in values.items():
            expected = reference[group][key]
            torch.testing.assert_close(value, expected, atol=3e-6, rtol=3e-5, msg=f"{group}/{key}")
            err = max(err, (value - expected).abs().max().item())
        print(f"{group}: {len(values)} tensors, maximum absolute error {err:.3g}")


if __name__ == "__main__":
    main()
