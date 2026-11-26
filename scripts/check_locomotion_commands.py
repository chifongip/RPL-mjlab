"""Check the expert and distillation command profiles against the release."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

ROUTES = ("stepping_stones_columns", "slopes", "stairs_up", "stairs_down", "slope_up", "slope_down")
SEED = 405


def capture_reference(path):
    from rpl_training.config_values.command import (
        g1_29dof_rpl_command_distill,
        g1_29dof_rpl_command_expert,
    )
    from rpl_training.config_values.robot import g1_29dof_falcon
    from rpl_training.terms.command import HeadingLocomotionCommand

    count = 600
    ids = torch.arange(count)
    routes = ids % len(ROUTES)
    yaw = torch.linspace(-3.14, 3.14, count) / 2
    quat = torch.stack((yaw.cos(), torch.zeros_like(yaw), torch.zeros_like(yaw), yaw.sin()), 1)
    env = SimpleNamespace(
        num_envs=count, device="cpu", is_evaluating=False, robot_config=g1_29dof_falcon,
        base_quat=quat[:, [1, 2, 3, 0]],
        command_height_scale=torch.full((count, 1), 0.1),
        waist_command_scale=torch.full((count, 1), 0.1),
    )
    terrain = SimpleNamespace(terrain_type_names=list(ROUTES), terrain_type_idx=routes)
    env.terrain_manager = SimpleNamespace(get_state=lambda _: terrain)
    fixture = {"quat": quat, "routes": routes}
    for name, cfg in (("expert", g1_29dof_rpl_command_expert), ("distill", g1_29dof_rpl_command_distill)):
        term = HeadingLocomotionCommand(cfg.setup_terms["locomotion_command"], env)
        term.setup()
        torch.manual_seed(SEED)
        term.reset(ids)
        fixture[name] = term.commands
    torch.save(fixture, path)


def check_port(path, device):
    from rpl_mjlab.tasks.locomotion_command import RplLocomotionCfg

    expected = torch.load(path, map_location=device, weights_only=True)
    routes = expected["routes"]
    count = len(routes)
    cfg = SimpleNamespace(sub_terrains={
        name: SimpleNamespace(route=name) for name in ROUTES
    })
    terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_generator=cfg), terrain_types=routes)
    robot = SimpleNamespace(indexing=SimpleNamespace(free_joint_q_adr=slice(None)))

    class Scene(dict):
        pass

    scene = Scene(robot=robot)
    scene.terrain = terrain
    qpos = torch.cat((torch.zeros(count, 3, device=device), expected["quat"]), 1)
    env = SimpleNamespace(
        scene=scene, num_envs=count, device=device, step_dt=0.02,
        rpl_stone_mask=routes == 0, sim=SimpleNamespace(data=SimpleNamespace(qpos=qpos)),
    )
    for profile in ("expert", "distill"):
        term = RplLocomotionCfg(distill=profile == "distill").build(env)
        torch.manual_seed(SEED)
        term.reset(term.env_ids)
        command = term.command
        if device == "cpu":
            error = (command - expected[profile]).abs()
            try:
                torch.testing.assert_close(command, expected[profile], atol=1e-7, rtol=0)
            except AssertionError as exc:
                row = int(error.argmax()) // command.shape[1]
                raise AssertionError(
                    f"{profile} row {row}, max error per command: {error.max(dim=0).values.tolist()}"
                    f"\nMJLab {command[row].tolist()}\nRPL {expected[profile][row].tolist()}"
                ) from exc
        walking = command[:, 4] == 1
        assert (command[:, 1] == 0).all()
        assert (command[env.rpl_stone_mask, 2:4] == 0).all()
        assert (command[walking, 5:] == 0).all()
        assert (command[~walking, :3] == 0).all()
        relevant = routes < 4 if profile == "distill" else torch.ones_like(routes, dtype=torch.bool)
        assert ((command[:, 0] == 0) & walking & relevant).any()  # tapping
    env.episode_length_buf = torch.full((count,), 500, device=device, dtype=torch.long)
    for speed in (0.0, 0.5):
        term = RplLocomotionCfg(fixed_forward_mps=speed).build(env)
        expected_command = torch.zeros_like(term.command)
        expected_command[:, 0] = speed
        expected_command[:, 4] = float(speed != 0)
        term.reset(term.env_ids)
        torch.testing.assert_close(term.command, expected_command)
        term.compute(env.step_dt)
        torch.testing.assert_close(term.command, expected_command)
    print(f"{device}: expert and distillation command checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.reference:
        capture_reference(args.fixture)
    else:
        check_port(args.fixture, args.device)
