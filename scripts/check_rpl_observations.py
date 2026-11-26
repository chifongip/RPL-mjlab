"""Compare the expert observation layout, noise, and history against Holosoma."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

SEED = 756
WORLDS = 3


def capture(path):
    from holosoma.managers.observation.manager import ObservationManager
    from rpl_training.config_values.observation import g1_29dof_rpl_history_wolinvel_hm_noise

    torch.manual_seed(SEED)
    data = {
        name: torch.rand((WORLDS, width)) - 0.5
        for name, width in (
            ("pos", 29), ("default", 29), ("vel", 29), ("action", 29), ("command", 9),
            ("reference", 14), ("lin_vel", 3), ("ang_vel", 3), ("force", 6), ("grid", 160),
        )
    }
    roots = torch.zeros(WORLDS, 13)
    roots[:, 2] = 0.8
    roots[:, 6] = 1.0
    roots[:, 7:10] = data["lin_vel"]
    roots[:, 10:13] = data["ang_vel"]
    terrain = SimpleNamespace(height_measurements=lambda: data["grid"])
    config = g1_29dof_rpl_history_wolinvel_hm_noise
    env = SimpleNamespace(
        num_envs=WORLDS, device="cpu",
        simulator=SimpleNamespace(
            robot_root_states=roots, dof_pos=data["pos"], dof_vel=data["vel"],
        ),
        base_quat=roots[:, 3:7],
        default_dof_pos=data["default"],
        action_manager=SimpleNamespace(action=data["action"]),
        command_manager=SimpleNamespace(commands=data["command"]),
        command_base_height_nominal=0.75,
        ref_upper_dof_pos=data["reference"],
        left_ee_apply_force=data["force"][:, :3],
        right_ee_apply_force=data["force"][:, 3:],
        terrain_manager=SimpleNamespace(get_state=lambda _: terrain),
        lidar_height_offset=0.7,
    )
    expected = {"data": data, "roots": roots}
    for key in ("noisy", "clean"):
        if key == "clean":
            config = replace(
                config, groups={name: replace(group, enable_noise=False) for name, group in config.groups.items()}
            )
        manager = ObservationManager(config, env, "cpu")
        torch.manual_seed(SEED)
        live = manager.compute()
        preview = manager.compute(modify_history=False)
        manager.reset(torch.tensor([1]))
        after_reset = manager.compute()
        expected[key] = (live, preview, after_reset)
    torch.save(expected, path)


def check_port(path, device):
    from mjlab.managers.observation_manager import ObservationManager
    from rpl_mjlab.tasks.observation_history import ObservationHistory
    from rpl_mjlab.tasks.observations import set_loco_manip_observations

    expected = torch.load(path, map_location=device, weights_only=True)
    data, roots = expected["data"], expected["roots"]
    qpos = roots[:, [0, 1, 2, 6, 3, 4, 5]]
    robot = SimpleNamespace(
        indexing=SimpleNamespace(free_joint_q_adr=slice(None)),
        data=SimpleNamespace(
            root_link_ang_vel_b=data["ang_vel"], root_com_lin_vel_b=data["lin_vel"],
            projected_gravity_b=qpos.new_tensor([0.0, 0.0, -1.0]).expand(WORLDS, 3),
            joint_pos=data["pos"], default_joint_pos=data["default"], joint_vel=data["vel"],
        ),
    )
    env = SimpleNamespace(
        num_envs=WORLDS, device=device, scene={"robot": robot},
        sim=SimpleNamespace(data=SimpleNamespace(qpos=qpos)),
        action_manager=SimpleNamespace(
            action=data["action"], get_term=lambda _: SimpleNamespace(joint_ids=slice(None))
        ),
        command_manager=SimpleNamespace(
            get_command={"locomotion_command": data["command"], "upper_body_ref_pose": data["reference"]}.__getitem__
        ),
        rpl_hand_forces_b=data["force"].reshape(WORLDS, 2, 3),
        rpl_heightfield=SimpleNamespace(relative_scan=lambda root, _: (root[:, 2:3] - 0.7 - data["grid"]).clamp(-0.5, 0.5)),
    )
    for key in (("noisy", "clean") if device == "cpu" else ("clean",)):
        cfg = SimpleNamespace(observation_history={})
        set_loco_manip_observations(cfg, distill=False, height_noise=0.1)
        if key == "clean":
            for group in cfg.observations.values():
                group.enable_corruption = False
        manager = ObservationManager(cfg.observations, env)
        histories = {}
        for name, history_cfg in cfg.observation_history.items():
            widths = {
                field: shape[0] for field, shape in zip(
                    manager.active_terms[name], manager.group_obs_dim[name], strict=True
                )
            }
            histories[name] = ObservationHistory(history_cfg, widths, WORLDS, device)

        def observe(advance):
            raw = {name: manager.compute_group(name) for name in manager.active_terms}
            for name, history in histories.items():
                raw[name] = history.compute(raw[name], advance=advance)
            return raw

        torch.manual_seed(SEED)
        live = observe(True)
        preview = observe(False)
        for history in histories.values():
            history.reset(torch.tensor([1], device=device))
        after_reset = observe(True)
        for actual, baseline in zip((live, preview, after_reset), expected[key], strict=True):
            for name in baseline:
                torch.testing.assert_close(actual[name], baseline[name], atol=1e-6, rtol=0)
    print(f"{device}: expert observations match the released layout, scaling, and history")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.reference:
        capture(args.fixture)
    else:
        check_port(args.fixture, args.device)
