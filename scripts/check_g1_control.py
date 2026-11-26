"""Replay RPL controller fixtures and compare fixed-action flat-ground traces."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

from probe_g1_velocity_limit import isaacgym_g1

PROJECT = Path(__file__).resolve().parents[1]
REFERENCE = PROJECT / "artifacts/reference"
STEPS = 32


def _action(step, standing):
    """Hold the standing target, then perturb both sides of the robot."""
    if step < 8:
        return standing.new_zeros(standing.shape)
    return (0.12 if step % 8 < 4 else -0.12) * standing.sign()


def _trace_frame(joint_pos, root_pos, contact_forces):
    return {
        "joint_pos": joint_pos.tolist(),
        "root_pos": root_pos.tolist(),
        "foot_normal_force_n": contact_forces[:, 2].tolist(),
        "foot_contact": (contact_forces[:, 2] > 1.0).tolist(),
    }


def isaacgym_trace(config, device, *, triangle_mesh=None, position=None):
    from isaacgym import gymtorch

    # isort: split
    import torch
    from holosoma.managers.action.terms.joint_control import JointPositionActionTerm
    from rpl_training.config_values.experiment import g1_29dof_rpl_expert_stones

    robot = config["robot"]
    asset = PROJECT.parent / "RPL/thirdparty/holosoma/src/holosoma/holosoma/data/robots"
    names = robot["dof_names"]
    feet = [
        robot["body_names"].index(f"{side}_ankle_roll_link")
        for side in ("left", "right")
    ]
    with isaacgym_g1(
        config,
        asset / robot["asset"]["urdf_file"],
        device,
        1,
        flat=triangle_mesh is None,
        triangle_mesh=triangle_mesh,
        position=position,
    ) as (
        gym,
        sim,
        env_handle,
        actor,
    ):
        physics = config["simulator"]["config"]["sim"]
        source = g1_29dof_rpl_expert_stones
        joint_state = gymtorch.wrap_tensor(gym.acquire_dof_state_tensor(sim))
        root = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
        contacts = gymtorch.wrap_tensor(gym.acquire_net_contact_force_tensor(sim))
        gym.refresh_actor_root_state_tensor(sim)
        standing = torch.tensor(
            [robot["init_state"]["default_joint_angles"][name] for name in names],
            device=device,
        )
        joint_state[:, 0] = standing
        joint_state[:, 1] = 0
        gym.set_dof_state_tensor(sim, gymtorch.unwrap_tensor(joint_state))
        fake_sim = SimpleNamespace(
            dof_pos=joint_state[:, 0].view(1, -1),
            dof_vel=joint_state[:, 1].view(1, -1),
            simulator_config=source.simulator.config,
            apply_torques_at_dof=lambda torque: gym.set_dof_actuation_force_tensor(
                sim, gymtorch.unwrap_tensor(torque)
            ),
        )
        control = JointPositionActionTerm(
            source.action.terms["joint_control"],
            SimpleNamespace(
                num_envs=1,
                num_dof=29,
                device=device,
                dof_names=names,
                robot_config=source.robot,
                default_dof_pos=standing,
                torque_limits=torch.tensor(
                    robot["dof_effort_limit_list"], device=device
                ),
                simulator=fake_sim,
                log_dict={},
                _randomize_ctrl_delay=False,
                _pending_torque_rfi=(False, 0.0),
            ),
        )
        control.setup()
        props = gym.get_actor_rigid_body_properties(env_handle, actor)
        frames = []
        for step in range(STEPS):
            control.process_actions(_action(step, standing).unsqueeze(0))
            for _ in range(physics["control_decimation"]):
                control.apply_actions()
                gym.simulate(sim)
                gym.fetch_results(sim, True)
                gym.refresh_dof_state_tensor(sim)
            gym.refresh_actor_root_state_tensor(sim)
            gym.refresh_net_contact_force_tensor(sim)
            frames.append(_trace_frame(joint_state[:, 0], root[0, :3], contacts[feet]))
        return {"frames": frames, "masses": [body.mass for body in props]}


def check_controller(env, fixture):
    import torch

    from rpl_mjlab.tasks.flat_control import _low_height, _tilted

    robot = env.scene["robot"]
    control = env.action_manager.get_term("joint_control")

    def tensor(value):
        return torch.tensor(value, device=env.device)

    assert env.physics_dt == fixture["physics_dt_s"]
    assert env.cfg.decimation == fixture["control_decimation"]
    assert env.max_episode_length == 500
    assert env.cfg.seed == fixture["seed"]
    delay_draws = fixture["delay_draws"]
    torch.testing.assert_close(control.delay_steps, tensor(delay_draws["setup"]))
    env.reset()
    torch.testing.assert_close(control.delay_steps, tensor(delay_draws["reset"]))
    control.delay_steps.copy_(tensor(fixture["delay_control_steps"]))
    for decision in fixture["decisions"]:
        reset_ids = decision["reset_env_ids_before_action"]
        if reset_ids:
            keep_ids = [0, 2]
            kept_position = robot.data.joint_pos[keep_ids].clone()
            kept_action = control.delayed_actions[keep_ids].clone()
            env.reset(env_ids=tensor(reset_ids))
            torch.testing.assert_close(
                control.delay_steps[reset_ids], tensor(delay_draws["partial_reset"])
            )
            torch.testing.assert_close(robot.data.joint_pos[keep_ids], kept_position)
            torch.testing.assert_close(control.delayed_actions[keep_ids], kept_action)
            torch.testing.assert_close(
                robot.data.joint_pos[reset_ids], control.standing_pos[None]
            )
            control.delay_steps.copy_(tensor(fixture["delay_control_steps"]))
        env.action_manager.process_action(tensor(decision["action"]))
        torch.testing.assert_close(
            control.clipped_actions, tensor(decision["clipped_action"])
        )
        torch.testing.assert_close(
            control.delayed_actions, tensor(decision["delayed_action"])
        )
        for substep in decision["physics_substeps"]:
            robot.write_joint_state_to_sim(
                tensor(substep["joint_position_rad"]),
                tensor(substep["joint_velocity_rad_s"]),
            )
            env.action_manager.apply_action()
            torch.testing.assert_close(control.torques, tensor(substep["torque_nm"]))
            env.scene.write_data_to_sim()
            torque = env.sim.data.ctrl[:, robot.indexing.ctrl_ids]
            torch.testing.assert_close(torque, tensor(substep["torque_nm"]))

    env.reset()
    env.episode_length_buf[0] = env.max_episode_length - 1
    root = robot.data.default_root_state[1:2].clone()
    root[:, 2] = 0.2
    env_ids = tensor([1])
    robot.write_root_state_to_sim(root, env_ids=env_ids)
    assert _low_height(env, **env.cfg.terminations["low_height"].params).tolist() == [
        False,
        True,
        False,
    ]
    root[:, 2] = 2.0
    root[:, 3:7] = tensor([math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0])
    robot.write_root_state_to_sim(root, env_ids=env_ids)
    assert _tilted(env, **env.cfg.terminations["gravity"].params).tolist() == [
        False,
        True,
        False,
    ]
    _, _, terminated, timed_out, _ = env.step(torch.zeros_like(control.raw_action))
    assert terminated.tolist() == [False, True, False], terminated
    assert timed_out.tolist() == [True, False, False], timed_out
    assert env.episode_length_buf.tolist() == [0, 0, 1]


def mjlab_trace(device):
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    from rpl_mjlab.robots.g1.config import G1
    from rpl_mjlab.tasks.flat_control import TASK_ID, foot_contact_forces

    cfg = load_env_cfg(TASK_ID)
    cfg.scene.num_envs = 3
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        robot = env.scene["robot"]
        assert list(robot.joint_names) == G1["joint_names"]
        assert list(robot.body_names) == G1["body_names"]
        fixture = json.loads(
            (PROJECT / "tests/fixtures/g1_joint_control.json").read_text()
        )
        check_controller(env, fixture)
        env.reset()
        control = env.action_manager.get_term("joint_control")
        control.delay_steps.zero_()
        torch.testing.assert_close(
            robot.data.root_link_quat_w[0],
            torch.tensor([1.0, 0.0, 0.0, 0.0], device=device),
        )
        frames = []
        for step in range(STEPS):
            actions = _action(step, control.standing_pos).expand(env.num_envs, -1)
            obs, _, terminated, timed_out, _ = env.step(actions)
            assert torch.isfinite(obs["actor"]).all()
            assert torch.isfinite(robot.data.root_link_pose_w).all()
            assert not (terminated | timed_out).any()
            frames.append(
                _trace_frame(
                    robot.data.joint_pos[0],
                    robot.data.root_link_pos_w[0] - env.scene.env_origins[0],
                    foot_contact_forces(env)[0],
                )
            )
        return {
            "frames": frames,
            "masses": env.sim.mj_model.body_mass[
                robot.indexing.body_ids.cpu().numpy()
            ].tolist(),
        }
    finally:
        env.close()


def compare(reference, target):
    import numpy as np

    np.testing.assert_allclose(reference["masses"], target["masses"], rtol=1e-6)
    a, b = reference["frames"], target["frames"]
    joint_error = np.array([row["joint_pos"] for row in a]) - np.array(
        [row["joint_pos"] for row in b]
    )
    root_error = np.array([row["root_pos"] for row in a]) - np.array(
        [row["root_pos"] for row in b]
    )
    first_contact = [
        [
            next(i for i, row in enumerate(frames) if row["foot_contact"][foot]) + 1
            for foot in range(2)
        ]
        for frames in (a, b)
    ]
    return {
        "steps": len(a),
        "joint_rms_error_rad": float(np.sqrt(np.mean(joint_error**2))),
        "joint_max_error_rad": float(np.abs(joint_error).max()),
        "root_max_error_m": float(np.linalg.norm(root_error, axis=1).max()),
        "first_contact_control_step": dict(zip(("isaacgym", "mjlab"), first_contact)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("isaacgym", "mjlab"))
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.backend == "isaacgym":
        config = json.loads((REFERENCE / "g1_29dof_rpl_expert_stones.json").read_text())
        result = isaacgym_trace(config, args.device)
    else:
        result = mjlab_trace(args.device)
    if args.compare:
        result["comparison"] = compare(json.loads(args.compare.read_text()), result)
        print(json.dumps(result["comparison"], indent=2))
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
