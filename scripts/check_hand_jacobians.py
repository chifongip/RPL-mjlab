"""Find the Warp point Jacobian corresponding to IsaacGym's G1 hand data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from check_g1_control import PROJECT, REFERENCE
from probe_g1_velocity_limit import isaacgym_g1

HANDS = ("left_rubber_hand", "right_rubber_hand")


def capture(path, device):
    from isaacgym import gymtorch

    import torch

    config = json.loads((REFERENCE / "g1_29dof_rpl_expert_stones.json").read_text())
    robot = config["robot"]
    robots = PROJECT.parent / "RPL/thirdparty/holosoma/src/holosoma/holosoma/data/robots"
    asset = robots / robot["asset"]["urdf_file"]
    bodies = [robot["body_names"].index(body) for body in HANDS]
    with isaacgym_g1(config, asset, device, 1) as (gym, sim, _env, _actor):
        root = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
        joints = gymtorch.wrap_tensor(gym.acquire_dof_state_tensor(sim))
        jac = gymtorch.wrap_tensor(gym.acquire_jacobian_tensor(sim, "g1"))
        rigid_body = gymtorch.wrap_tensor(gym.acquire_rigid_body_state_tensor(sim))
        # Use a flexed pose that distinguishes the hand COM and link origin.
        joints[:, 0] = torch.linspace(-0.15, 0.15, 29, device=device)
        joints[[3, 9], 0] = 0.35
        joints[[18, 25], 0] = 0.6
        joints[:, 1] = 0.0
        gym.set_dof_state_tensor(sim, gymtorch.unwrap_tensor(joints))
        gym.simulate(sim)
        gym.fetch_results(sim, True)
        gym.refresh_actor_root_state_tensor(sim)
        gym.refresh_dof_state_tensor(sim)
        gym.refresh_rigid_body_state_tensor(sim)
        gym.refresh_jacobian_tensors(sim)
        torch.save({
            "root_pose": root[:, [0, 1, 2, 6, 3, 4, 5]].cpu(),
            "joint_pos": joints[:, 0].cpu(),
            "hands_pos": rigid_body[bodies, :3].cpu(),
            "jacobian": jac[0, bodies, :3, 6:].cpu(),
        }, path)


def check_port(path, device):
    import mujoco_warp as mjwarp
    import torch
    import warp as wp
    from mjlab.envs import ManagerBasedRlEnv

    from rpl_mjlab.tasks.flat_control import make_flat_env_cfg

    expected = torch.load(path, map_location=device, weights_only=True)
    cfg = make_flat_env_cfg(randomize_delay=False)
    env = ManagerBasedRlEnv(cfg, device=device)
    try:
        env.reset()
        robot = env.scene["robot"]
        robot.write_root_link_pose_to_sim(expected["root_pose"])
        robot.write_joint_position_to_sim(expected["joint_pos"][None, :])
        env.sim.forward()
        hand_ids, _ = robot.find_bodies(HANDS, preserve_order=True)
        hand_pos = robot.data.body_link_pos_w[0, hand_ids]
        torch.testing.assert_close(hand_pos, expected["hands_pos"], atol=2e-4, rtol=0)
        values = {key: [] for key in ("body_link_pos_w", "body_com_pos_w")}
        for i, local_body in enumerate(hand_ids):
            body = robot.indexing.body_ids[local_body : local_body + 1].to(torch.int32)
            for key in values:
                point = getattr(robot.data, key)[:, local_body].contiguous()
                jac = torch.zeros((1, 3, env.sim.mj_model.nv), device=device)
                with wp.ScopedDevice(env.sim.wp_device):
                    mjwarp.jac(
                        env.sim.wp_model, env.sim.wp_data, wp.from_torch(jac), None,
                        wp.from_torch(point, dtype=wp.vec3), wp.from_torch(body),
                    )
                delta = jac[0, :, robot.indexing.joint_v_adr] - expected["jacobian"][i]
                values[key].append(float(delta.abs().max()))
        print(json.dumps({"device": device, "max_error_by_hand": values}, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.reference:
        capture(args.fixture, args.device)
    else:
        check_port(args.fixture, args.device)
