"""Measure the source simulator's root velocity frame and friction mixing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaacgym import gymapi, gymtorch

import numpy as np
import torch

DT = 0.005
FRICTIONS = (-0.6, -0.1, 0.0, 0.5, 1.0)


def make_sim(gym, device, *, gravity):
    params = gymapi.SimParams()
    params.dt = DT
    params.substeps = 1
    params.up_axis = gymapi.UP_AXIS_Z
    params.gravity = gymapi.Vec3(0, 0, gravity)
    params.use_gpu_pipeline = device == "cuda:0"
    params.physx.use_gpu = params.use_gpu_pipeline
    sim = gym.create_sim(0, -1, gymapi.SIM_PHYSX, params)
    if sim is None:
        raise RuntimeError(f"IsaacGym initialization failed on {device}")
    return sim


def add_box(gym, sim, box, num_envs, index, height):
    env = gym.create_env(sim, gymapi.Vec3(-1, -1, 0), gymapi.Vec3(1, 1, 1), num_envs)
    pose = gymapi.Transform()
    pose.p.z = height
    return env, gym.create_actor(env, box, pose, "probe", index, 0)


def step(gym, sim):
    gym.simulate(sim)
    gym.fetch_results(sim, True)
    gym.refresh_actor_root_state_tensor(sim)


def check_velocity(gym, device):
    sim = make_sim(gym, device, gravity=0.0)
    try:
        options = gymapi.AssetOptions()
        options.linear_damping = options.angular_damping = 0.0
        box = gym.create_box(sim, 0.2, 0.2, 0.2, options)
        env, actor = add_box(gym, sim, box, 1, 0, 1.0)
        props = gym.get_actor_rigid_body_properties(env, actor)
        props[0].com = gymapi.Vec3(0.1, 0, 0)
        gym.set_actor_rigid_body_properties(env, actor, props, recomputeInertia=False)
        gym.prepare_sim(sim)
        root = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
        step(gym, sim)
        root[:, 7:13] = root.new_tensor([[0.2, 0, 0, 0, 0, 15.0]])
        gym.set_actor_root_state_tensor(sim, gymtorch.unwrap_tensor(root))
        positions = [root[0, :3].clone()]
        for _ in range(10):
            step(gym, sim)
            positions.append(root[0, :3].clone())
        return {
            "written_linear_velocity_m_s": [0.2, 0, 0],
            "reported_linear_velocity_m_s": root[0, 7:10].tolist(),
            "origin_velocity_on_first_step_m_s": ((positions[1] - positions[0]) / DT).tolist(),
        }
    finally:
        gym.destroy_sim(sim)


def check_friction(gym, device):
    sim = make_sim(gym, device, gravity=-9.81)
    try:
        # The released terrain uses a triangle mesh with friction 1.0.
        mesh = gymapi.TriangleMeshParams()
        mesh.nb_vertices = 4
        mesh.nb_triangles = 2
        mesh.static_friction = mesh.dynamic_friction = 1.0
        vertices = np.array([[-50, -50, 0], [50, -50, 0], [50, 50, 0], [-50, 50, 0]], dtype=np.float32)
        triangles = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
        gym.add_triangle_mesh(sim, vertices.ravel(), triangles.ravel(), mesh)
        options = gymapi.AssetOptions()
        options.linear_damping = options.angular_damping = 0.0
        box = gym.create_box(sim, 0.6, 0.6, 0.1, options)
        assigned = []
        for i, sample in enumerate(FRICTIONS):
            env, actor = add_box(gym, sim, box, len(FRICTIONS), i, 0.08)
            props = gym.get_actor_rigid_shape_properties(env, actor)
            props[0].friction = sample
            gym.set_actor_rigid_shape_properties(env, actor, props)
            assigned.append(gym.get_actor_rigid_shape_properties(env, actor)[0].friction)
        gym.prepare_sim(sim)
        root = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
        for _ in range(100):
            step(gym, sim)
        root[:, 7:13] = root.new_tensor([2.5, 0, 0, 0, 0, 0])
        gym.set_actor_root_state_tensor(sim, gymtorch.unwrap_tensor(root))
        samples = []
        for _ in range(30):
            step(gym, sim)
            samples.append(root[:, 7].clone())
        velocity = torch.stack(samples)
        measured = (velocity[4] - velocity[29]) / (25 * DT * 9.81)
        return {
            "assigned_robot_friction": assigned,
            "measured_deceleration_over_g": measured.tolist(),
            "arithmetic_mean": [(f + 1.0) / 2.0 for f in FRICTIONS],
        }
    finally:
        gym.destroy_sim(sim)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    gym = gymapi.acquire_gym()
    report = {
        "device": args.device,
        "root_velocity": check_velocity(gym, args.device),
        "friction": check_friction(gym, args.device),
    }
    result = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(result + "\n")
    print(result)
