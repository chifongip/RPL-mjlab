"""Compare the released G1 knee velocity limit in IsaacGym and MuJoCo Warp."""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from xml.etree import ElementTree

KNEE = "left_knee_joint"
SPEEDS = (-45.0, 19.0, 20.0, 25.0, 45.0)


@contextmanager
def isaacgym_g1(
    config, asset, device, num_envs, *, flat=False, triangle_mesh=None, position=None
):
    from isaacgym import gymapi, gymutil

    gym = gymapi.acquire_gym()
    sim_cfg = config["simulator"]["config"]["sim"]
    robot = config["robot"]
    params = gymapi.SimParams()
    params.dt = 1.0 / sim_cfg["fps"]
    params.up_axis = gymapi.UP_AXIS_Z
    params.physx.max_gpu_contact_pairs = robot["contact_pairs_multiplier"] * 1024**2
    gymutil.parse_sim_config(
        {
            **sim_cfg,
            "physx": {
                key: value
                for key, value in sim_cfg["physx"].items()
                if value is not None
            },
        },
        params,
    )
    params.gravity = gymapi.Vec3(0, 0, -9.81 if flat or triangle_mesh else 0)
    params.use_gpu_pipeline = device.startswith("cuda")
    params.physx.use_gpu = params.use_gpu_pipeline
    compute_id = int(device.split(":")[1]) if params.use_gpu_pipeline else 0
    sim = gym.create_sim(compute_id, -1, gymapi.SIM_PHYSX, params)
    if sim is None:
        raise RuntimeError(f"Could not initialize IsaacGym on {device}")

    try:
        if triangle_mesh is not None:
            vertices, triangles = triangle_mesh
            mesh_params = gymapi.TriangleMeshParams()
            mesh_params.nb_vertices = len(vertices)
            mesh_params.nb_triangles = len(triangles)
            mesh_params.static_friction = mesh_params.dynamic_friction = 1.0
            mesh_params.restitution = 0.0
            gym.add_triangle_mesh(
                sim,
                vertices.astype("float32").ravel(),
                triangles.astype("uint32").ravel(),
                mesh_params,
            )
        elif flat:
            plane = gymapi.PlaneParams()
            plane.normal = gymapi.Vec3(0, 0, 1)
            plane.static_friction = plane.dynamic_friction = 1.0
            plane.restitution = 0.0
            gym.add_ground(sim, plane)

        options = gymapi.AssetOptions()
        for name in (
            "collapse_fixed_joints",
            "replace_cylinder_with_capsule",
            "flip_visual_attachments",
            "default_dof_drive_mode",
            "fix_base_link",
            "armature",
            "thickness",
        ):
            setattr(options, name, robot["asset"][name])
        for name, value in robot["asset"]["link_physics"]["physx"].items():
            setattr(options, name, value)

        compiled = gym.load_asset(sim, str(asset.parent), asset.name, options)
        dofs = gym.get_asset_dof_names(compiled)
        body_names = gym.get_asset_rigid_body_names(compiled)
        assert dofs == robot["dof_names"]
        assert body_names == robot["body_names"]
        props = gym.get_asset_dof_properties(compiled)
        props["armature"] = robot["dof_armature_list"]
        assert props["velocity"].tolist() == robot["dof_vel_limit_list"]
        for index in range(num_envs):
            env = gym.create_env(
                sim, gymapi.Vec3(-1, -1, 0), gymapi.Vec3(1, 1, 1), num_envs
            )
            pose = gymapi.Transform()
            if position is None:
                pose.p.z = robot["init_state"]["pos"][2] if flat else 2.0
            else:
                pose.p = gymapi.Vec3(*position)
            actor = gym.create_actor(env, compiled, pose, "g1", index, 1)
            gym.set_actor_dof_properties(env, actor, props)
            body_props = gym.get_actor_rigid_body_properties(env, actor)
            gym.set_actor_rigid_body_properties(
                env, actor, body_props, recomputeInertia=True
            )

        gym.prepare_sim(sim)
        yield gym, sim, env, actor
    finally:
        gym.destroy_sim(sim)


def run_isaacgym(config, asset, device):
    from isaacgym import gymtorch

    # isort: split
    import torch

    robot = config["robot"]
    dofs = robot["dof_names"]
    knee_id = dofs.index(KNEE)
    with isaacgym_g1(config, asset, device, len(SPEEDS)) as (gym, sim, _, _):
        state_handle = gym.acquire_dof_state_tensor(sim)
        state = gymtorch.wrap_tensor(state_handle).view(len(SPEEDS), len(dofs), 2)
        pose = robot["init_state"]["default_joint_angles"]
        state[:, :, 0] = torch.tensor([pose[name] for name in dofs], device=device)
        state[:, :, 1] = 0
        state[:, knee_id, 1] = torch.tensor(SPEEDS, device=device)
        initial_pos = state[:, knee_id, 0].clone()
        gym.set_dof_state_tensor(sim, state_handle)
        gym.simulate(sim)
        gym.fetch_results(sim, True)
        gym.refresh_dof_state_tensor(sim)
        return state[:, knee_id, 1].tolist(), (
            state[:, knee_id, 0] - initial_pos
        ).tolist()


def run_mujoco_warp(config, asset, device):
    import mjlab  # noqa: F401  # Sets the runtime Warp configuration.
    import mujoco
    import mujoco_warp
    import torch
    import warp as wp
    from mjlab.sim import MujocoCfg

    robot = config["robot"]
    urdf = ElementTree.parse(asset).getroot()
    compiler = urdf.find("mujoco/compiler")
    compiler.set("meshdir", str(asset.parent / "meshes"))
    for mesh in urdf.iter("mesh"):
        mesh.set("filename", Path(mesh.get("filename")).name)
    spec = mujoco.MjSpec.from_string(ElementTree.tostring(urdf, encoding="unicode"))
    spec.body("pelvis").add_freejoint(name="floating_base_joint")
    for name, armature in zip(robot["dof_names"], robot["dof_armature_list"]):
        spec.joint(name).armature = armature

    model = spec.compile()
    MujocoCfg(
        timestep=1.0 / config["simulator"]["config"]["sim"]["fps"],
        gravity=(0.0, 0.0, 0.0),
        disableflags=("contact",),
    ).apply(model)
    data = mujoco.MjData(model)
    data.qpos[2] = 2.0
    for name, angle in robot["init_state"]["default_joint_angles"].items():
        data.joint(name).qpos[:] = angle
    knee = model.joint(KNEE)
    pos = int(knee.qposadr[0])
    vel = int(knee.dofadr[0])
    with wp.ScopedDevice(device):
        wm = mujoco_warp.put_model(model)
        wd = mujoco_warp.put_data(model, data, nworld=len(SPEEDS))
        qpos = wp.to_torch(wd.qpos)
        qvel = wp.to_torch(wd.qvel)
        qvel[:, vel] = torch.tensor(SPEEDS, device=device)
        initial_pos = qpos[:, pos].clone()
        mujoco_warp.step(wm, wd)
        return qvel[:, vel].tolist(), (qpos[:, pos] - initial_pos).tolist()


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("isaacgym", "mujoco-warp"))
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads(
        (project / "artifacts/reference/g1_29dof_rpl_expert_stones.json").read_text()
    )
    asset = (
        project / "src/rpl_mjlab/assets/robots" / config["robot"]["asset"]["urdf_file"]
    )
    run = run_isaacgym if args.backend == "isaacgym" else run_mujoco_warp
    velocities, displacements = run(config, asset, args.device)
    result = {
        "backend": args.backend,
        "device": args.device,
        "joint": KNEE,
        "urdf_velocity_limit_rad_s": config["robot"]["dof_vel_limit_list"][
            config["robot"]["dof_names"].index(KNEE)
        ],
        "samples": [
            {
                "initial_speed_rad_s": speed,
                "final_speed_rad_s": final,
                "joint_displacement_rad": displacement,
            }
            for speed, final, displacement in zip(SPEEDS, velocities, displacements)
        ],
    }
    report = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
