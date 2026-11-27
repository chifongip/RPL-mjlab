"""Compare the released depth pipeline on flat ground, a stair edge, and a robot link."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import torch
import trimesh
import warp as wp

BOXES = (
    ((0.0, 0.0, -0.1), (50.0, 20.0, 0.2)),
    ((7.25, 0.0, 0.16), (2.0, 4.0, 0.32)),
)
MESH_ROOT = Path("src/rpl_mjlab/assets/robots/g1/meshes").resolve()


def body_data(params, device):
    names = list(dict.fromkeys(["torso_link", *params["dynamic_meshes"]["body_meshes"].values()]))
    pos = torch.full((3, len(names), 3), 100.0, device=device)
    pos[:, 0] = torch.tensor([[0.0, 0.0, 1.0], [6.0, 0.0, 1.0], [12.0, 0.0, 1.0]], device=device)
    # Align the pelvis mesh with the front optical ray only in the third world.
    pos[2, names.index("pelvis")] = pos.new_tensor([12.22, 0.06, 0.70])
    quat = torch.zeros(3, len(names), 4, device=device)
    quat[..., 0] = 1.0
    return names, pos, quat


def build_reference(device, randomize_pose=False):
    from holosoma.config_types.camera import CameraTermCfg
    from holosoma.managers.camera.terms.warp_depth import WarpDepthCamera, _convert_to_warp_mesh
    from rpl_training.config_values.camera import warp_dual_depth_cameras_falcon

    params = deepcopy(warp_dual_depth_cameras_falcon.terms["warp_depth"].params)
    params["dynamic_meshes"]["meshes_root"] = str(MESH_ROOT)
    params["pose_randomization"]["enable"] = randomize_pose
    names, pos, quat = body_data(params, device)
    boxes = [trimesh.creation.box(extents=size).apply_translation(center) for center, size in BOXES]
    mesh = trimesh.util.concatenate(boxes)
    terrain = SimpleNamespace(
        warp_mesh=_convert_to_warp_mesh(mesh.vertices, mesh.faces, device),
        terrain_type_idx=torch.arange(3, device=device),
        terrain_type_names=["stepping_stones_columns", "stairs_up", "stairs_down"],
    )
    env = SimpleNamespace(
        device=device, num_envs=3,
        terrain_manager=SimpleNamespace(get_state=lambda _: terrain),
        simulator=SimpleNamespace(
            _rigid_body_pos=pos, _rigid_body_rot=quat[..., [1, 2, 3, 0]],
            find_rigid_body_indice=names.index,
        ),
    )
    camera = WarpDepthCamera(CameraTermCfg(func="unused", params=params), env)
    camera.setup()
    camera.step()

    def capture_raw():
        camera._launch_kernel()
        return camera.depth_buffer

    def observation():
        p = camera.props
        return ((camera.output_depth - p.near_clip) / (p.far_clip - p.near_clip) - 0.5).flatten(1)

    return camera, capture_raw, observation, pos, names


def build_port(device, randomize_pose=False):
    import mujoco

    from rpl_mjlab.learning.distill_config import distillation_settings
    from rpl_mjlab.tasks.depth_camera import RplDepthCamera

    params = distillation_settings()["camera"]
    params["pose_randomization"]["enable"] = randomize_pose
    names, pos, quat = body_data(params, device)
    spec = mujoco.MjSpec()
    for i, (center, size) in enumerate(BOXES):
        spec.worldbody.add_geom(
            name=f"terrain_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=center,
            size=[x / 2 for x in size], group=2,
        )
    model = spec.compile()
    robot = SimpleNamespace(
        find_bodies=lambda requested, **_: ([names.index(name) for name in requested], requested),
        data=SimpleNamespace(body_link_pos_w=pos, body_link_quat_w=quat),
    )

    class Scene(dict):
        pass

    scene = Scene(robot=robot)
    tiles = {name: SimpleNamespace(route=name) for name in ("stepping_stones_columns", "stairs_up", "stairs_down")}
    scene.terrain = SimpleNamespace(
        cfg=SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains=tiles)),
        terrain_types=torch.arange(3, device=device),
    )
    env = SimpleNamespace(
        device=device, num_envs=3, step_dt=0.02, scene=scene, sim=SimpleNamespace(mj_model=model),
    )
    camera = RplDepthCamera(env, params)
    return camera, camera.capture_raw, camera.observations, pos, names


def measure(source, device):
    wp.init()
    torch.manual_seed(311)
    build = build_reference if source else build_port
    camera, capture_raw, observe, pos, names = build(device)
    results = {"raw": capture_raw().detach().clone(), "fov": camera._fov_rad.clone()}
    pelvis = names.index("pelvis")
    pos[2, pelvis] = 100.0
    if source:
        camera.step()
    unobstructed = capture_raw().detach().clone()
    assert (results["raw"][2, 0] < unobstructed[2, 0] - 0.01).any()
    assert (unobstructed[1, 0] < unobstructed[0, 0] - 0.1).any()
    results["without_link"] = unobstructed
    for frame in range(5):
        torch.manual_seed(100 + frame)
        camera.depth_buffer.copy_(results["raw"])
        camera._apply_noise()
        camera._apply_random_depth_occlusion()
        camera._update_processed()
        if frame == 1:
            camera.reset(torch.tensor([1], device=device))
        results[f"delay_{frame}"] = observe().clone()
        if frame < 2:
            torch.testing.assert_close(results[f"delay_{frame}"], torch.zeros_like(results[f"delay_{frame}"]))
    results["processed"] = camera.processed_buffer.clone()
    torch.manual_seed(702)
    _, randomized_capture, _, _, _ = build(device, randomize_pose=True)
    results["randomized_pose_raw"] = randomized_capture().detach().clone()
    return {key: value.cpu() for key, value in results.items()}


def check_lifecycle(device):
    from mjlab.managers.termination_manager import TerminationTermCfg

    from rpl_mjlab.learning.distill_config import distillation_settings, make_distill_task_cfg
    from rpl_mjlab.tasks.environment import RplEnv

    params = distillation_settings()["camera"]
    for name in ("noise", "random_depth_occlusion"):
        params[name]["enable"] = False
    cfg = make_distill_task_cfg(2, 1, params)
    ids = torch.arange(2, device=device)
    cfg.terminations = {"fixture_reset": TerminationTermCfg(
        func=lambda env: (ids == 0) & (env.common_step_counter == 3)
    )}
    env = RplEnv(cfg, device=device)
    try:
        camera = env.depth_camera
        camera.capture_raw = lambda: camera.depth_buffer.fill_(1.6)
        env.reset_all()
        history = env._rpl_history["perception_obs"]
        history.frames[:, -1].fill_(0.25)
        actions = torch.zeros(2, 29, device=device)
        for step in range(2, 19):
            _, _, terminated, _, _ = env.step(actions)
            assert camera.capture_count == (step - 1) // 5 + 1
            if step == 3:
                assert terminated.tolist() == [True, False]
                torch.testing.assert_close(history.frames[:, :, 0], actions.new_tensor([[0.25, 0], [0, 0.25]]))
            elif step == 11:
                assert camera.observations()[0].abs().max() < 1e-6
                assert camera.observations()[1].mean() > 0.2
            elif step == 16:
                assert camera.observations()[0].mean() > 0.2
                assert history.frames[0, -1].abs().max() < 1e-6
            elif step == 18:
                assert history.frames[0, -1].mean() > 0.2
    finally:
        env.close()
    print("depth capture cadence, selective delay clearing, and staggered history retention passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "check"))
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fixture-device", type=torch.device, help="Capture device of an older, untagged fixture")
    parser.add_argument("--lifecycle", action="store_true", help="Also exercise camera timing in RplEnv")
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.mode == "capture":
        if args.fixture_device is not None:
            parser.error("Use --device to select the capture device")
        results = measure(True, args.device)
        torch.save({"capture_device": str(device), "measurements": results}, args.fixture)
        return

    fixture = torch.load(args.fixture, map_location="cpu", weights_only=True)
    if "capture_device" in fixture:
        if args.fixture_device is not None:
            parser.error("--fixture-device is only for fixtures without capture metadata")
        capture_device = torch.device(fixture["capture_device"])
        reference = fixture["measurements"]
    else:
        if args.fixture_device is None:
            parser.error("This fixture has no capture device. Recapture it or supply its original --fixture-device.")
        capture_device = args.fixture_device
        reference = fixture
    if capture_device.type != device.type:
        parser.error(f"Fixture captured on {capture_device} cannot check {device}. Capture a {device.type} fixture.")

    for key, value in measure(False, args.device).items():
        torch.testing.assert_close(value, reference[key], atol=5e-6, rtol=2e-5, msg=key)
        print(f"{key}: maximum absolute difference {(value - reference[key]).abs().max():.3g}")
    if args.lifecycle:
        check_lifecycle(args.device)


if __name__ == "__main__":
    main()
