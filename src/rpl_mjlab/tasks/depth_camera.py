"""Released dual depth camera on the Simplified MJLab terrain."""

from __future__ import annotations

import math
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
import trimesh
import warp as wp
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz, quat_mul

from rpl_mjlab._vendor.holosoma.camera.postprocess import DepthProcessing
from rpl_mjlab._vendor.holosoma.camera.warp_kernels import (
    depth_range_dynamic_per_env_fov_kernel,
    project_ray_axes,
    rotate_center_rays,
)
from rpl_mjlab.assets import ASSET_ROOT
from rpl_mjlab.tasks.observations import terrain_routes
from rpl_mjlab.terrains.rays import TERRAIN_GEOM_GROUP


def _warp_mesh(vertices, faces, device):
    return wp.Mesh(
        points=wp.array(vertices, dtype=wp.vec3, device=device),
        indices=wp.array(faces.flatten(), dtype=wp.int32, device=device),
    )


def terrain_mesh(model):
    """Convert the assembled native collision atlas into one static ray mesh."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    meshes = []
    for index in np.flatnonzero(model.geom_group == TERRAIN_GEOM_GROUP):
        geom_type = model.geom_type[index]
        if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
            mesh = trimesh.creation.box(extents=2 * model.geom_size[index])
        elif geom_type == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_id = model.geom_dataid[index]
            v, f = model.mesh_vertadr[mesh_id], model.mesh_faceadr[mesh_id]
            mesh = trimesh.Trimesh(
                vertices=model.mesh_vert[v:v + model.mesh_vertnum[mesh_id]],
                faces=model.mesh_face[f:f + model.mesh_facenum[mesh_id]],
                process=False,
            )
        else:
            raise ValueError(f"Unsupported Simplified terrain depth geom {geom_type} at {index}")
        transform = np.eye(4)
        transform[:3, :3] = data.geom_xmat[index].reshape(3, 3)
        transform[:3, 3] = data.geom_xpos[index]
        meshes.append(mesh.apply_transform(transform))
    if not meshes:
        raise ValueError("The depth camera requires assigned Simplified terrain geometry")
    return trimesh.util.concatenate(meshes)


class RplDepthCamera(DepthProcessing):
    """Capture on a shared clock and retain the observation history across resets."""

    def __init__(self, env, params):
        self.env = env
        self.device = env.device
        self.sim = env.sim
        self.num_envs = env.num_envs
        self.props = SimpleNamespace(**params["props"])
        self.ray_width = params["ray_cast_width"]
        self.ray_height = params["ray_cast_height"]
        self.far_plane = params["ray_far_plane"]
        self._num_sensors = len(params["poses"])
        self.out_height = self.props.resized_height
        self.out_width = self.props.resized_width
        self.noise_cfg = params["noise"]
        self.occlusion_cfg = params["random_depth_occlusion"]
        self._use_resize = params["resize"]["enable"]
        self._resize_mode = params["resize"]["mode"]
        self._resize_antialias = params["resize"]["antialias"]
        self._use_delay = True
        self.interval = max(1, round(1 / (env.step_dt * self.props.frame_rate)))
        self.capture_count = 0
        self._since_capture = 0
        self.robot = env.scene["robot"]

        n, sensors, device = self.num_envs, self._num_sensors, self.device
        fov = params["fov_randomization"]
        lo, hi = (math.radians(fov[name]) for name in ("min_fov_deg", "max_fov_deg"))
        if fov["enable"]:
            low = torch.full((n, sensors), lo, device=device)
            high = torch.full_like(low, hi)
            self._fov_rad = (high - low) * torch.rand_like(low) + low
        else:
            self._fov_rad = torch.full((n, sensors), math.radians(self.props.horizontal_fov), device=device)
        self._rebuild_K_inv_array()
        self._ray_x = wp.empty((n, sensors, self.ray_width), dtype=float, device=device)
        self._ray_y = wp.empty((n, sensors, self.ray_height), dtype=float, device=device)
        self._center_rays = wp.empty((n, sensors), dtype=wp.vec3, device=device)
        wp.launch(
            project_ray_axes,
            dim=(n, sensors, max(self.ray_width, self.ray_height)),
            inputs=[self._wp_K_inv_array], outputs=[self._ray_x, self._ray_y],
            device=device, stream=self._warp_stream(),
        )

        mounts = params["poses"].values()
        body_names = [pose["camera_body_link"] for pose in mounts]
        if len(set(body_names)) != 1:
            raise ValueError("The released RPL cameras mount to the same torso body")
        self._camera_body_ids, _ = self.robot.find_bodies(body_names[:1], preserve_order=True)
        pose_cfg = params["pose_randomization"]
        frame = torch.tensor([-90.0, 0.0, -90.0], device=device).deg2rad()
        frame_quat = quat_from_euler_xyz(*frame)
        self._local_pos = torch.empty(n, sensors, 3, device=device)
        self._local_quat = torch.empty(n, sensors, 4, device=device)
        for camera, pose in enumerate(mounts):
            translation = torch.tensor(pose["camera_offset"], device=device)
            rotation = torch.tensor(pose["camera_rotation"], device=device)
            if pose_cfg["enable"]:
                for quantity, min_key, max_key in (
                    ("translation", "translation_min", "translation_max"),
                    ("rotation", "rotation_min_deg", "rotation_max_deg"),
                ):
                    lower = torch.tensor(pose_cfg[min_key], device=device)
                    upper = torch.tensor(pose_cfg[max_key], device=device)
                    delta = (upper - lower) * torch.rand(n, 3, device=device) + lower
                    if quantity == "translation":
                        translation = translation + delta
                    else:
                        rotation = rotation + delta
            local = quat_from_euler_xyz(*rotation.deg2rad().unbind(-1)).expand(n, -1)
            self._local_pos[:, camera] = translation
            self._local_quat[:, camera] = quat_mul(local, frame_quat.expand_as(local))

        self.depth_buffer = torch.zeros(n, sensors, self.ray_height, self.ray_width, device=device)
        self.processed_buffer = torch.zeros(n, sensors, self.out_height, self.out_width, device=device)
        self._delay_fill_value = 0.5 * (self.props.near_clip + self.props.far_clip)
        self.delay_buffer = torch.full(
            (n, self.props.depth_buffer_len, sensors, self.out_height, self.out_width),
            self._delay_fill_value, device=device,
        )
        self.delay_idx = torch.empty(n, dtype=torch.long, device=device)
        self._env_arange = torch.arange(n, device=device)
        self.reset(self._env_arange)

        route_ids, names = terrain_routes(env)
        self._terrain_state = SimpleNamespace(terrain_type_idx=route_ids, terrain_type_names=names)
        self._setup_occlusion()

        atlas = terrain_mesh(self.sim.mj_model)
        self._terrain_mesh = _warp_mesh(atlas.vertices, atlas.faces, device)
        dynamic = params["dynamic_meshes"]
        self._link_bodies = [
            self.robot.find_bodies([name], preserve_order=True)[0][0]
            for name in dynamic["body_meshes"].values()
        ]
        self._body_meshes = []
        body_radii = []
        for name in dynamic["body_meshes"]:
            mesh = trimesh.load(ASSET_ROOT / dynamic["meshes_root"] / name)
            self._body_meshes.append(_warp_mesh(mesh.vertices, mesh.faces, device))
            body_radii.append(np.linalg.norm(mesh.vertices, axis=1).max() + 1.0e-4)
        self._mesh_ids = wp.array([mesh.id for mesh in self._body_meshes], dtype=wp.uint64, device=device)
        self._body_radii = wp.array(body_radii, dtype=float, device=device)
        self._pixels = wp.from_torch(self.depth_buffer)

    def reset(self, ids):
        if ids is None:
            ids = self._env_arange
        if ids.numel():
            lo, hi = self.props.depth_delay_range
            self.delay_buffer[ids] = self._delay_fill_value
            self.delay_idx[ids] = torch.randint(lo, hi + 1, (ids.numel(),), device=self.device)

    def observations(self):
        buf = self.delay_buffer[self._env_arange, self.delay_idx]
        return ((buf - self.props.near_clip) / (self.props.far_clip - self.props.near_clip) - 0.5).flatten(1)

    def step(self):
        self._since_capture += 1
        if self.capture_count and self._since_capture < self.interval:
            return
        if not self.capture_count:
            # The scene's startup event assigns the released column order.
            self._terrain_state.terrain_type_idx, _ = terrain_routes(self.env)
        self.capture_raw()
        if self.noise_cfg["enable"]:
            self._apply_noise()
        if self.occlusion_cfg["enable"]:
            self._apply_random_depth_occlusion()
        self._update_processed()
        self.capture_count += 1
        self._since_capture = 0

    def _warp_stream(self):
        if torch.device(self.device).type == "cuda":
            return wp.stream_from_torch(torch.cuda.current_stream(self.device))
        return None

    def capture_raw(self):
        data = self.robot.data
        torso_pos = data.body_link_pos_w[:, self._camera_body_ids].expand_as(self._local_pos)
        torso_quat = data.body_link_quat_w[:, self._camera_body_ids].expand_as(self._local_quat)
        position = quat_apply(torso_quat, self._local_pos) + torso_pos
        rotation = quat_mul(torso_quat, self._local_quat)[..., [1, 2, 3, 0]].contiguous()
        body_pos = data.body_link_pos_w[:, self._link_bodies].contiguous()
        body_quat = data.body_link_quat_w[:, self._link_bodies][..., [1, 2, 3, 0]].contiguous()
        stream = self._warp_stream()
        rotation_wp = wp.from_torch(rotation, dtype=wp.quat)
        wp.launch(
            rotate_center_rays, dim=(self.num_envs, self._num_sensors),
            inputs=[rotation_wp, self._ray_x, self._ray_y], outputs=[self._center_rays],
            device=self.device, stream=stream,
        )
        wp.launch(
            depth_range_dynamic_per_env_fov_kernel,
            dim=(self.num_envs, self._num_sensors, self.ray_width, self.ray_height),
            inputs=[
                self._terrain_mesh.id, self._mesh_ids,
                wp.from_torch(body_pos, dtype=wp.vec3), wp.from_torch(body_quat, dtype=wp.quat),
                wp.from_torch(position.contiguous(), dtype=wp.vec3), rotation_wp,
                self._ray_x, self._ray_y, self._center_rays, self._body_radii,
                self.far_plane, self._pixels,
            ],
            device=self.device,
            stream=stream,
        )
        return self.depth_buffer
