"""Terrain-only vertical ray queries for the released distillation rewards."""

from __future__ import annotations

import mujoco_warp as mjwarp
import torch
import warp as wp

TERRAIN_GEOM_GROUP = 2


def set_terrain_geom_group(spec):
    for geom in spec.body("terrain").geoms:
        geom.group = TERRAIN_GEOM_GROUP


class TerrainRays:
    def __init__(self, env, num_points):
        self.sim = env.sim
        self.context = None
        shape = (env.num_envs, num_points)
        self.starts = torch.zeros((*shape, 3), device=env.device)
        self.starts[..., 2] = 100.0
        self.distances = torch.empty(shape, device=env.device)
        self._starts_wp = wp.from_torch(self.starts, dtype=wp.vec3)
        self._distances_wp = wp.from_torch(self.distances)
        vec6 = wp.types.vector(length=6, dtype=float)
        mask = [0.0] * 6
        mask[TERRAIN_GEOM_GROUP] = -1.0
        self._mask = vec6(*mask)
        self._direction_vectors = torch.zeros_like(self.starts)
        self._direction_vectors[..., 2] = -1.0
        with wp.ScopedDevice(self.sim.wp_device):
            self._directions = wp.from_torch(self._direction_vectors, dtype=wp.vec3)
            self._exclusion = wp.full(num_points, -1, dtype=int)
            self._hits = wp.empty(shape, dtype=int)
            self._normals = wp.empty(shape, dtype=wp.vec3)

    def query(self, points):
        self.starts[..., :2] = points[..., :2]
        with wp.ScopedDevice(self.sim.wp_device):
            if self.context is None:
                model = self.sim.mj_model
                self.context = mjwarp.create_render_context(
                    mjm=model, nworld=self.starts.shape[0], cam_res=[],
                    render_rgb=[], render_depth=[], cam_active=[False] * model.ncam,
                    use_textures=False, use_shadows=False,
                    enabled_geom_groups=[TERRAIN_GEOM_GROUP],
                )
                mjwarp.refit_bvh(self.sim.wp_model, self.sim.wp_data, self.context)
            # The included geometry is static across the rollout and resets.
            mjwarp.rays(
                self.sim.wp_model, self.sim.wp_data, self._starts_wp, self._directions,
                self._mask, True, self._exclusion, self._distances_wp,
                self._hits, self._normals, rc=self.context,
            )
        return torch.where(self.distances >= 0.0, 100.0 - self.distances, torch.inf)
