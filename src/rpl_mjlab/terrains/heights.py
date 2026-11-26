"""Released RPL height queries over the Simplified collision surfaces."""

from __future__ import annotations

import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply, yaw_quat

from rpl_mjlab.terrains.simplified import HORIZONTAL_SCALE, VERTICAL_SCALE

SCAN_SHAPE = (16, 10)


def _rasterize_ramp(grid, origin, vertices):
    # The four top vertices of each native wedge are counterclockwise.
    # Recover the integer vertex coordinates before truncating interpolated Z.
    # MjSpec stores user mesh vertices in single precision.
    top = np.rint((vertices[4:] - [*origin, 0.0]) / [HORIZONTAL_SCALE, HORIZONTAL_SCALE, VERTICAL_SCALE])
    corners = top[:, :2].astype(int)
    x0, y0 = corners.min(axis=0)
    x1, y1 = corners.max(axis=0) + 1
    x = np.arange(x0, x1)[:, None] - top[0, 0]
    y = np.arange(y0, y1)[None, :] - top[0, 1]
    relative = top - top[0]
    edges = np.roll(relative, -1, axis=0) - relative
    inside = np.ones((x1 - x0, y1 - y0), dtype=bool)
    for start, edge in zip(relative, edges, strict=True):
        inside &= edge[0] * (y - start[1]) - edge[1] * (x - start[0]) >= 0
    normal = np.cross(relative[1], relative[2])
    height = top[0, 2] - (normal[0] * x + normal[1] * y) / normal[2]
    units = height.astype(np.int16)
    patch = grid[x0:x1, y0:y1]
    np.maximum(patch, units, out=patch, where=inside)


def rasterize_heightfield(spec: mujoco.MjSpec, origin, size) -> np.ndarray:
    """Sample the centered native terrain spec on the RPL 5 cm XY lattice."""
    origin = np.asarray(origin)
    shape = tuple(np.rint(np.asarray(size) / HORIZONTAL_SCALE).astype(int))
    empty = np.iinfo(np.int16).min
    grid = np.full(shape, empty, dtype=np.int16)
    for geom in spec.body("terrain").geoms:
        pos = np.asarray(geom.pos)
        if geom.type == mujoco.mjtGeom.mjGEOM_BOX:
            half_size = np.asarray(geom.size)
            center = (pos[:2] - origin) / HORIZONTAL_SCALE
            half_width = half_size[:2] / HORIZONTAL_SCALE
            x0, y0 = np.rint(center - half_width).astype(int)
            x1, y1 = np.rint(center + half_width).astype(int)
            patch = grid[x0:x1, y0:y1]
            top = int(np.rint((pos[2] + half_size[2]) / VERTICAL_SCALE))
            np.maximum(patch, top, out=patch)
        elif geom.type == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = spec.mesh(geom.meshname)
            if not mesh.name.startswith("simplified_slope_"):
                raise ValueError(f"Unrecognized terrain mesh {mesh.name}")
            vertices = np.asarray(mesh.uservert).reshape(8, 3) + pos
            _rasterize_ramp(grid, origin, vertices)
        else:
            raise ValueError(f"Unrecognized terrain geom type {geom.type}")
    if np.any(grid == empty):
        raise ValueError("Simplified terrain has uncovered heightfield cells")
    return grid


def _grid(x, y):
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    return torch.stack((xx.flatten(), yy.flatten(), torch.zeros_like(xx.flatten())), dim=1)


class RplHeightfield:
    """Terrain scan and body clearance with the released cell selection rules."""

    def __init__(self, samples: torch.Tensor, origin_xy):
        self.samples = samples
        device = samples.device
        self.origin = torch.tensor(origin_xy, device=device, dtype=torch.float32)
        self.scan_points = _grid(
            torch.linspace(-8, 8, SCAN_SHAPE[0], device=device) * 0.1,
            torch.linspace(-5, 5, SCAN_SHAPE[1], device=device) * 0.1,
        )
        self.base_points = _grid(
            torch.tensor([-0.05, 0.0, 0.05], device=device),
            torch.tensor([-0.1, -0.05, 0.0, 0.05, 0.1], device=device),
        )

    @classmethod
    def from_terrain(cls, terrain, device):
        cfg = terrain.cfg.terrain_generator
        size = np.asarray(cfg.size) * np.asarray(terrain.terrain_origins.shape[:2])
        size = size + 2 * cfg.border_width
        origin = -0.5 * size
        samples = rasterize_heightfield(terrain.spec, origin, size)
        return cls(torch.from_numpy(samples).to(device), origin)

    def _cells(self, points):
        cells = ((points[..., :2] - self.origin) / HORIZONTAL_SCALE).long()
        x, y = cells.unbind(dim=-1)
        return x.clamp(0, self.samples.shape[0] - 2), y.clamp(0, self.samples.shape[1] - 2)

    def _world_points(self, root, points):
        q = yaw_quat(root[:, 3:7].contiguous())[:, None, :].expand(-1, len(points), -1)
        return quat_apply(q, points.expand(len(root), -1, -1)) + root[:, None, :3]

    def scan(self, root, cell_offsets=None):
        """Sample the yaw-aligned 16×10 grid, with optional integer cell offsets."""
        return self.sample_points(self._world_points(root, self.scan_points), cell_offsets)

    def sample_points(self, world_points, cell_offsets=None):
        x, y = self._cells(world_points)
        raw = self.samples
        height = raw[x, y]
        if cell_offsets is not None:
            n = cell_offsets.to(torch.long).reshape(-1, 1)
            xmax, ymax = raw.shape[0] - 1, raw.shape[1] - 1
            for neighbour in (
                raw[x, (y + n).clamp(0, ymax)],
                raw[x, (y - n).clamp(0, ymax)],
                raw[(x + n).clamp(0, xmax), y],
                raw[(x - n).clamp(0, xmax), y],
            ):
                height = torch.minimum(height, neighbour)
        return height.float() * VERTICAL_SCALE

    def relative_scan(self, root, cell_offsets=None):
        height = root[:, 2:3] - 0.7 - self.scan(root, cell_offsets)
        return torch.nan_to_num(height, nan=0.0).clamp(-0.5, 0.5)

    def base_clearance(self, root, raw_z_mask):
        x, y = self._cells(self._world_points(root, self.base_points))
        raw = self.samples
        samples = torch.minimum(torch.minimum(raw[x, y], raw[x + 1, y]), raw[x, y + 1])
        ground = (samples.float() * VERTICAL_SCALE).mean(dim=1)
        return root[:, 2] - torch.where(raw_z_mask, 0.0, ground)

    def foot_clearance(self, feet, raw_z_mask):
        x, y = self._cells(feet)
        raw = self.samples
        samples = torch.maximum(torch.maximum(raw[x, y], raw[x + 1, y]), raw[x, y + 1])
        ground = samples.float() * VERTICAL_SCALE
        return feet[..., 2] - torch.where(raw_z_mask[:, None], 0.0, ground)
