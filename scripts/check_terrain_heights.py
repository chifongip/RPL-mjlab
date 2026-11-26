"""Compare MJLab height terms against the pinned Holosoma source on one shared grid."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch


def capture_reference(path):
    sys.modules.setdefault("holosoma.utils.draw", ModuleType("holosoma.utils.draw"))
    from holosoma.managers.terrain.terms.locomotion import TerrainLocomotion
    from holosoma.utils.rotations import quat_apply_yaw, quat_from_euler_xyz
    from rpl_training.config_values.terrain import terrain_locomotion_multi_falcon
    from rpl_training.terms.observation import height_measurements

    torch.manual_seed(12)
    samples = torch.randint(-8, 8, (64, 80), dtype=torch.int16)
    samples[32:48, 16:24] = -280  # pit
    samples[48:, :] += 52  # sharp stair
    positions = torch.tensor(
        [[-2.2, -2.5, 0.8], [0.3, -0.83, 0.9], [0.39, -0.87, 0.74], [8.2, 8.5, 0.91]]
    )
    angle = torch.tensor([0.7, 0.2, -0.5, 1.3])
    quat = quat_from_euler_xyz(angle / 2, -angle / 3, angle)
    feet = positions[:, None, :] + torch.tensor([[-0.041, -0.084, -0.71], [0.111, 0.083, -0.72]])
    offsets = torch.tensor([5, 0, 2, 4])
    stones = torch.tensor([False, True, False, False])
    num_envs = positions.shape[0]
    simulator = SimpleNamespace(robot_root_states=positions, _rigid_body_pos=feet)
    term = TerrainLocomotion.__new__(TerrainLocomotion)
    term.env = SimpleNamespace(
        num_envs=num_envs, simulator=simulator, base_quat=quat, feet_height_indices=[0, 1],
        terrain_manager=SimpleNamespace(get_state=lambda _: term), lidar_height_offset=0.7,
    )
    term.num_envs = num_envs
    term.device = "cpu"
    term._cfg = terrain_locomotion_multi_falcon.terrain_term
    term._terrain = SimpleNamespace(border_size=2.0, horizontal_scale=0.05, vertical_scale=0.005)
    term._heightfield = term._height_samples = samples
    point_x = torch.tensor([-0.05, 0.0, 0.05])
    point_y = torch.tensor([-0.1, -0.05, 0.0, 0.05, 0.1])
    xx, yy = torch.meshgrid(point_x, point_y, indexing="ij")
    term._base_height_points = torch.stack(
        (xx.flatten(), yy.flatten(), torch.zeros(xx.numel())), dim=1
    ).expand(num_envs, -1, -1)
    term._height_scan_points, term._num_height_scan_points = term._init_height_scan_points()
    scan_positions = quat_apply_yaw(
        quat.repeat(1, term._num_height_scan_points), term._height_scan_points, True
    ) + positions[:, None, :]
    scan = term._falcon_heightfield_heights(scan_positions, None)
    offset_scan = term._falcon_heightfield_heights(scan_positions, offsets)
    term._enable_height_scan = True
    term._height_measurements_cache = offset_scan
    relative_scan = height_measurements(term.env, min_height=-0.5, max_height=0.5)
    base, _ = term._falcon_base_heights(slice(None))
    foot, _ = term._falcon_feet_heights(slice(None))
    torch.save(
        {
            "samples": samples,
            "root": torch.cat((positions, quat[:, [3, 0, 1, 2]]), dim=1),
            "feet": feet,
            "offsets": offsets,
            "stones": stones,
            "scan": scan,
            "offset_scan": offset_scan,
            "relative_scan": relative_scan,
            "base": torch.where(stones, positions[:, 2], base),
            "foot": torch.where(stones[:, None], feet[..., 2], foot),
        },
        path,
    )


def check_port(path, device):
    from rpl_mjlab.terrains.heights import RplHeightfield

    fixture = torch.load(path, map_location=device, weights_only=True)
    grid = RplHeightfield(fixture["samples"], [-2.0, -2.0])
    root, offsets, stones = (fixture[key] for key in ("root", "offsets", "stones"))
    actual = {
        "scan": grid.scan(root),
        "offset_scan": grid.scan(root, offsets),
        "relative_scan": grid.relative_scan(root, offsets),
        "base": grid.base_clearance(root, stones),
        "foot": grid.foot_clearance(fixture["feet"], stones),
    }
    for key, result in actual.items():
        torch.testing.assert_close(result, fixture[key], atol=1e-7, rtol=0)
    print(f"{device}: all five height outputs match the released source")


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
