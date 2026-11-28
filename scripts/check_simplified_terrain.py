"""Check the simplified RPL geometry and exercise its registered G1 task."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

from rpl_mjlab.tasks.simplified_control import make_simplified_terrain
from rpl_mjlab.terrains.heights import rasterize_heightfield
from rpl_mjlab.terrains.simplified import (
    HORIZONTAL_SCALE,
    PLATFORM_SIZE,
    PROFILE_COLUMNS,
    TILE_SIZE,
    VERTICAL_SCALE,
    build_simplified_tile,
)


def ray(model, data, x, y):
    normal = np.empty(3)
    distance = mujoco.mj_ray(
        model,
        data,
        np.array([x, y, 5.0]),
        np.array([0.0, 0.0, -1.0]),
        None,
        True,
        -1,
        None,
        normal,
    )
    assert distance >= 0
    return 5.0 - distance, normal


def check_tiles():
    report = {}
    for route in (
        "stepping_stones_columns",
        "stairs_up",
        "stairs_down",
        "slope_up",
        "slope_down",
    ):
        spec = mujoco.MjSpec()
        spec.worldbody.add_body(name="terrain")
        origin, geoms = build_simplified_tile(
            spec, route, 0.9, np.random.default_rng(1)
        )
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        samples_grid = rasterize_heightfield(spec, (0, 0), (9, 9))
        sample_points = {
            "stepping_stones_columns": [(0.1, 3.8), (0.5, 3.8), (0.95, 3.8)],
            "stairs_up": [(0.1, 4), (0.35, 4), (0.6, 4)],
            "stairs_down": [(0.1, 4), (0.35, 4), (0.6, 4)],
            "slope_up": [(1.05, 4), (4, 2), (6.45, 4), (4, 7)],
            "slope_down": [(1.05, 4), (4, 2), (6.45, 4), (4, 7)],
        }
        max_error = 0.0
        for x, y in [(4, 4), (8.5, 4), (4, 8.5), *sample_points[route]]:
            cell = tuple(np.rint(np.array([x, y]) / HORIZONTAL_SCALE).astype(int))
            sampled = float(samples_grid[cell]) * VERTICAL_SCALE
            max_error = max(max_error, abs(sampled - ray(model, data, x, y)[0]))
        tolerance = VERTICAL_SCALE + 1e-6 if route.startswith("slope") else 1e-6
        assert max_error <= tolerance, (route, max_error)
        height, normal = ray(model, data, 4.0, 4.0)
        np.testing.assert_allclose(height, origin[2], atol=1e-6)
        np.testing.assert_allclose(normal, [0, 0, 1], atol=1e-6)
        assert abs(ray(model, data, 8.5, 4.0)[0]) < 1e-6
        assert abs(ray(model, data, 4.0, 8.5)[0]) < 1e-6

        if route == "stepping_stones_columns":
            # At the hard setting the first center row has a gap between
            # its first two stones. Their surfaces have the same elevation.
            first = ray(model, data, 0.1, 3.775)[0]
            gap = ray(model, data, 0.5, 3.775)[0]
            second = ray(model, data, 0.95, 3.775)[0]
            np.testing.assert_allclose([first, second], [0, 0], atol=1e-6)
            assert -2.5 <= gap <= -0.4
        elif route.startswith("stairs"):
            samples = [ray(model, data, x, 4.0) for x in (0.125, 0.375, 0.625)]
            direction = -1 if route == "stairs_up" else 1
            rise = int((0.01 + 0.25 * 0.9) / 0.005) * 0.005 * direction
            np.testing.assert_allclose(
                [h for h, _ in samples], [0, rise, 2 * rise], atol=1e-6
            )
            np.testing.assert_allclose(
                [n for _, n in samples], [[0, 0, 1]] * 3, atol=1e-6
            )
            cells = round(TILE_SIZE / HORIZONTAL_SCALE)
            step_cells = round(0.25 / HORIZONTAL_SCALE)
            steps = round((TILE_SIZE - PLATFORM_SIZE) / (2 * 0.25))
            indices = np.arange(cells)
            edge_distance = np.minimum(indices, cells - 1 - indices)
            tread = np.minimum(np.minimum.outer(edge_distance, edge_distance) // step_cells, steps)
            np.testing.assert_array_equal(
                samples_grid[:cells, :cells], tread * round(rise / VERTICAL_SCALE)
            )
            assert len(geoms) == (steps + 3 if direction > 0 else 4 * steps + 3)
        else:
            direction = -1 if route == "slope_up" else 1
            assert height * direction > 0
            for x, y in (
                (1, 4),
                (2, 4),
                (4, 1),
                (4, 2),
                (7, 4),
                (6, 4),
                (4, 7),
                (4, 6),
            ):
                actual, normal = ray(model, data, x, y)
                inset = min(x, y, 8 - x, 8 - y)
                np.testing.assert_allclose(actual, height * inset / 3, atol=1e-6)
                assert 0 < normal[2] < 1
            assert model.nmesh == 4
        report[route] = {
            "geoms": len(geoms),
            "spawn_surface_m": height,
            "grid_to_ray_max_error_m": max_error,
        }

    for profile, columns in PROFILE_COLUMNS.items():
        generator = make_simplified_terrain(profile).terrain_generator
        assert generator.num_rows == 10 and generator.num_cols == 20
        actual = Counter(tile.route for tile in generator.sub_terrains.values())
        assert actual == dict(columns)
    return report


def check_task(device, num_envs, profile, *, spatial_broadphase=False):
    import mujoco_warp as mjw
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    from rpl_mjlab.robots.g1.config import G1
    from rpl_mjlab.tasks.environment import RplEnv, RplEnvCfg
    from rpl_mjlab.tasks.flat_control import foot_contact_forces

    cfg = load_env_cfg(f"Mjlab-RPL-Control-Simplified-{profile.title()}-Unitree-G1", play=True)
    cfg.scene.num_envs = num_envs
    started = perf_counter()
    if spatial_broadphase:
        env = RplEnv(RplEnvCfg(**vars(cfg), spatial_broadphase=True), device=device)
    else:
        env = ManagerBasedRlEnv(cfg, device=device)
    build_time = perf_counter() - started
    try:
        broadphase = mjw.BroadphaseType(env.sim.wp_model.opt.broadphase)
        assert broadphase == mjw.BroadphaseType.NXN, broadphase.name
        if spatial_broadphase:
            assert env.terrain_broadphase is not None
        terrain = env.scene.terrain
        assert terrain.terrain_origins.shape == (10, 20, 3)
        origins = terrain.terrain_origins
        torch.testing.assert_close(
            torch.diff(origins[:, 0, 0]), torch.full((9,), 9.0, device=device)
        )
        torch.testing.assert_close(
            torch.diff(origins[0, :, 1]), torch.full((19,), 9.0, device=device)
        )
        ids = torch.arange(num_envs, device=device)
        torch.testing.assert_close(
            terrain.terrain_types, (ids // max(num_envs // 20, 1)).clamp(max=19)
        )
        terrain.terrain_levels[:] = 9
        stay = torch.zeros(num_envs, device=device, dtype=torch.bool)
        terrain.update_env_origins(ids, stay, stay)
        env.reset()
        robot = env.scene["robot"]
        expected = env.scene.env_origins + torch.tensor(
            G1["root_position"], device=device
        )
        torch.testing.assert_close(robot.data.root_link_pos_w, expected)
        action = torch.zeros(num_envs, 29, device=device)
        seen_contact = torch.zeros((num_envs, 2), device=device, dtype=torch.bool)
        overflow = torch.zeros(num_envs, device=device, dtype=torch.int32)
        for _ in range(8):
            obs, _, terminated, timed_out, _ = env.step(action)
            assert torch.isfinite(obs["actor"]).all()
            height_grid = obs["perception_obs_wo_noise"]
            assert height_grid.shape == (num_envs, 160)
            assert (height_grid.abs() <= 0.5).all()
            assert not (terminated | timed_out).any()
            seen_contact |= foot_contact_forces(env)[:, :, 2] > 1.0
            overflow |= env.sim.data.overflow
        assert seen_contact.all(), seen_contact
        assert not overflow.any(), torch.unique(overflow)
        # Verify one environment can move to an easier row and reset in place.
        changed = ids[:1]
        other = robot.data.root_link_pos_w[1:].clone()
        terrain.update_env_origins(changed, stay[:1], ~stay[:1])
        env.reset(env_ids=changed)
        assert terrain.terrain_levels[0] == 8
        torch.testing.assert_close(
            robot.data.root_link_pos_w[0],
            env.scene.env_origins[0] + torch.tensor(G1["root_position"], device=device),
        )
        torch.testing.assert_close(robot.data.root_link_pos_w[1:], other)

        # The same clearance triggers on platforms at very different world Z.
        root = robot.data.root_link_pose_w.clone()
        low_height = env.cfg.terminations["low_height"]
        for clearance in (0.31, 0.29):
            root[:, 2] = env.scene.env_origins[:, 2] + clearance
            robot.write_root_link_pose_to_sim(root)
            actual = low_height.func(env, **low_height.params)
            assert (actual == (clearance < 0.3)).all()
        return {
            "device": device,
            "worlds": num_envs,
            "broadphase": broadphase.name,
            "spatial_broadphase": spatial_broadphase,
            "geom_count": env.sim.mj_model.ngeom,
            "build_s": build_time,
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--num-envs", type=int, default=20)
    parser.add_argument("--profile", choices=PROFILE_COLUMNS, default="mixed")
    parser.add_argument("--tiles-only", action="store_true")
    parser.add_argument("--spatial-broadphase", action="store_true", help="Check the CUDA training search")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.spatial_broadphase and (args.device == "cpu" or args.tiles_only):
        parser.error("--spatial-broadphase requires a CUDA task check")
    report = {"tiles": check_tiles()}
    if not args.tiles_only:
        report["task"] = check_task(
            args.device, args.num_envs, args.profile, spatial_broadphase=args.spatial_broadphase,
        )
    result = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
