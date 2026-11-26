"""Compare released RPL triangle geometry with native MuJoCo Warp heightfields."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np


def capture_reference(output: Path, expanded: bool) -> None:
    from holosoma.simulator.shared.terrain import Terrain
    from holosoma.utils.terrain_utils import convert_heightfield_to_trimesh
    from rpl_training.config_values import terrain as presets

    cases = {
        "stones": (
            presets.terrain_locomotion_falcon_expert_stones,
            "stepping_stones_columns",
        ),
        "stairs": (presets.terrain_locomotion_falcon_expert_stairs, "stairs_up"),
    }
    if expanded:
        cases.update(
            stairs_down=(
                presets.terrain_locomotion_falcon_expert_stairs,
                "stairs_down",
            ),
            slope_up=(presets.terrain_locomotion_falcon_expert_slopes, "slope_up"),
            slope_down=(presets.terrain_locomotion_falcon_expert_slopes, "slope_down"),
            distill_slope=(presets.terrain_locomotion_multi_falcon, "slopes"),
        )
    fields = {}
    for name, (preset, terrain_type) in cases.items():
        np.random.seed(1)
        # Preserve the per-type generator and row difficulty in a single column.
        # Later columns in the full release consume additional RNG draws.
        cfg = replace(
            preset.terrain_term,
            num_cols=1,
            border_size=0,
            terrain_config={terrain_type: 1.0},
        )
        terrain = Terrain(cfg, num_robots=1)
        stride = terrain._length_per_env_pixels + terrain._spacing_pixels
        start = terrain._border + (cfg.num_rows - 1) * stride
        raw = terrain.height_field_raw[
            start : start + terrain._length_per_env_pixels,
            terrain._border : terrain._border + terrain._width_per_env_pixels,
        ]
        vertices, triangles, _, _ = convert_heightfield_to_trimesh(
            raw, cfg.horizontal_scale, cfg.vertical_scale, cfg.slope_treshold
        )
        fields[f"{name}_raw"] = raw
        fields[f"{name}_vertices"] = vertices
        fields[f"{name}_triangles"] = triangles
        fields[f"{name}_scales"] = [
            cfg.horizontal_scale,
            cfg.vertical_scale,
            cfg.slope_treshold,
        ]
    np.savez_compressed(output, **fields)


def capture_slope_atlas(output: Path) -> None:
    from holosoma.simulator.shared.terrain import Terrain
    from holosoma.utils.terrain_utils import convert_heightfield_to_trimesh
    from rpl_training.config_values.terrain import (
        terrain_locomotion_falcon_expert_slopes,
    )

    cfg = terrain_locomotion_falcon_expert_slopes.terrain_term
    np.random.seed(1)
    terrain = Terrain(cfg, num_robots=1)
    raw = terrain.height_field_raw
    fields = {
        "scales": [cfg.horizontal_scale, cfg.vertical_scale, cfg.slope_treshold],
        "origins": terrain._env_origins,
        "type_grid": terrain.terrain_type_grid,
    }
    # Include all columns at the hardest row so both slope directions use
    # the true RNG sequence and surrounding cells in the released atlas.
    x0 = terrain._border + (cfg.num_rows - 1) * (
        terrain._length_per_env_pixels + terrain._spacing_pixels
    )
    for col in range(cfg.num_cols):
        y0 = terrain._border + col * (
            terrain._width_per_env_pixels + terrain._spacing_pixels
        )
        tile = raw[
            x0 - 1 : x0 + terrain._length_per_env_pixels + 1,
            y0 - 1 : y0 + terrain._width_per_env_pixels + 1,
        ]
        vertices, triangles, _, _ = convert_heightfield_to_trimesh(
            tile, *fields["scales"]
        )
        fields[f"{col}_raw"] = tile
        fields[f"{col}_vertices"] = vertices
        fields[f"{col}_triangles"] = triangles
    np.savez_compressed(output, **fields)


def sample_points(raw, horizontal_scale, vertical_scale, slope_threshold):
    """Sample between consecutive raw heights along each steep grid edge."""
    up = np.argwhere(
        np.abs(np.diff(raw.astype(np.float64), axis=0)) * vertical_scale
        > slope_threshold * horizontal_scale
    )
    across = np.argwhere(
        np.abs(np.diff(raw.astype(np.float64), axis=1)) * vertical_scale
        > slope_threshold * horizontal_scale
    )
    points = np.concatenate((up + (0.5, 0.25), across + (0.25, 0.5)))
    inside = np.all((points >= 2.0) & (points < np.array(raw.shape) - 3), axis=1)
    return points[inside] * horizontal_scale


def reference_surface_spec(vertices, triangles):
    import mujoco

    spec = mujoco.MjSpec()
    spec.add_mesh(
        name="reference_surface",
        uservert=vertices.flatten().tolist(),
        userface=triangles.flatten().tolist(),
    )
    spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="reference_surface",
        contype=0,
        conaffinity=0,
    )
    return spec


def reference_ray_heights(vertices, triangles, points):
    import mujoco

    model = reference_surface_spec(vertices, triangles).compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    direction = np.array([0.0, 0.0, -1.0])
    geom_id = np.empty(1, dtype=np.int32)
    distances = np.array(
        [
            mujoco.mj_ray(
                model, data, np.array([*point, 10.0]), direction, None, 1, -1, geom_id
            )
            for point in points
        ]
    )
    return 10.0 - distances


def heightfield_ray_heights(raw, scales, points, device):
    import mujoco
    import mujoco_warp
    import warp as wp
    from mujoco_warp._src.types import vec6

    horizontal_scale, vertical_scale, _ = scales
    elevation = np.ascontiguousarray(raw.T, dtype=np.float32) * vertical_scale
    low, high = elevation.min(), elevation.max()
    span = high - low
    extent = (np.array(raw.shape) - 1) * horizontal_scale / 2.0
    spec = mujoco.MjSpec()
    spec.add_hfield(
        name="raw",
        size=[*extent, span, 0.1],
        nrow=elevation.shape[0],
        ncol=elevation.shape[1],
        userdata=((elevation - low) / span).flatten().tolist(),
    )
    spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_HFIELD,
        hfieldname="raw",
        pos=[*extent, low],
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)

    with wp.ScopedDevice(device):
        model_wp = mujoco_warp.put_model(model)
        data_wp = mujoco_warp.put_data(model, data, nworld=1)
        pnt = np.column_stack((points, np.full(len(points), 10.0)))[None]
        direction = np.broadcast_to((0.0, 0.0, -1.0), pnt.shape)
        distances = wp.empty((1, len(points)), dtype=float)
        geomids = wp.empty((1, len(points)), dtype=int)
        normals = wp.empty((1, len(points)), dtype=wp.vec3)
        mujoco_warp.rays(
            model_wp,
            data_wp,
            wp.array(pnt, dtype=wp.vec3),
            wp.array(direction, dtype=wp.vec3),
            vec6(-1, -1, -1, -1, -1, -1),
            True,
            wp.full(len(points), -1, dtype=int),
            distances,
            geomids,
            normals,
        )
        return 10.0 - distances.numpy().flatten()


def rigid_flex_status(device: str) -> str:
    import mujoco
    import mujoco_warp
    import warp as wp

    model = mujoco.MjModel.from_xml_string(
        """<mujoco>
        <worldbody>
          <body pos="0.2 0.2 2"><freejoint/><geom type="sphere" size="0.1"/></body>
        </worldbody>
        <deformable>
          <flex name="terrain" dim="2" body="world" radius="0.001"
                vertex="0 0 0 1 0 0 0 1 0 1 1 1" element="0 1 2 2 1 3"/>
        </deformable>
        </mujoco>"""
    )
    with wp.ScopedDevice(device):
        try:
            mujoco_warp.put_model(model)
        except NotImplementedError as error:
            return str(error)
    return "accepted"


def compare_surfaces(fixture: Path, device: str) -> dict:
    result = {"device": device, "cases": {}}
    with np.load(fixture) as capture:
        for name in ("stones", "stairs"):
            raw = capture[f"{name}_raw"]
            scales = capture[f"{name}_scales"]
            points = sample_points(raw, *scales)
            exact = reference_ray_heights(
                capture[f"{name}_vertices"], capture[f"{name}_triangles"], points
            )
            # Check axis order and height scaling inside flat cells. Interior
            # rays avoid starting directly over a shared triangle vertex.
            lower_corner = raw[:-1, :-1]
            flat = (
                (lower_corner == raw[1:, :-1])
                & (lower_corner == raw[:-1, 1:])
                & (lower_corner == raw[1:, 1:])
            )
            cells = np.argwhere(flat)
            indices = np.random.default_rng(1).choice(len(cells), 256, replace=False)
            cells = cells[indices]
            nodes = np.random.default_rng(1).integers(
                2, np.array(raw.shape) - 2, size=(256, 2)
            )
            samples = np.concatenate(
                [points, (cells + (0.25, 0.5)) * scales[0], nodes * scales[0]]
            )
            heights = heightfield_ray_heights(raw, scales, samples, device)
            target, flat_heights, node_heights = np.split(
                heights, [len(points), len(points) + len(cells)]
            )
            raw_heights = raw[cells[:, 0], cells[:, 1]] * scales[1]
            np.testing.assert_allclose(flat_heights, raw_heights, rtol=0, atol=2e-4)
            node_errors = np.abs(
                node_heights - raw[nodes[:, 0], nodes[:, 1]] * scales[1]
            )
            valid = (exact < 10.0) & (target < 10.0)
            points, exact, target = points[valid], exact[valid], target[valid]
            delta = np.abs(exact - target)
            worst = int(delta.argmax())
            result["cases"][name] = {
                "tested": int(valid.size),
                "ray_hits_on_both": int(valid.sum()),
                "raw_flat_cell_maximum_error_m": float(
                    np.max(np.abs(flat_heights - raw_heights))
                ),
                "raw_grid_node_count_over_1mm": int((node_errors > 0.001).sum()),
                "raw_grid_node_maximum_error_m": float(node_errors.max()),
                "count_absolute_error_over_1cm": int((delta > 0.01).sum()),
                "median_absolute_error_m": float(np.median(delta)),
                "maximum_absolute_error_m": float(delta[worst]),
                "worst_xy_m": points[worst].tolist(),
                "worst_reference_height_m": float(exact[worst]),
                "worst_heightfield_height_m": float(target[worst]),
            }
    result["rigid_flex"] = rigid_flex_status(device)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("capture", "capture-slope-atlas", "compare")
    )
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda:0"))
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--expanded",
        action="store_true",
        help="Capture additional rough-terrain tiles.",
    )
    args = parser.parse_args()
    if args.command == "capture":
        capture_reference(args.fixture, args.expanded)
        return
    if args.command == "capture-slope-atlas":
        capture_slope_atlas(args.fixture)
        return
    report = json.dumps(compare_surfaces(args.fixture, args.device), indent=2)
    if args.output is not None:
        args.output.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
