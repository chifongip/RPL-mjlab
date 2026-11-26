"""Measure the native RPL terrain prototype against the released triangles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
from probe_rpl_terrain import reference_surface_spec, sample_points

from rpl_mjlab.terrains.collision import add_terrain_colliders

_GEOMETRY_TOLERANCE_M = 0.001


def cpu_rays(model, points, directions):
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    ids = np.empty(1, dtype=np.int32)
    distances = np.empty(len(points))
    normals = np.zeros_like(points)
    for i, (point, direction) in enumerate(zip(points, directions, strict=True)):
        distances[i] = mujoco.mj_ray(
            model, data, point, direction, None, True, -1, ids, normals[i]
        )
    return distances, normals


def warp_rays(model, points, directions, device):
    import mujoco_warp as mjw
    import warp as wp
    from mujoco_warp._src.types import vec6

    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    shape = (1, len(points))
    with wp.ScopedDevice(device):
        model_wp = mjw.put_model(model)
        data_wp = mjw.put_data(model, data)
        distances = wp.empty(shape, dtype=float)
        geomids = wp.empty(shape, dtype=int)
        normals = wp.empty(shape, dtype=wp.vec3)
        mjw.rays(
            model_wp,
            data_wp,
            wp.array(points[None], dtype=wp.vec3),
            wp.array(directions[None], dtype=wp.vec3),
            vec6(-1, -1, -1, -1, -1, -1),
            True,
            wp.full(len(points), -1, dtype=int),
            distances,
            geomids,
            normals,
        )
        return distances.numpy()[0], normals.numpy()[0]


def make_probes(raw, vertices, triangles, scales):
    rng = np.random.default_rng(1)
    count = np.array(raw.shape) - 3
    centers = (rng.uniform(2, count, size=(1024, 2))) * scales[0]
    edge_points = sample_points(raw, *scales)
    # Probe just to either side of ties and record the exact-tie results too.
    offset = np.array([0.00013, 0.00007])
    xy = np.concatenate(
        (centers, edge_points + offset, edge_points - offset, edge_points)
    )
    points = np.column_stack((xy, np.full(len(xy), 4.0)))
    directions = np.broadcast_to((0.0, 0.0, -1.0), points.shape)
    groups = np.full(len(points), "down", dtype="U12")
    groups[len(centers) + 2 * len(edge_points) :] = "edge_tie"

    faces = vertices[triangles]
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    strength = np.linalg.norm(normals, axis=1)
    nondegenerate = strength > 1e-7
    centroid = np.einsum("i,fij->fj", [0.25137, 0.31391, 0.43472], faces)
    # The native colliders close the cropped tile at its boundary. Compare
    # internal geometry away from the crop where the reference tile continues.
    interior = ((centroid[:, :2] > 0.1) & (centroid[:, :2] < (count * scales[0]))).all(
        axis=1
    )
    for name, mask, limit in (
        ("wall", np.abs(normals[:, 2]) < 1e-8, 1024),
        ("underside", normals[:, 2] < -1e-8, 1024),
        (
            "slope",
            (normals[:, 2] > 1e-8) & (np.abs(normals[:, :2]) > 1e-8).any(axis=1),
            1024,
        ),
    ):
        ids = np.flatnonzero(nondegenerate & interior & mask)
        if len(ids) > limit:
            ids = rng.choice(ids, limit, replace=False)
        normals_for_probe = normals[ids] / strength[ids, None]
        points = np.concatenate((points, centroid[ids] + 0.002 * normals_for_probe))
        directions = np.concatenate((directions, -normals_for_probe))
        groups = np.concatenate((groups, np.full(len(ids), name, dtype=groups.dtype)))
    return points, directions, groups


def compare(
    fixture: Path, device: str, cases: list[str] | None, heightfields: bool
) -> dict:
    results = {}
    with np.load(fixture) as captured:
        for name in cases or [
            key.removesuffix("_raw") for key in captured if key.endswith("_raw")
        ]:
            raw, vertices, triangles, scales = (
                captured[f"{name}_{field}"]
                for field in ("raw", "vertices", "triangles", "scales")
            )
            points, directions, groups = make_probes(raw, vertices, triangles, scales)
            reference = reference_surface_spec(vertices, triangles).compile()
            expected, expected_normals = cpu_rays(reference, points, directions)
            spec = mujoco.MjSpec()
            start = perf_counter()
            try:
                summary = add_terrain_colliders(
                    spec,
                    vertices,
                    triangles,
                    *scales[:2],
                    grid_shape=raw.shape if heightfields else None,
                )
            except ValueError as error:
                results[name] = {"conversion_error": str(error)}
                continue
            summary["build_s"] = perf_counter() - start
            start = perf_counter()
            target = spec.compile()
            summary["compile_s"] = perf_counter() - start
            actual, normals = warp_rays(target, points, directions, device)
            for group in np.unique(groups):
                # A face-local probe that hits another triangle first did not
                # start in the open space immediately outside the tested face.
                selected = (groups == group) & (
                    (group in {"down", "edge_tie"})
                    | np.isclose(expected, 0.002, atol=1e-5)
                )
                valid = selected & (expected >= 0) & (actual >= 0)
                difference = np.abs(actual[valid] - expected[valid])
                alignment = (normals[valid] * expected_normals[valid]).sum(axis=1)
                summary[group] = {
                    "tested": int(selected.sum()),
                    "hit_mismatch": int(
                        (selected & ((actual >= 0) != (expected >= 0))).sum()
                    ),
                    "hits_over_tolerance": int(
                        (difference > _GEOMETRY_TOLERANCE_M).sum()
                    ),
                    "max_abs_error_m": float(difference.max(initial=0.0)),
                    "normals_over_2_degrees": int(
                        (alignment < np.cos(np.deg2rad(2))).sum()
                    ),
                }
            results[name] = summary
    return {
        "device": device,
        "geometry_tolerance_m": _GEOMETRY_TOLERANCE_M,
        "cases": results,
    }


def measure_atlas(fixture: Path) -> dict:
    """Count the colliders needed just for the sampled row of a shared atlas."""
    with np.load(fixture) as data:
        scales = data["scales"]
        columns = {}
        for col in range(data["type_grid"].shape[1]):
            vertices, triangles = (
                data[f"{col}_{item}"] for item in ("vertices", "triangles")
            )
            try:
                parts = add_terrain_colliders(
                    mujoco.MjSpec(),
                    vertices,
                    triangles,
                    *scales[:2],
                    grid_shape=data[f"{col}_raw"].shape,
                )
            except ValueError as error:
                columns[col] = {"conversion_error": str(error)}
                continue
            columns[col] = parts
        colliders = sum(
            parts.get("boxes", 0)
            + parts.get("prisms", 0)
            + parts.get("heightfields", 0)
            for parts in columns.values()
        )
        # Warp stores each geom's vec3 position and mat33 orientation for every world.
        pose_bytes = 12 * np.dtype(np.float32).itemsize
        return {
            "columns": columns,
            "colliders": colliders,
            "host_unfiltered_pair_index_bytes": (
                colliders * (colliders - 1) * np.dtype(np.intp).itemsize
            ),
            "geom_pose_only_bytes": {
                worlds: colliders * worlds * pose_bytes for worlds in (256, 1024, 4096)
            },
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda:0"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case", action="append")
    parser.add_argument("--heightfields", action="store_true")
    parser.add_argument("--measure-atlas", action="store_true")
    args = parser.parse_args()
    result = (
        measure_atlas(args.fixture)
        if args.measure_atlas
        else compare(args.fixture, args.device, args.case, args.heightfields)
    )
    report = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
