"""Construct native static colliders from RPL's corrected terrain triangles."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import mujoco
import numpy as np
from scipy.ndimage import binary_dilation

from rpl_mjlab.terrains.rectangles import flat_rectangles

_BOX = mujoco.mjtGeom.mjGEOM_BOX
_MESH = mujoco.mjtGeom.mjGEOM_MESH
_EPS = 1e-9


def _cross_xy(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _area(polygon):
    return _cross_xy(polygon, np.roll(polygon, -1, axis=0)).sum() * 0.5


def _split_polygon(polygon, start, end):
    """Return the polygon on each side of a directed line."""
    sides = _cross_xy(end - start, polygon - start)
    left, right = [], []
    for i, current in enumerate(polygon):
        previous = polygon[i - 1]
        first, second = sides[i - 1], sides[i]
        if first * second < 0:
            intersection = previous + (current - previous) * first / (first - second)
            left.append(intersection)
            right.append(intersection)
        if second >= 0:
            left.append(current)
        if second <= 0:
            right.append(current)
    return np.asarray(left).reshape(-1, 2), np.asarray(right).reshape(-1, 2)


def _partition(polygon, clip):
    """Split a convex polygon into its intersection and exterior pieces."""
    exterior = []
    for start, end in zip(clip, np.roll(clip, -1, axis=0), strict=True):
        polygon, outside = _split_polygon(polygon, start, end)
        if len(outside) >= 3 and _area(outside) > _EPS:
            exterior.append(outside)
        if len(polygon) < 3 or _area(polygon) <= _EPS:
            return None, exterior
    return polygon, exterior


def _height(face, normal, points):
    return face[0, 2] - (points - face[0, :2]) @ normal[:2] / normal[2]


def _overlaps_window(low, high, window):
    return window is None or (np.all(high >= window[0]) and np.all(low <= window[1]))


def _split_overhangs(faces, normals, upward, downward):
    """Assign upper faces a local underside where their projections overlap."""
    face_min = faces[:, :, :2].min(axis=1)
    face_max = faces[:, :, :2].max(axis=1)
    regions = {}
    for lower in downward:
        clip = faces[lower, ::-1, :2]
        overlaps = ((face_min < face_max[lower]) & (face_max > face_min[lower])).all(
            axis=1
        )
        for other in downward[overlaps[downward]]:
            if (
                other < lower
                and _partition(clip, faces[other, ::-1, :2])[0] is not None
            ):
                raise ValueError("Overlapping RPL undersides need a layered partition")
        for upper in upward[overlaps[upward]]:
            original = regions.get(upper, [(faces[upper, :, :2], None)])
            parts = []
            changed = False
            for polygon, underside in original:
                intersection, exterior = _partition(polygon, clip)
                if intersection is None:
                    parts.append((polygon, underside))
                    continue
                thickness = _height(
                    faces[upper], normals[upper], intersection
                ) - _height(faces[lower], normals[lower], intersection)
                if thickness.max() <= _EPS:
                    parts.append((polygon, underside))
                    continue
                if thickness.min() < -_EPS or underside is not None:
                    raise ValueError(
                        "Intersecting RPL surface layers need a convex partition"
                    )
                changed = True
                parts.extend((piece, None) for piece in exterior)
                parts.append((intersection, lower))
            if changed:
                regions[upper] = parts
    return regions


def _flat_cells(faces, upward, modified):
    """Identify unit squares made of two coplanar, complementary triangles."""
    keys = defaultdict(list)
    points = faces[upward, :, :2]
    corners = points.min(axis=1)
    local = points - corners[:, None]
    flat = np.all(faces[upward, :, 2] == faces[upward, :1, 2], axis=1)
    unit = np.all(local.max(axis=1) == 1, axis=1)
    selected = np.flatnonzero(flat & unit)
    masks = np.bitwise_or.reduce(
        1 << (2 * local[selected, :, 0] + local[selected, :, 1]), axis=1
    )
    for i, mask in zip(selected, masks, strict=True):
        face_id = upward[i]
        if face_id not in modified:
            x, y = corners[i]
            z = faces[face_id, 0, 2]
            keys[(int(x), int(y), int(z))].append((face_id, mask))

    cells = []
    covered = set()
    for cell, pair in keys.items():
        if len(pair) == 2 and pair[0][1] & pair[1][1] in (0b0110, 0b1001):
            covered.update((pair[0][0], pair[1][0]))
            cells.append(cell)
    return cells, covered


def _merge_stretched_cells(faces, upward, regions, cells, covered):
    """Recover whole flat cells from the triangles stretched by edge snapping."""
    full = set(cells)
    pieces: dict[tuple[int, int, int], list[tuple[int, np.ndarray]]] = defaultdict(list)
    candidates = upward[np.all(faces[upward, :, 2] == faces[upward, :1, 2], axis=1)]
    remaining = {}
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    for face_id in candidates:
        if face_id in covered or face_id in regions:
            continue
        xy = faces[face_id, :, :2]
        x0, y0 = xy.min(axis=0)
        x1, y1 = xy.max(axis=0)
        z = faces[face_id, 0, 2]
        remaining[face_id] = []
        for x in range(x0, x1):
            for y in range(y0, y1):
                key = (x, y, z)
                if key in full:
                    continue
                polygon = xy
                if x1 - x0 != 1 or y1 - y0 != 1:
                    polygon, _ = _partition(xy, square + [x, y])
                if polygon is not None:
                    pieces[key].append((face_id, polygon))

    for key, cell_parts in pieces.items():
        area = sum(_area(polygon) for _, polygon in cell_parts)
        if abs(area - 1) < _EPS and all(
            _partition(first, second)[0] is None
            for (_, first), (_, second) in combinations(cell_parts, 2)
        ):
            cells.append(key)
        else:
            for face_id, polygon in cell_parts:
                remaining[face_id].append((polygon, None))
    return remaining


def _add_prism(spec, body, name, outline, bottom, top, scales):
    """Build a closed convex mesh between two planes over a convex polygon."""
    count = len(outline)
    verts = np.vstack(
        (np.column_stack((outline, bottom)), np.column_stack((outline, top)))
    )
    indices = []
    for i in range(1, count - 1):
        indices.extend(((0, i + 1, i), (count, count + i, count + i + 1)))
    for i in range(count):
        j = (i + 1) % count
        indices.extend(((i, j, count + j), (i, count + j, count + i)))
    # The two planes may meet along an edge or at a corner.
    verts, mapping = np.unique(np.round(verts, decimals=9), axis=0, return_inverse=True)
    faces = mapping[np.asarray(indices)]
    tri = verts[faces]
    area = np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    faces = faces[area > _EPS]
    spec.add_mesh(
        name=name,
        uservert=(verts * scales).ravel().tolist(),
        userface=faces.ravel().tolist(),
    )
    body.add_geom(name=name, type=_MESH, meshname=name, contype=0, conaffinity=1)


def _add_regular_heightfields(
    spec, body, name, grid, triangles, shape, floor, scales, window
):
    """Use native heightfields where snapping leaves the source grid intact."""
    lattice = grid.reshape(*shape, 3)
    origin = lattice[:, :, :2].min(axis=(0, 1))
    xy = np.moveaxis(np.indices(shape), 0, -1) + origin
    moved = (lattice[:, :, :2] != xy).any(axis=-1)
    dirty = moved[:-1, :-1] | moved[1:, :-1] | moved[:-1, 1:] | moved[1:, 1:]
    # A snapped triangle can extend one cell past any of its original edges.
    clean = ~binary_dilation(dirty, structure=np.ones((3, 3)))
    elevations = lattice[:, :, 2]
    heightfields = 0
    covered = set()
    cells = [(int(x), int(y), 0) for x, y in np.argwhere(clean)]
    for (x0, y0, _), (x1, y1, _) in flat_rectangles(cells):
        if (x1 - x0) * (y1 - y0) < 8:
            continue
        heights = elevations[x0 : x1 + 1, y0 : y1 + 1]
        low = heights.min()
        span = heights.max() - low
        if not span:
            continue
        x, y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1), indexing="ij")
        i00 = (x * shape[1] + y).ravel()
        i10 = i00 + shape[1]
        expected = np.stack(
            (
                np.stack((i00, i10 + 1, i00 + 1), axis=-1),
                np.stack((i00, i10, i10 + 1), axis=-1),
            ),
            axis=1,
        ).reshape(-1, 3)
        indices = (2 * (x * (shape[1] - 1) + y)).ravel()
        indices = np.column_stack((indices, indices + 1)).ravel()
        if not np.array_equal(triangles[indices], expected):
            raise ValueError(
                "Heightfield patches require the released RPL triangle order"
            )
        covered.update(indices)
        heightfields += 1
        if not _overlaps_window(origin + [x0, y0], origin + [x1, y1], window):
            continue
        half_extent = np.array([x1 - x0, y1 - y0]) * scales[:2] * 0.5
        center = (np.array([(x0 + x1) * 0.5, (y0 + y1) * 0.5]) + origin) * scales[:2]
        field_name = f"{name}_hfield_{heightfields - 1}"
        # MuJoCo columns are X, rows are Y. Its cell diagonal also runs
        # from (x0, y0) to (x1, y1) as in the released converter.
        spec.add_hfield(
            name=field_name,
            nrow=heights.shape[1],
            ncol=heights.shape[0],
            size=[*half_extent, span * scales[2], (low - floor) * scales[2]],
            userdata=((heights.T - low) / span).ravel().tolist(),
        )
        body.add_geom(
            name=field_name,
            type=mujoco.mjtGeom.mjGEOM_HFIELD,
            hfieldname=field_name,
            pos=(*center, low * scales[2]),
            contype=0,
            conaffinity=1,
        )
    return heightfields, covered


def add_terrain_colliders(
    spec: mujoco.MjSpec,
    vertices: np.ndarray,
    triangles: np.ndarray,
    horizontal_scale: float,
    vertical_scale: float,
    *,
    name: str = "terrain",
    grid_shape: tuple[int, int] | None = None,
    xy_window: np.ndarray | None = None,
) -> dict[str, int]:
    """Add boxes and convex pieces with RPL's released exposed geometry."""
    scales = np.array([horizontal_scale, horizontal_scale, vertical_scale])
    grid = np.rint(vertices / scales).astype(np.int64)
    np.testing.assert_allclose(vertices, grid * scales, rtol=0, atol=1e-4)
    faces = grid[triangles]
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    upward = np.flatnonzero(normals[:, 2] > 0)
    downward = np.flatnonzero(normals[:, 2] < 0)
    floor = grid[:, 2].min() - 1.0 / vertical_scale
    body = spec.worldbody.add_body(name=name)
    window = xy_window / scales[:2] if xy_window is not None else None
    heightfields = 0
    if grid_shape is not None:
        heightfields, fields = _add_regular_heightfields(
            spec, body, name, grid, triangles, grid_shape, floor, scales, window
        )
        upward = upward[~np.isin(upward, list(fields))]
    regions = _split_overhangs(faces, normals, upward, downward)
    # Vertical faces are formed by the sides between adjacent solid pieces.
    cells, covered = _flat_cells(faces, upward, regions)
    regions.update(_merge_stretched_cells(faces, upward, regions, cells, covered))

    boxes = 0
    for start, end in flat_rectangles(cells):
        boxes += 1
        if not _overlaps_window(np.array(start[:2]), np.array(end[:2]), window):
            continue
        low = np.array([*start[:2], floor]) * scales
        high = np.array(end) * scales
        body.add_geom(
            name=f"{name}_box_{boxes - 1}",
            type=_BOX,
            size=(high - low) * 0.5,
            pos=(high + low) * 0.5,
            contype=0,
            conaffinity=1,
        )

    prisms = 0
    for face_id in upward:
        if face_id in covered:
            continue
        for outline, lower in regions.get(face_id, [(faces[face_id, :, :2], None)]):
            prisms += 1
            if window is not None and not _overlaps_window(
                outline.min(axis=0), outline.max(axis=0), window
            ):
                continue
            top = _height(faces[face_id], normals[face_id], outline)
            bottom = (
                np.full(len(outline), floor)
                if lower is None
                else _height(faces[lower], normals[lower], outline)
            )
            _add_prism(
                spec, body, f"{name}_prism_{prisms - 1}", outline, bottom, top, scales
            )
    result = {
        "boxes": boxes,
        "prisms": prisms,
        "heightfields": heightfields,
        "underside_faces": len(downward),
    }
    if xy_window is not None:
        result["active_colliders"] = len(body.geoms)
    return result
