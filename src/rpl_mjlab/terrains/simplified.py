"""User-approved simplified RPL geometry with native MuJoCo colliders."""

from __future__ import annotations

from typing import Literal

import mujoco
import numpy as np

from rpl_mjlab.terrains.rectangles import flat_rectangles

Route = Literal[
    "stepping_stones_columns",
    "slopes",
    "slope_up",
    "slope_down",
    "stairs_up",
    "stairs_down",
]
Profile = Literal["mixed", "stones", "stairs", "slopes"]

TILE_SIZE = 8.0
TILE_SPACING = 1.0
PLATFORM_SIZE = 2.0
HORIZONTAL_SCALE = 0.05
VERTICAL_SCALE = 0.005
_COLORS = {
    "stone": (0.34, 0.53, 0.40, 1.0),
    "slope": (0.41, 0.52, 0.63, 1.0),
    "stair": (0.57, 0.49, 0.36, 1.0),
    "ground": (0.3, 0.32, 0.34, 1.0),
}
PROFILE_COLUMNS: dict[Profile, tuple[tuple[Route, int], ...]] = {
    "mixed": (
        ("stepping_stones_columns", 7),
        ("slopes", 3),
        ("stairs_up", 5),
        ("stairs_down", 5),
    ),
    "stones": (("stepping_stones_columns", 20),),
    "stairs": (("stairs_up", 10), ("stairs_down", 10)),
    "slopes": (("slope_up", 10), ("slope_down", 10)),
}


def _box(body, low_xy, high_xy, floor, top, color):
    low = np.array([*low_xy, floor])
    high = np.array([*high_xy, top])
    return body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(high - low) / 2,
        pos=(low + high) / 2,
        rgba=_COLORS[color],
        contype=0,
        conaffinity=1,
    )


def _stones(body, difficulty, rng):
    width = round(TILE_SIZE / HORIZONTAL_SCALE)
    stone = int((0.40 - 0.15 * difficulty) / HORIZONTAL_SCALE)
    gap_row = int((0.025 + 0.050 * difficulty) / HORIZONTAL_SCALE)
    gap_col = int((0.05 + 0.65 * difficulty) / HORIZONTAL_SCALE)
    floor = -int(rng.uniform(0.4, 2.5) / VERTICAL_SCALE) * VERTICAL_SCALE
    tops = np.zeros((width, width), dtype=bool)
    # The release lays out two rows and two columns with different pitches.
    y0 = (width - 2 * stone - gap_row) // 2
    x0 = (width - 2 * stone - gap_col) // 2
    for i in range(2):
        row = y0 + i * (stone + gap_row)
        col = x0 + i * (stone + gap_row)
        for start in range(0, width, stone + gap_col):
            tops[start : start + stone, row : row + stone] = True
            tops[col : col + stone, start : start + stone] = True
    half = round(PLATFORM_SIZE / HORIZONTAL_SCALE) // 2
    mid = width // 2
    tops[mid - half : mid + half, mid - half : mid + half] = True

    geometry = [
        _box(body, (0, 0), (TILE_SIZE, TILE_SIZE), floor - 0.25, floor, "ground")
    ]
    cells = [(int(x), int(y), 0) for x, y in np.argwhere(tops)]
    for lo, hi in flat_rectangles(cells):
        geometry.append(
            _box(
                body,
                np.array(lo[:2]) * HORIZONTAL_SCALE,
                np.array(hi[:2]) * HORIZONTAL_SCALE,
                floor,
                0.0,
                "stone",
            )
        )
    return geometry, 0.0


def _stairs(body, difficulty, rng, direction):
    step_width = int(rng.uniform(0.25, 0.30) / HORIZONTAL_SCALE) * HORIZONTAL_SCALE
    rise = int((0.01 + 0.25 * difficulty) / VERTICAL_SCALE) * VERTICAL_SCALE * direction
    count = int(np.ceil((TILE_SIZE - PLATFORM_SIZE) / (2 * step_width)))
    floor = min(0.0, rise * count) - 0.25
    geometry = []
    if rise > 0:
        # The raised center can use one solid layer per tread. The layers
        # fill the same volume as the rings and their full-depth supports.
        for i in range(count + 1):
            low = i * step_width
            high = TILE_SIZE - low
            bottom = floor if i == 0 else (i - 1) * rise
            geometry.append(_box(body, (low, low), (high, high), bottom, i * rise, "stair"))
        return geometry, count * rise

    for i in range(count):
        low = i * step_width
        high = TILE_SIZE - low
        a, b = low + step_width, high - step_width
        for start, end in (
            ((low, low), (a, high)),
            ((b, low), (high, high)),
            ((a, low), (b, a)),
            ((a, b), (b, high)),
        ):
            geometry.append(_box(body, start, end, floor, i * rise, "stair"))

    inset = count * step_width
    platform = rise * count
    geometry.append(
        _box(
            body,
            (inset, inset),
            (TILE_SIZE - inset, TILE_SIZE - inset),
            floor,
            platform,
            "stair",
        )
    )
    return geometry, platform


def _slope_face(spec, body, xy, mesh_index, platform, floor):
    top = np.column_stack((xy, [0, 0, platform, platform]))
    vertices = np.vstack((np.column_stack((xy, [floor] * 4)), top))
    # Outward normals for a closed convex wedge over the trapezoid footprint.
    faces = [
        (0, 2, 1),
        (0, 3, 2),
        (4, 5, 6),
        (4, 6, 7),
        (0, 1, 5),
        (0, 5, 4),
        (1, 2, 6),
        (1, 6, 5),
        (2, 3, 7),
        (2, 7, 6),
        (3, 0, 4),
        (3, 4, 7),
    ]
    name = f"simplified_slope_{mesh_index}"
    spec.add_mesh(
        name=name, uservert=vertices.ravel().tolist(), userface=np.ravel(faces).tolist()
    )
    return body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=name,
        rgba=_COLORS["slope"],
        contype=0,
        conaffinity=1,
    )


def _slopes(spec, body, difficulty, direction):
    center = TILE_SIZE / 2
    inset = (TILE_SIZE - PLATFORM_SIZE) / 2
    peak = int(direction * 0.75 * difficulty * center / VERTICAL_SCALE)
    platform = int(peak * (inset / center) ** 2) * VERTICAL_SCALE
    if platform == 0:
        return [_box(body, (0, 0), (TILE_SIZE, TILE_SIZE), -0.25, 0.0, "slope")], 0.0

    floor = min(platform, 0.0) - 0.25
    geometry = []
    xy = np.array([[0, 0], [TILE_SIZE, 0], [TILE_SIZE - inset, inset], [inset, inset]])
    first_mesh = len(spec.meshes)
    for face in range(4):
        geometry.append(_slope_face(spec, body, xy, first_mesh + face, platform, floor))
        xy = np.column_stack((TILE_SIZE - xy[:, 1], xy[:, 0]))
    geometry.append(
        _box(
            body,
            (inset, inset),
            (TILE_SIZE - inset, TILE_SIZE - inset),
            floor,
            platform,
            "slope",
        )
    )
    return geometry, platform


def build_simplified_tile(spec, route: Route, difficulty, rng):
    """Add an 8 m tile with flat surfaces and 1 m connectors."""
    body = spec.body("terrain")
    if route == "stepping_stones_columns":
        geometry, platform = _stones(body, difficulty, rng)
    elif route in {"stairs_up", "stairs_down"}:
        geometry, platform = _stairs(
            body, difficulty, rng, -1 if route == "stairs_up" else 1
        )
    else:
        # The release names directions for travel outward from the center.
        direction = (
            int(rng.choice((-1, 1)))
            if route == "slopes"
            else -1
            if route == "slope_up"
            else 1
        )
        geometry, platform = _slopes(spec, body, difficulty, direction)
    pitch = TILE_SIZE + TILE_SPACING
    geometry.extend(
        (
            _box(body, (TILE_SIZE, 0), (pitch, pitch), -0.25, 0.0, "ground"),
            _box(body, (0, TILE_SIZE), (TILE_SIZE, pitch), -0.25, 0.0, "ground"),
        )
    )
    center = TILE_SIZE / 2
    return np.array([center, center, platform]), geometry
