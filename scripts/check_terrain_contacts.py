"""Replay G1 foot contacts on the released and native RPL terrain fixtures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from check_g1_control import REFERENCE, STEPS, _action, _trace_frame, isaacgym_trace

PLACEMENTS = {
    "stone_support": ("stones", (4.0, 4.0, 0.8)),
    "stone_gap": ("stones", (2.0, 4.0, 0.8)),
    "stair_center": ("stairs", (4.0, 4.0, 0.8 - 2.685)),
    "stair_edge": ("stairs", (4.0, 2.0, 0.8 - 1.595)),
}
SLOPES = ("slope_up", "slope_down", "distill_slope")


def mjlab_trace(
    vertices, triangles, scales, position, device, num_envs, grid_shape, window_radius
):
    import mujoco
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.sensor import ContactMatch

    from rpl_mjlab.tasks.flat_control import foot_contact_forces, make_flat_env_cfg
    from rpl_mjlab.terrains.collision import add_terrain_colliders

    cfg = make_flat_env_cfg(num_envs=num_envs, randomize_delay=False)
    cfg.scene.terrain = None
    cfg.scene.entities["robot"].init_state.pos = position
    cfg.scene.sensors[0].secondary = ContactMatch(mode="body", pattern="terrain")
    cfg.terminations = {}
    free_before = None
    if device == "cuda:0":
        cfg.sim.broadphase = "sap_segmented"
        free_before, _ = torch.cuda.mem_get_info(device)
        torch.cuda.reset_peak_memory_stats(device)

    parts = {}
    center = np.asarray(position[:2])
    window = (
        np.stack((center - window_radius, center + window_radius))
        if window_radius is not None
        else None
    )

    def add_terrain(spec: mujoco.MjSpec):
        parts.update(
            add_terrain_colliders(
                spec,
                vertices,
                triangles,
                *scales[:2],
                grid_shape=grid_shape,
                xy_window=window,
            )
        )

    if grid_shape is not None:
        cfg.sim.nconmax = 128
        cfg.sim.nccdmax = 64
        cfg.sim.njmax = 512

    cfg.scene.spec_fn = add_terrain
    started = perf_counter()
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        compile_time = perf_counter() - started
        env.reset()
        robot = env.scene["robot"]
        control = env.action_manager.get_term("joint_control")
        frames = []
        extent = torch.zeros((), device=device)
        geom_ids = robot.indexing.geom_ids
        geom_rbound = torch.as_tensor(
            env.sim.mj_model.geom_rbound[geom_ids.cpu().numpy()], device=device
        )
        center_w = torch.as_tensor(center, device=device)
        for step in range(STEPS):
            actions = _action(step, control.standing_pos).expand(env.num_envs, -1)
            env.step(actions)
            if window_radius is not None:
                geom_xy = env.sim.data.geom_xpos[:, geom_ids, :2]
                extent = torch.maximum(
                    extent, ((geom_xy - center_w).abs() + geom_rbound[:, None]).max()
                )
            frames.append(
                _trace_frame(
                    robot.data.joint_pos[0],
                    robot.data.root_link_pos_w[0],
                    foot_contact_forces(env)[0],
                )
            )

        env.reset()
        actions = torch.zeros((num_envs, control.action_dim), device=device)
        overflow = torch.zeros(num_envs, device=device, dtype=torch.int32)
        if device == "cuda:0":
            torch.cuda.synchronize(device)
        started = perf_counter()
        for _ in range(STEPS):
            env.step(actions)
            overflow.bitwise_or_(env.sim.data.overflow)
        if device == "cuda:0":
            torch.cuda.synchronize(device)
        elapsed = perf_counter() - started
        assert torch.isfinite(env.sim.data.qpos).all()
        if window_radius is not None:
            assert extent.item() < window_radius, (
                "The G1 trace left the collision window"
            )
        return {
            "frames": frames,
            "build_s": compile_time,
            "parts": parts,
            "environments": num_envs,
            "physics_steps_per_s": num_envs * STEPS * cfg.decimation / elapsed,
            "overflow_masks": torch.unique(overflow).tolist(),
            "maximum_extent_from_window_center_m": extent.item()
            if window_radius is not None
            else None,
            "cuda_peak_torch_bytes": torch.cuda.max_memory_allocated(device)
            if device == "cuda:0"
            else None,
            "cuda_free_memory_change_bytes": free_before
            - torch.cuda.mem_get_info(device)[0]
            if free_before is not None
            else None,
        }
    finally:
        env.close()


def first_contacts(frames):
    return [
        next(
            (i for i, frame in enumerate(frames, 1) if frame["foot_contact"][foot]),
            None,
        )
        for foot in range(2)
    ]


def compare(reference, target):
    a = reference["frames"]
    b = target["frames"]
    position_difference = np.array([frame["root_pos"] for frame in a]) - np.array(
        [frame["root_pos"] for frame in b]
    )
    return {
        "first_contact_steps": {
            "isaacgym": first_contacts(a),
            "mjlab": first_contacts(b),
        },
        "maximum_root_position_difference_m": float(
            np.linalg.norm(position_difference, axis=1).max()
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("isaacgym", "mjlab"))
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda:0"))
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--case", action="append", choices=(*PLACEMENTS, *SLOPES))
    parser.add_argument("--window-radius", type=float)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    result = {}
    baseline = json.loads(args.compare.read_text()) if args.compare else None
    with np.load(args.fixture) as data:
        for name in args.case or PLACEMENTS:
            grid_shape = None
            if name in SLOPES:
                terrain = name
                raw = data[f"{terrain}_raw"]
                grid_shape = raw.shape
                horizontal, vertical, _ = data[f"{terrain}_scales"]
                x, y = (size // 2 for size in raw.shape)
                z = raw[x - 10 : x + 10, y - 10 : y + 10].max() * vertical
                position = (
                    float(x * horizontal),
                    float(y * horizontal),
                    float(0.8 + z),
                )
            else:
                terrain, position = PLACEMENTS[name]
            vertices = data[f"{terrain}_vertices"]
            triangles = data[f"{terrain}_triangles"]
            if args.backend == "isaacgym":
                config = json.loads(
                    (REFERENCE / "g1_29dof_rpl_expert_stones.json").read_text()
                )
                result[name] = isaacgym_trace(
                    config,
                    args.device,
                    triangle_mesh=(vertices, triangles),
                    position=position,
                )
            else:
                result[name] = mjlab_trace(
                    vertices,
                    triangles,
                    data[f"{terrain}_scales"],
                    position,
                    args.device,
                    args.num_envs,
                    grid_shape,
                    args.window_radius,
                )
            summary = {"first_contacts": first_contacts(result[name]["frames"])}
            if baseline is not None:
                result[name]["comparison"] = compare(baseline[name], result[name])
            summary.update(
                {
                    key: value
                    for key, value in result[name].items()
                    if key not in {"frames", "masses"}
                }
            )
            print(name, json.dumps(summary))
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
