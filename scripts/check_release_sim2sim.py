"""Scripted headless closed loop on the release MuJoCo scene and student."""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path

import mujoco
import numpy as np
import yaml

from release_onnx import StudentOnnx
from rpl_sim2sim.image_server import ImageServer, MujocoCamera

ASSETS = Path(__file__).resolve().parents[1] / "src/rpl_mjlab/assets"
RELEASE = ASSETS.parents[2].parent / "RPL/rpl_sim2sim"
STAND = np.array((-0.1, 0, 0, 0.3, -0.2, 0) * 2 + (0,) * 17)


def history_buffer(frames, width):
    return np.concatenate([np.zeros(width, dtype=np.float32)] * (frames.maxlen - len(frames)) + list(frames))


def scene_observation(data, action, velocity, depth, state_history, depth_history, tick):
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, data.qpos[3:7])
    gravity = -rotation.reshape(3, 3)[2]
    # Alphabetically sorted terms and scales from the released inference preset.
    state_history.append(np.concatenate((
        action, data.qvel[3:6] * 0.25, [0.0], [1.5], [velocity, 0.0], [float(velocity != 0)],
        [0.0] * 3, data.qpos[7:] - STAND, data.qvel[6:] * 0.05, gravity, STAND[15:],
    )).astype(np.float32))
    if tick % 5 == 0:
        depth_history.append(depth.reshape(-1))
    upper = history_buffer(state_history, 115)[None]
    lower = np.concatenate((upper[0], history_buffer(depth_history, 2592), [velocity, 0.0])).astype(np.float32)
    return lower[None], upper, gravity


def run(args, model_path):
    config = yaml.safe_load((RELEASE / "config/loco_manip_cam.yaml").read_text())
    xml = ASSETS / "sim2sim/scene_g1_29dof_terrains_freebase_real.xml"
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    model.opt.timestep = config["SIMULATE_DT"]
    substeps = round(config["VIEWER_DT"] / model.opt.timestep)
    assert (model.nq, model.nv, model.nu) == (36, 35, 35)
    motor_names = [model.joint(idx).name for idx in model.actuator_trnid[6:, 0]]
    assert motor_names == [model.joint(i).name for i in range(1, model.njnt)]
    data.qpos[1] = args.lane
    data.qpos[7:] = STAND
    mujoco.mj_forward(model, data)
    kp = np.asarray((100, 100, 100, 150, 40, 40) * 2 + (200, 40, 40) + (40,) * 14)
    kd = np.asarray((2, 2, 2, 4, 2, 2) * 2 + (5, 5, 5) + (1,) * 14)
    limit = np.asarray(config["ROBOT_CFG"]["motor_effort_limit_list"])
    np.testing.assert_array_equal(limit, model.actuator_ctrlrange[6:, 1])
    cam_cfg = config["ROBOT_CFG"]["cameras"]
    props = cam_cfg["props"]
    cameras = [
        MujocoCamera(model, data, model.camera(name).id, (props["height"], props["width"]))
        for name in cam_cfg["poses"]
    ]
    post = ImageServer.__new__(ImageServer)
    post.near_clip, post.far_clip = props["near_clip"], props["far_clip"]
    post.if_resize = props["if_resize"]
    post.expected_shape = (props["resized_height"], props["resized_width"])
    delayed = deque(maxlen=props["depth_delay"] + 1)
    state_history, depth_history = deque(maxlen=5), deque(maxlen=2)
    action = np.zeros(29, dtype=np.float32)
    depth = np.zeros((2, *post.expected_shape), dtype=np.float32)
    root_height = []
    depth_variation = []
    walk_start_x = None
    max_action = 0.0
    fall_step = None
    rows = []
    try:
        with StudentOnnx(model_path, args.onnx_python) as policy:
            for tick in range(args.steps):
                if tick % 5 == 0:
                    frame = np.stack([post._post_process_frame(cam.get_frame()) for cam in cameras])
                    frame = frame.astype(np.float32)
                    assert np.isfinite(frame).all() and frame.shape == depth.shape
                    depth_variation.append(float(frame.std()))
                    delayed.append(frame)
                    depth = delayed[0]
                velocity = 0.0 if tick < args.stand_steps else args.speed
                if tick == args.stand_steps:
                    walk_start_x = float(data.qpos[0])
                lower, upper, gravity = scene_observation(data, action, velocity, depth, state_history, depth_history, tick)
                action = np.clip(policy(lower, upper)[0], -100, 100)
                assert np.isfinite(action).all()
                max_action = max(max_action, float(np.abs(action).max()))
                target = STAND + 0.25 * action
                for _ in range(substeps):
                    torque = kp * (target - data.qpos[7:]) - kd * data.qvel[6:]
                    data.ctrl[6:] = np.clip(torque, -limit, limit)
                    mujoco.mj_step(model, data)
                assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
                root_height.append(float(data.qpos[2]))
                rows.append([float(data.time), *data.qpos[:3], float(gravity[2])])
                if data.qpos[2] < 0.30 or gravity[2] > -0.4:
                    fall_step = tick + 1
                    break
    finally:
        for cam in cameras:
            cam.release()
    assert min(depth_variation) > 0, "At least one depth frame was constant"
    return {
        "model": model_path.name, "scene": xml.name, "mujoco": mujoco.__version__,
        "requested_steps": args.steps, "completed_steps": len(root_height), "fall_step": fall_step,
        "camera_names": list(cam_cfg["poses"]), "depth_frames": len(depth_variation),
        "min_depth_frame_std": min(depth_variation), "min_root_z": min(root_height),
        "signed_walk_distance_m": None if walk_start_x is None else float((data.qpos[0] - walk_start_x) * np.sign(args.speed)),
        "max_abs_action": max_action, "trace_time_x_y_z_gravity_z": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Released or migrated student ONNX")
    parser.add_argument("--onnx-python", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--stand-steps", type=int, default=50)
    parser.add_argument("--speed", type=float, default=0.6)
    parser.add_argument("--lane", type=float, default=-2.0)
    args = parser.parse_args()
    if not 0 <= args.stand_steps < args.steps:
        parser.error("The stand interval must be shorter than the run")
    result = run(args, args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if not k.startswith("trace_")}, indent=2))
    if result["fall_step"] is not None:
        raise SystemExit(f"Policy fell at control step {result['fall_step']}")


if __name__ == "__main__":
    main()
