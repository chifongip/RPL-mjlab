"""Capture released RPL configs and control outputs in the reference environment."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def revision(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture_joint_control(experiment) -> dict:
    from holosoma.managers.action.terms.joint_control import JointPositionActionTerm
    from holosoma.utils.safe_torch_import import torch
    from holosoma.utils.sampler import STAGE_RESET, STAGE_SETUP, TermSampler

    robot = experiment.robot
    sim = experiment.simulator.config.sim
    joints = robot.dof_names
    num_envs = 3
    standing = torch.tensor(
        [robot.init_state.default_joint_angles[name] for name in joints]
    )
    issued_torques = []
    simulator = SimpleNamespace(
        simulator_config=experiment.simulator.config,
        apply_torques_at_dof=lambda torques: issued_torques.append(torques.tolist()),
    )
    delay_params = experiment.randomization.setup_terms[
        "setup_action_delay_buffers"
    ].params
    delayed_joints = robot.upper_dof_names
    assert delay_params["enabled"] and delay_params["upper_body_ctrl_delay"]
    assert not delay_params["lower_body_ctrl_delay"]
    lag = torch.tensor([0, 1, 1])
    env = SimpleNamespace(
        num_envs=num_envs,
        num_dof=len(joints),
        device="cpu",
        robot_config=robot,
        dof_names=joints,
        default_dof_pos=standing,
        torque_limits=torch.tensor(robot.dof_effort_limit_list),
        simulator=simulator,
        log_dict={},
        _randomize_ctrl_delay=True,
        _ctrl_delay_step_range=delay_params["ctrl_delay_step_range"],
        _ctrl_delay_dof_names=delayed_joints,
        action_delay_idx=lag,
        _pending_torque_rfi=(False, 0.0),
    )
    (action_cfg,) = experiment.action.terms.values()
    term = JointPositionActionTerm(action_cfg, env)
    term.setup()

    seed = experiment.training.seed
    low, high = delay_params["ctrl_delay_step_range"]

    def sample_delay(term_name, stage, episodes, env_ids):
        sampler = TermSampler.bind(seed, term_name, stage, torch.tensor(episodes))
        return sampler.draw_int(low, high, env_ids=torch.tensor(env_ids)).tolist()

    delay_draws = {
        "setup": sample_delay(
            "setup_action_delay_buffers", STAGE_SETUP, [0, 0, 0], [0, 1, 2]
        ),
        "reset": sample_delay(
            "randomize_action_delay", STAGE_RESET, [1, 1, 1], [0, 1, 2]
        ),
        "partial_reset": sample_delay(
            "randomize_action_delay", STAGE_RESET, [1, 2, 1], [1]
        ),
    }

    joint_pattern = torch.linspace(-1, 1, len(joints))
    env_signs = torch.tensor([[1], [-1], [1]])
    decisions = []
    for step, action_scale in enumerate((120, -0.4, 0.7)):
        reset_ids = [1] if step == 2 else []
        if reset_ids:
            term.reset(torch.tensor(reset_ids))
        actions = action_scale * env_signs * joint_pattern
        term.process_actions(actions)
        substeps = []
        for substep in range(sim.control_decimation_steps):
            simulator.dof_pos = (
                standing + (0.01 * (substep + 1)) * env_signs * joint_pattern
            )
            simulator.dof_vel = (0.1 * (step + 1)) * env_signs * joint_pattern
            term.apply_actions()
            substeps.append(
                {
                    "joint_position_rad": simulator.dof_pos.tolist(),
                    "joint_velocity_rad_s": simulator.dof_vel.tolist(),
                    "torque_nm": issued_torques.pop(),
                }
            )
        decisions.append(
            {
                "reset_env_ids_before_action": reset_ids,
                "action": actions.tolist(),
                "clipped_action": term.processed_actions.tolist(),
                "delayed_action": term._actions_after_delay.tolist(),
                "physics_substeps": substeps,
            }
        )

    return {
        "joint_names": joints,
        "lower_body_joint_names": robot.lower_dof_names,
        "upper_body_joint_names": robot.upper_dof_names,
        "physics_dt_s": 1.0 / sim.fps,
        "control_decimation": sim.control_decimation_steps,
        "seed": seed,
        "delay_draws": delay_draws,
        "delay_control_steps": lag.tolist(),
        "delayed_joint_names": delayed_joints,
        "torque_randomization_enabled": False,
        "kp": term.p_gains.tolist(),
        "kd": term.d_gains.tolist(),
        "action_scale": term.action_scales.tolist(),
        "standing_joint_position_rad": standing.tolist(),
        "effort_limits_nm": env.torque_limits.tolist(),
        "decisions": decisions,
    }


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rpl", required=True, type=Path, help="pinned RPL checkout with its Holosoma submodule")
    parser.add_argument("--output", type=Path, default=project / "artifacts/reference")
    args = parser.parse_args()
    rpl = args.rpl.resolve()
    holosoma = rpl / "thirdparty/holosoma"
    holosoma_src = holosoma / "src/holosoma"
    if not (rpl / "rpl_training").is_dir() or not (holosoma_src / "holosoma").is_dir():
        parser.error(f"Expected RPL and its initialized Holosoma submodule at {rpl}")
    sys.path[:0] = [str(rpl), str(holosoma_src)]

    from rpl_training.config_values.registry import EXPERIMENTS

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name, config in EXPERIMENTS.items():
        write_json(output / f"{name}.json", config.to_serializable_dict())

    assets = holosoma_src / "holosoma/data/robots"
    robot = EXPERIMENTS["g1_29dof_rpl_distill"].robot
    asset_paths = [
        assets / robot.asset.urdf_file,
        assets / robot.asset.xml_file,
        *sorted((assets / "g1/meshes").glob("*.STL")),
        *sorted((rpl / "rpl_training/data").rglob("*.pt")),
        *sorted((rpl / "rpl_training/data/motions").rglob("*.npz")),
        *sorted((rpl / "rpl_sim2sim/models").glob("*.onnx")),
    ]
    write_json(
        output / "sources.json",
        {
            "rpl_revision": revision(rpl),
            "holosoma_revision": revision(holosoma),
            "asset_sha256": {
                str(path.relative_to(rpl)): sha256(path) for path in asset_paths
            },
        },
    )
    expert = EXPERIMENTS["g1_29dof_rpl_expert_stones"]
    joint_control = capture_joint_control(expert)
    write_json(output / "joint_control.json", joint_control)
    delay = expert.randomization.setup_terms["setup_action_delay_buffers"].params
    write_json(
        output / "g1_model.json",
        {
            "rpl_revision": revision(rpl),
            "holosoma_revision": revision(holosoma),
            "urdf_file": robot.asset.urdf_file,
            "urdf_sha256": sha256(assets / robot.asset.urdf_file),
            "body_names": robot.body_names,
            "root_position": robot.init_state.pos,
            "root_orientation_xyzw": robot.init_state.rot,
            "root_linear_velocity": robot.init_state.lin_vel,
            "root_angular_velocity": robot.init_state.ang_vel,
            "joint_armature": robot.dof_armature_list,
            "joint_velocity_limits": robot.dof_vel_limit_list,
            "joint_position_soft_limit_factor": robot.soft_dof_pos_limit,
            "action_clip": robot.control.action_clip_value,
            "delay_range": delay["ctrl_delay_step_range"],
            "episode_length_s": expert.robot.motion.standardize_motion_length_value,
            "gravity_tilt_threshold_xy": [
                expert.termination.terms["gravity"].params[f"threshold_{axis}"]
                for axis in ("x", "y")
            ],
            "min_root_height_m": expert.termination.terms["low_height"].params[
                "min_height"
            ],
            **{
                key: joint_control[key]
                for key in (
                    "joint_names",
                    "lower_body_joint_names",
                    "upper_body_joint_names",
                    "physics_dt_s",
                    "control_decimation",
                    "delayed_joint_names",
                    "kp",
                    "kd",
                    "action_scale",
                    "standing_joint_position_rad",
                    "effort_limits_nm",
                )
            },
        },
    )
    print(
        f"Saved reference configs, asset hashes, and joint control outputs to {output}"
    )


if __name__ == "__main__":
    main()
