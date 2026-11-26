"""Register the flat-ground G1 control task used for migration checks."""

from __future__ import annotations

import mujoco
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import time_out
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from rpl_mjlab.robots.g1.config import G1
from rpl_mjlab.robots.g1.model import make_g1_cfg
from rpl_mjlab.tasks.actions import RplJointControlCfg

TASK_ID = "Mjlab-RPL-Control-Flat-Unitree-G1"


def _ground_collision(spec: mujoco.MjSpec) -> None:
    plane = spec.geom("terrain")
    plane.contype = 0
    plane.conaffinity = 1
    plane.friction[0] = 1.0


def _joint_pos(env):
    action = env.action_manager.get_term("joint_control")
    return env.scene["robot"].data.joint_pos[:, action.joint_ids]


def foot_contact_forces(env):
    """Return the ground reaction on each foot in world coordinates."""
    return -env.scene["foot_contacts"].data.force


def _root_qpos(env):
    addresses = env.scene["robot"].indexing.free_joint_q_adr
    return env.sim.data.qpos[:, addresses]


def _tilted(env, threshold_xy):
    root = _root_qpos(env)
    gravity = root.new_tensor((0.0, 0.0, -1.0)).expand(env.num_envs, 3)
    projected_xy = quat_apply_inverse(root[:, 3:7], gravity)[:, :2]
    x, y = projected_xy.abs().unbind(dim=1)
    return (x > threshold_xy[0]) | (y > threshold_xy[1])


def _low_height(env, min_height):
    return _root_qpos(env)[:, 2] < min_height


def make_flat_env_cfg(*, num_envs: int = 1, randomize_delay: bool = True):
    """Use the released controller and nominal reset pose on a flat plane."""
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            num_envs=num_envs,
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={"robot": make_g1_cfg()},
            sensors=(
                ContactSensorCfg(
                    name="foot_contacts",
                    primary=ContactMatch(
                        mode="body",
                        pattern="^(left|right)_ankle_roll_link$",
                        entity="robot",
                    ),
                    secondary=ContactMatch(mode="geom", pattern="terrain"),
                    reduce="netforce",
                    history_length=3,
                ),
            ),
            spec_fn=_ground_collision,
        ),
        actions={
            "joint_control": RplJointControlCfg(
                entity_name="robot", randomize_delay=randomize_delay
            )
        },
        observations={
            "actor": ObservationGroupCfg(
                terms={"joint_pos": ObservationTermCfg(func=_joint_pos)}
            )
        },
        terminations={
            "gravity": TerminationTermCfg(
                func=_tilted,
                params={"threshold_xy": tuple(G1["gravity_tilt_threshold_xy"])},
            ),
            "low_height": TerminationTermCfg(
                func=_low_height, params={"min_height": G1["min_root_height_m"]}
            ),
            "timeout": TerminationTermCfg(func=time_out, time_out=True),
        },
        seed=1,
        episode_length_s=G1["episode_length_s"],
        decimation=G1["control_decimation"],
        sim=SimulationCfg(mujoco=MujocoCfg(timestep=G1["physics_dt_s"])),
    )


register_mjlab_task(
    TASK_ID,
    env_cfg=make_flat_env_cfg(),
    play_env_cfg=make_flat_env_cfg(randomize_delay=False),
    rl_cfg=RslRlOnPolicyRunnerCfg(
        obs_groups={"actor": ("actor",), "critic": ("actor",)},
        experiment_name="rpl_g1_control",
        logger="tensorboard",
    ),
)
