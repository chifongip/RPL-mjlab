"""Source-ordered expert state and privileged observations."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.utils.noise.noise_cfg import NoiseCfg

from rpl_mjlab.tasks.locomotion_command import LOCOMOTION_COMMAND, NOMINAL_COMMAND_HEIGHT
from rpl_mjlab.tasks.motion_command import ref_upper_dof_pos
from rpl_mjlab.tasks.observation_history import HistoryCfg
from rpl_mjlab.tasks.simplified_control import _height_measurements


@dataclass
class _RplNoise(NoiseCfg):
    amplitude: float = 0.0

    def apply(self, data):
        return data + (torch.rand_like(data) * 2.0 - 1.0) * self.amplitude


def _root_velocity(env, *, angular):
    robot = env.scene["robot"].data
    return robot.root_link_ang_vel_b if angular else robot.root_com_lin_vel_b


def _projected_gravity(env):
    return env.scene["robot"].data.projected_gravity_b


def _command(env, *, start, end, offset=0.0):
    command = env.command_manager.get_command(LOCOMOTION_COMMAND)[:, start:end]
    return command + offset if offset else command


def _joint_state(env, *, velocity):
    robot = env.scene["robot"].data
    ids = env.action_manager.get_term("joint_control").joint_ids
    if velocity:
        return robot.joint_vel[:, ids]
    return (robot.joint_pos - robot.default_joint_pos)[:, ids]


def _actions(env):
    return env.action_manager.action


def _hand_forces(env):
    if hasattr(env, "rpl_hand_forces_b"):
        return env.rpl_hand_forces_b.flatten(1)
    return torch.zeros(env.num_envs, 6, device=env.device)


def terrain_routes(env):
    terrain = env.scene.terrain
    routes = [tile.route for tile in terrain.cfg.terrain_generator.sub_terrains.values()]
    ordered_routes = list(dict.fromkeys(routes))
    type_ids = torch.tensor([ordered_routes.index(route) for route in routes], device=env.device)
    return type_ids[terrain.terrain_types], ordered_routes


def _terrain_type_idx(env):
    route_ids, _ = terrain_routes(env)
    return route_ids[:, None].float()


def _term(func, *, scale=1.0, noise=0.0, **params):
    return ObservationTermCfg(
        func=func,
        scale=scale,
        noise=_RplNoise(amplitude=noise) if noise else None,
        params=params,
    )


def _state_terms(*, imu_noise, joint_noise):
    # Term evaluation order is observable through the seeded noise draws.
    # ObservationHistory separately applies the released alphabetical field order.
    return {
        "base_ang_vel": _term(_root_velocity, scale=0.25, noise=0.2 * imu_noise, angular=True),
        "projected_gravity": _term(_projected_gravity, noise=0.05 * imu_noise),
        "command_lin_vel": _term(_command, start=0, end=2),
        "command_ang_vel": _term(_command, start=2, end=3),
        "command_stand": _term(_command, start=4, end=5),
        "command_waist_dofs": _term(_command, start=5, end=8),
        "command_base_height": _term(_command, scale=2.0, start=8, end=9, offset=NOMINAL_COMMAND_HEIGHT),
        "ref_upper_dof_pos": _term(ref_upper_dof_pos),
        "dof_pos": _term(_joint_state, noise=0.01 * joint_noise, velocity=False),
        "dof_vel": _term(_joint_state, scale=0.05, noise=0.1 * joint_noise, velocity=True),
        "actions": _term(_actions),
    }


def set_loco_manip_observations(cfg, *, distill, height_noise):
    actor = _state_terms(imu_noise=0.0 if distill else 1.0, joint_noise=1.0)
    critic = {
        "base_lin_vel": _term(_root_velocity, angular=False, scale=2.0),
        **_state_terms(imu_noise=0.0 if distill else 0.1, joint_noise=0.1),
        "ee_apply_force": _term(_hand_forces, scale=0.1),
    }
    cfg.observations = {
        "actor_state_obs": ObservationGroupCfg(terms=actor, concatenate_terms=False, enable_corruption=True),
    }
    cfg.observation_history["actor_state_obs"] = HistoryCfg(length=5)
    if distill:
        cfg.observations["actor_teacher_state_obs"] = ObservationGroupCfg(
            terms=_state_terms(imu_noise=0.0, joint_noise=0.0), concatenate_terms=False,
        )
        cfg.observation_history["actor_teacher_state_obs"] = HistoryCfg(length=5)
    else:
        cfg.observations["perception_obs"] = ObservationGroupCfg(
            terms={"height_measurements": _term(_height_measurements, noise=height_noise)},
            enable_corruption=True,
        )
    cfg.observations["perception_obs_wo_noise"] = ObservationGroupCfg(
        terms={"height_measurements": _term(_height_measurements, noise=0.01 if distill else height_noise * 0.1)},
        enable_corruption=True,
    )
    if distill:
        cfg.observations["command_lin_vel_obs"] = ObservationGroupCfg(
            terms={"command_lin_vel": _term(_command, start=0, end=2)}
        )
        cfg.observations["terrain_idx_obs"] = ObservationGroupCfg(
            terms={"terrain_type_idx": _term(_terrain_type_idx)}
        )
    cfg.observations["critic_state_obs"] = ObservationGroupCfg(
        terms=critic, concatenate_terms=False, enable_corruption=True,
    )
    cfg.observation_history["critic_state_obs"] = HistoryCfg(length=1 if distill else 5)
