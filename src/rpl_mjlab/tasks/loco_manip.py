"""Prepare the Simplified RPL environment terms used by training."""

from __future__ import annotations

from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from rpl_mjlab.tasks.environment import RplEnvCfg
from rpl_mjlab.tasks.flat_control import _root_qpos
from rpl_mjlab.tasks.locomotion_command import LOCOMOTION_COMMAND, RplLocomotionCfg
from rpl_mjlab.tasks.motion import MOTION_DURATION
from rpl_mjlab.tasks.motion_command import (
    UPPER_BODY_COMMAND,
    UpperBodyMotionCfg,
    motion_ends,
)
from rpl_mjlab.tasks.observations import set_loco_manip_observations
from rpl_mjlab.tasks.randomization import set_rpl_randomization
from rpl_mjlab.tasks.rewards import set_rpl_rewards
from rpl_mjlab.tasks.simplified_control import make_simplified_control_cfg
from rpl_mjlab.terrains.simplified import TILE_SIZE, Profile


def _terrain_curriculum(env, env_ids):
    if env_ids.numel() == 0:
        return
    terrain = env.scene.terrain
    locomotion_term = env.command_manager.get_term(LOCOMOTION_COMMAND)
    displacement = _root_qpos(env)[env_ids, :2] - terrain.env_origins[env_ids, :2]
    distance = displacement.norm(dim=1)
    timed_out = env.termination_manager.time_outs[env_ids]
    if locomotion_term.cfg.mid_terrain_stop:
        expected_dist = locomotion_term.expected_walk_distance[env_ids]
        stop_steps = locomotion_term.mid_terrain_stop_steps[env_ids]
        fell = env.termination_manager.terminated[env_ids] & ~timed_out
        move_up = timed_out & (
            (distance > TILE_SIZE * 0.3125)
            | ((expected_dist > 1.5) & (distance > expected_dist * 0.65) & (stop_steps >= 50))
        )
        move_down = (
            ((expected_dist > 0.5) & (distance < expected_dist * 0.5))
            | (fell & (stop_steps > 0))
        ) & ~move_up
    else:
        locomotion = env.command_manager.get_command(LOCOMOTION_COMMAND)[env_ids, :2]
        motion = env.command_manager.get_term(UPPER_BODY_COMMAND).motion
        move_up = (distance > TILE_SIZE * 0.3125) & timed_out
        remaining_time = (MOTION_DURATION - motion.start[env_ids]).clamp_min(0.0)
        move_down = (distance < locomotion.norm(dim=1) * remaining_time * 0.5) & ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)
    return terrain.terrain_levels.float().mean()


def _command_scale_curriculum(env, env_ids, distill):
    if env_ids.numel() == 0:
        return
    locomotion = env.command_manager.get_term(LOCOMOTION_COMMAND)
    motion = env.command_manager.get_term(UPPER_BODY_COMMAND)
    steps = env.episode_length_buf[env_ids]
    longer = (steps > 210).float()
    shorter = (steps < 200).float()
    up = 0.05 if distill else 0.02
    height_down = 0.025 if distill else 0.02
    locomotion.height_scale[env_ids] = (
        locomotion.height_scale[env_ids] + up * longer - height_down * shorter
    ).clamp(0, 1)
    delta = ((longer - shorter) * up)[:, None]
    for scale in (locomotion.waist_scale, motion.scale, env.hand_forces.scale):
        scale[env_ids] = (scale[env_ids] + delta).clamp(0, 1)
    return {
        "command_height": locomotion.height_scale.mean(),
        "waist": locomotion.waist_scale.mean(),
        "upper_body": motion.scale.mean(),
        "hand_force": env.hand_forces.scale.mean(),
    }


def _episode_length_curriculum(env, env_ids, distill):
    average = getattr(env, "rpl_average_episode_length", 0.0)
    if env_ids.numel() > 0:
        if getattr(env, "rpl_suppress_episode_update", False):
            env.rpl_suppress_episode_update = False
        else:
            # Holosoma constructs the tracker from its empty term params.
            # The preset's manager-level value does not reach the tracker.
            horizon = max(1, int(1000 * env.num_envs / 4096))
            weight = min(len(env_ids) / horizon, 1.0)
            average = average * (1.0 - weight) + env.episode_length_buf[env_ids].float().mean() * weight
            env.rpl_average_episode_length = average
    if not distill:
        rng_scale = getattr(env, "rpl_domain_rand_scale", 0.1)
        # The average only changes on resets. The two scales update even
        # when Holosoma calls the reset curricula with no finished episodes.
        avg_steps = float(average)
        scale = 1.0 - 1e-5 if avg_steps < 40 else 1.0 + 1e-5 if avg_steps > 210 else 1.0
        env.rpl_domain_rand_scale = min(rng_scale * scale, 1.0)
        env.action_manager.get_term("joint_control").delay_scale = env.rpl_domain_rand_scale
        # The released curriculum owns its internal scale. Checkpoint loads and
        # rank synchronization only write the scale published on the environment.
        penalty_scale = getattr(env, "rpl_penalty_curriculum_scale", 0.1)
        env.rpl_penalty_curriculum_scale = min(penalty_scale * scale, 1.0)
        env.rpl_reward_penalty_scale = env.rpl_penalty_curriculum_scale
        for name, weight in env.cfg.penalty_reward_weights.items():
            env.reward_manager.get_term_cfg(name).weight = weight * env.rpl_reward_penalty_scale
    return average


def make_loco_manip_cfg(profile: Profile, *, distill: bool = False, mid_terrain_stop: bool = False):
    """Configure the migrated loco-manipulation terms for RplEnv validation."""
    cfg = RplEnvCfg(**vars(make_simplified_control_cfg(profile)))
    cfg.spatial_broadphase = True
    cfg.isaacgym_timeout_rounding = True
    cfg.hand_force_z_min = -100.0 if distill else -60.0
    # LeggedRobotLocoManipManager overrides BaseTask's reset and never advances
    # the keyed randomization episode counter.
    cfg.actions["joint_control"].increment_episode_count = False
    cfg.commands[LOCOMOTION_COMMAND] = RplLocomotionCfg(
        distill=distill,
        resampling_time_range=(4.0, 6.0) if mid_terrain_stop else (10.0, 10.0),
        mid_terrain_stop=mid_terrain_stop,
    )
    cfg.commands[UPPER_BODY_COMMAND] = UpperBodyMotionCfg(loop_motion=mid_terrain_stop)
    cfg.terminations["motion_end"] = TerminationTermCfg(func=motion_ends, time_out=True)
    set_loco_manip_observations(
        cfg, distill=distill, height_noise=0.1 if profile in ("stones", "slopes") else 0.0
    )
    cfg.curriculum["terrain"] = CurriculumTermCfg(func=_terrain_curriculum)
    cfg.curriculum["command_scale"] = CurriculumTermCfg(
        func=_command_scale_curriculum, params={"distill": distill}
    )
    cfg.curriculum["episode_length"] = CurriculumTermCfg(
        func=_episode_length_curriculum, params={"distill": distill}
    )
    set_rpl_randomization(cfg, profile, distill=distill)
    set_rpl_rewards(cfg, profile, distill=distill)
    return cfg
