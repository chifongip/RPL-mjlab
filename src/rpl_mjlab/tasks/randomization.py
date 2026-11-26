"""Released randomization terms backed by MJLab model and state writes."""

from __future__ import annotations

from functools import partial

import torch
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields

from rpl_mjlab._vendor.holosoma.sampler import (
    STAGE_RESET,
    STAGE_SETUP,
    DistributionSpec,
    TermSampler,
    quantiles,
)
from rpl_mjlab.robots.g1.config import G1, JOINT_NAMES
from rpl_mjlab.robots.g1.model import build_g1_spec

_FRICTION_BOUNDS = {
    "mixed": (0.25, 1.25),
    "stones": (-0.6, 1.0),
    "stairs": (-0.6, 1.0),
    "slopes": (-0.1, 1.0),
}
_FRICTION_TERM = "randomize_friction_startup"
_MASS_TERM = "mass_randomizer"
_COM_TERM = "randomize_base_com_startup"
_DOF_STATE_TERM = "randomize_dof_state"
_SCAN_OFFSET_TERM = "height_measurements_xy_offset"
_MASS_BODIES = (
    "pelvis",
    "left_hip_yaw_link", "left_hip_roll_link", "left_hip_pitch_link", "left_knee_link",
    "right_hip_yaw_link", "right_hip_roll_link", "right_hip_pitch_link", "right_knee_link",
)


def _sampler(env, term, stage):
    seed = env.cfg.randomization_seed
    if seed is None:
        seed = env.cfg.seed if env.cfg.seed is not None else torch.initial_seed()
    counts = torch.zeros(env.num_envs, dtype=torch.long)
    return TermSampler.bind(seed, term, stage, counts)


@requires_model_fields("geom_friction")
def _startup_friction(env, _env_ids, bounds):
    world_ids = torch.arange(env.num_envs, device="cpu")
    sampler = _sampler(env, _FRICTION_TERM, STAGE_SETUP)
    bucket_count = 64
    values = quantiles(DistributionSpec.parse(bounds), bucket_count, "cpu")
    shuffled = values[sampler.permute(bucket_count, (0,))]
    bucket_ids = sampler.draw_int(0, bucket_count - 1, env_ids=world_ids, coords=(1,))
    env.rpl_friction_samples = shuffled[bucket_ids].to(env.device)

    # PhysX uses the arithmetic mean with the terrain's coefficient of 1.
    # Higher-priority robot collision geoms supply that effective coefficient
    # to MuJoCo without explicit pairs for every geom in the atlas.
    coefficient = (env.rpl_friction_samples + 1.0) * 0.5
    robot_geom_ids = env.scene["robot"].indexing.geom_ids
    env.sim.model.geom_friction[:, robot_geom_ids, 0] = coefficient[:, None]


@requires_model_fields("body_mass", "body_inertia")
def _startup_mass(env, _env_ids):
    robot = env.scene["robot"]
    local_ids, _ = robot.find_bodies(_MASS_BODIES, preserve_order=True)
    target = robot.indexing.body_ids[local_ids]
    source = torch.tensor([G1["body_names"].index(name) for name in _MASS_BODIES])[None, :]
    world_ids = torch.arange(env.num_envs)
    sampler = _sampler(env, _MASS_TERM, STAGE_SETUP)
    gain = sampler.draw((0.9, 1.2), env_ids=world_ids, coords=(0, source), device=env.device)
    delta = sampler.draw((-1.0, 3.0), env_ids=world_ids, coords=(1,), device=env.device)
    default_mass = env.sim.get_default_field("body_mass")[target]
    mass = default_mass[None, :] * gain
    mass[:, 0] += delta  # pelvis
    env.sim.model.body_mass[:, target] = mass
    ratio = (mass / default_mass[None, :]).unsqueeze(-1)
    env.sim.model.body_inertia[:, target] = env.sim.get_default_field("body_inertia")[target] * ratio


@requires_model_fields("body_ipos")
def _startup_torso_com(env, _env_ids):
    robot = env.scene["robot"]
    torso, _ = robot.find_bodies("torso_link")
    body_id = robot.indexing.body_ids[torso[0]]
    world_ids = torch.arange(env.num_envs)
    sampler = _sampler(env, _COM_TERM, STAGE_SETUP)
    bounds = ((-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05))
    com_bias = torch.stack([
        sampler.draw(bound, env_ids=world_ids, coords=(axis,), device=env.device)
        for axis, bound in enumerate(bounds)
    ], dim=1)
    env.sim.model.body_ipos[:, body_id] = env.sim.get_default_field("body_ipos")[body_id] + com_bias


def _reset_joint_state(env, env_ids):
    robot = env.scene["robot"]
    joint_ids = env.action_manager.get_term("joint_control").joint_ids
    source_ids = torch.arange(len(JOINT_NAMES))[None, :]
    sampler = _sampler(env, _DOF_STATE_TERM, STAGE_RESET)
    multiplier = sampler.draw((0.5, 1.5), env_ids=env_ids, coords=(0, source_ids), device=env.device)
    initial = robot.data.default_joint_pos[env_ids[:, None], joint_ids]
    robot.write_joint_state_to_sim(
        initial * multiplier, torch.zeros_like(initial), joint_ids=joint_ids, env_ids=env_ids
    )


def _startup_height_offset(env, _env_ids):
    ids = torch.arange(env.num_envs)
    sampler = _sampler(env, _SCAN_OFFSET_TERM, STAGE_SETUP)
    env.rpl_height_sample_offsets = sampler.draw_int(0, 1, env_ids=ids).to(env.device)


def _reset_height_offset(env, env_ids):
    high = int(env.rpl_domain_rand_scale)
    if high == 0:
        env.rpl_height_sample_offsets[env_ids] = 0
    else:
        sampler = _sampler(env, _SCAN_OFFSET_TERM, STAGE_RESET)
        env.rpl_height_sample_offsets[env_ids] = sampler.draw_int(0, high, env_ids=env_ids).to(env.device)


def set_rpl_randomization(cfg, profile, *, distill):
    bounds = (-0.1, 1.0) if distill else _FRICTION_BOUNDS[profile]
    cfg.scene.entities["robot"].spec_fn = partial(build_g1_spec, contact_priority=1)
    cfg.events[_FRICTION_TERM] = EventTermCfg(
        mode="startup", func=_startup_friction, params={"bounds": bounds}
    )
    cfg.events[_MASS_TERM] = EventTermCfg(mode="startup", func=_startup_mass)
    if distill or profile != "mixed":
        cfg.events[_COM_TERM] = EventTermCfg(mode="startup", func=_startup_torso_com)
    cfg.events[_DOF_STATE_TERM] = EventTermCfg(mode="reset", func=_reset_joint_state)
    if profile == "stairs" and not distill:
        cfg.events["height_offset_startup"] = EventTermCfg(mode="startup", func=_startup_height_offset)
        cfg.events["height_offset_reset"] = EventTermCfg(mode="reset", func=_reset_height_offset)
