"""Register the simplified terrain profiles for G1 control validation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch
from mjlab.tasks.registry import register_mjlab_task
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.terrain_generator import (
    SubTerrainCfg,
    TerrainGeneratorCfg,
    TerrainGeometry,
    TerrainOutput,
)

from rpl_mjlab.robots.g1.config import G1
from rpl_mjlab.tasks.flat_control import _root_qpos, make_flat_env_cfg
from rpl_mjlab.terrains.simplified import (
    PROFILE_COLUMNS,
    TILE_SIZE,
    TILE_SPACING,
    Profile,
    Route,
    build_simplified_tile,
)


@dataclass(kw_only=True)
class SimplifiedRplTileCfg(SubTerrainCfg):
    route: Route

    def function(self, difficulty, spec, rng):
        origin, geoms = build_simplified_tile(spec, self.route, difficulty, rng)
        return TerrainOutput(
            origin=origin, geometries=[TerrainGeometry(geom=geom) for geom in geoms]
        )


def make_simplified_terrain(
    profile: Profile = "mixed", *, rows: int = 10, seed: int = 1
):
    pitch = TILE_SIZE + TILE_SPACING
    columns = {
        f"{route}_{index}": SimplifiedRplTileCfg(route=route)
        for route, count in PROFILE_COLUMNS[profile]
        for index in range(count)
    }
    return TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            seed=seed,
            curriculum=True,
            size=(pitch, pitch),
            border_width=25.0,
            num_rows=rows,
            num_cols=len(columns),
            difficulty_range=(0, (rows - 1) / rows),
            sub_terrains=columns,
        ),
        max_init_terrain_level=2,
        textures=(),
        materials=(),
    )


def _heightfield(env):
    # MJLab evaluates observation terms during manager construction.
    if not hasattr(env, "rpl_heightfield"):
        from rpl_mjlab.terrains.heights import RplHeightfield

        env.rpl_heightfield = RplHeightfield.from_terrain(env.scene.terrain, env.device)
    return env.rpl_heightfield


def _height_measurements(env):
    offsets = getattr(env, "rpl_height_sample_offsets", None)
    return _heightfield(env).relative_scan(_root_qpos(env), offsets)


def _low_height(env, min_height):
    return _heightfield(env).base_clearance(_root_qpos(env), env.rpl_stone_mask) < min_height


def _assign_terrain_columns(env, _env_ids):
    terrain = env.scene.terrain
    num_cols = terrain.terrain_origins.shape[1]
    env_ids = torch.arange(env.num_envs, device=env.device)
    columns = (env_ids // max(env.num_envs // num_cols, 1)).clamp(max=num_cols - 1)
    terrain.terrain_types.copy_(columns)
    terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, columns])
    routes = terrain.cfg.terrain_generator.sub_terrains.values()
    stone_columns = torch.tensor(
        [tile.route == "stepping_stones_columns" for tile in routes], device=env.device
    )
    env.rpl_stone_mask = stone_columns[columns]


def _reset_spawn_state(env, env_ids):
    robot = env.scene["robot"]
    count = len(env_ids)
    joint_pos = robot.data.default_joint_pos[env_ids]
    joint_pos = joint_pos * (torch.rand_like(joint_pos) + 0.5)
    robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), env_ids=env_ids)

    root = robot.data.default_root_state[env_ids].clone()
    root[:, :3] += env.scene.env_origins[env_ids]
    offsets = (torch.rand(count, 2, device=env.device) - 0.5) * 1.5
    # The release redraws both axes for the narrow stone spawn region.
    stones = env.rpl_stone_mask[env_ids].nonzero(as_tuple=True)[0]
    if stones.numel() > 0:
        offsets[stones, 0] = (torch.rand(len(stones), device=env.device) - 0.5) * 1.5
        offsets[stones, 1] = (torch.rand(len(stones), device=env.device) - 0.5) * 0.5
    root[:, :2] += offsets
    root[:, 7:13] = torch.rand(count, 6, device=env.device) - 0.5
    robot.write_root_link_pose_to_sim(root[:, :7], env_ids=env_ids)
    robot.write_root_com_velocity_to_sim(root[:, 7:13], env_ids=env_ids)


def make_simplified_control_cfg(profile: Profile, *, play: bool = False):
    cfg = make_flat_env_cfg(randomize_delay=not play)
    cfg.scene.terrain = make_simplified_terrain(profile)
    cfg.scene.spec_fn = None
    cfg.scene.sensors[0].secondary = ContactMatch(mode="body", pattern="terrain")
    cfg.observations["perception_obs_wo_noise"] = ObservationGroupCfg(
        terms={"height_measurements": ObservationTermCfg(func=_height_measurements)}
    )
    cfg.terminations["low_height"] = TerminationTermCfg(
        func=_low_height, params={"min_height": G1["min_root_height_m"]}
    )
    cfg.events["terrain_columns"] = EventTermCfg(mode="startup", func=_assign_terrain_columns)
    if not play:
        cfg.events["spawn_state"] = EventTermCfg(mode="reset", func=_reset_spawn_state)
    # Sweep-and-prune sums candidate work across worlds before filtering
    # static terrain pairs. The dense atlases overflow that 32-bit sum.
    cfg.sim.broadphase = "sap_segmented" if profile == "slopes" else "nxn"
    return cfg


for profile in PROFILE_COLUMNS:
    register_mjlab_task(
        f"Mjlab-RPL-Control-Simplified-{profile.title()}-Unitree-G1",
        env_cfg=make_simplified_control_cfg(profile),
        play_env_cfg=make_simplified_control_cfg(profile, play=True),
        rl_cfg=RslRlOnPolicyRunnerCfg(
            obs_groups={"actor": ("actor",), "critic": ("actor",)},
            experiment_name=f"rpl_g1_simplified_{profile}_control",
            logger="tensorboard",
        ),
    )
