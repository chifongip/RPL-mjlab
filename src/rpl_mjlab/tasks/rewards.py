"""Supply the released reward terms with MJLab state and route the two streams."""

from __future__ import annotations

import json
from functools import partial
from importlib.resources import files
from types import SimpleNamespace

import numpy as np
import torch
from mjlab.managers.reward_manager import RewardTermCfg
from scipy.ndimage import binary_dilation

from rpl_mjlab._vendor.rpl import locomotion_rewards, reward
from rpl_mjlab.robots.g1.config import G1, JOINT_NAMES
from rpl_mjlab.tasks.flat_control import _root_qpos, foot_contact_forces
from rpl_mjlab.tasks.locomotion_command import LOCOMOTION_COMMAND, NOMINAL_COMMAND_HEIGHT
from rpl_mjlab.tasks.motion_command import UPPER_BODY_COMMAND
from rpl_mjlab.tasks.simplified_control import _heightfield
from rpl_mjlab.terrains.rays import TerrainRays, set_terrain_geom_group
from rpl_mjlab.terrains.simplified import HORIZONTAL_SCALE, VERTICAL_SCALE

_PRESETS = json.loads(files("rpl_mjlab._vendor.rpl").joinpath("reward_presets.json").read_text())


def _edge_masks(samples):
    raw = samples.cpu().numpy()
    void = raw < -0.15 / VERTICAL_SCALE
    threshold = 0.75 * HORIZONTAL_SCALE / VERTICAL_SCALE
    masks = []
    for axis in (0, 1):
        step = np.diff(raw, axis=axis)
        move = np.zeros(raw.shape, dtype=np.int8).swapaxes(0, axis)
        step = step.swapaxes(0, axis)
        move[:-1] += step > threshold
        move[1:] -= step < -threshold
        edge = (move.swapaxes(0, axis) != 0) | void
        masks.append(torch.from_numpy(binary_dilation(edge, structure=np.ones((3, 3)))).to(samples.device))
    return masks


class _RewardTerrain:
    def __init__(self, env):
        self.env = env
        entity = env.scene.terrain
        self.terrain_levels = entity.terrain_levels
        self.max_terrain_level = entity.max_terrain_level
        routes = [tile.route for tile in entity.cfg.terrain_generator.sub_terrains.values()]
        self.terrain_type_names = list(dict.fromkeys(routes))
        self._route_ids = torch.tensor(
            [self.terrain_type_names.index(route) for route in routes], device=env.device
        )
        self.heightfield = _heightfield(env)
        self._height_samples = self.heightfield.samples
        self.terrain = SimpleNamespace(
            border_size=-self.heightfield.origin, horizontal_scale=HORIZONTAL_SCALE
        )
        self.x_edge_mask, self.y_edge_mask = _edge_masks(self._height_samples)
        self.has_edge_masks = True

    @property
    def terrain_type_idx(self):
        return self._route_ids[self.env.scene.terrain.terrain_types]

    @property
    def base_heights(self):
        return self.heightfield.base_clearance(self.root, self.env.rpl_stone_mask)

    @property
    def feet_heights(self):
        return self.heightfield.foot_clearance(self.feet, self.env.rpl_stone_mask)

    def height_measurements(self):
        return self.heightfield.scan(self.root, getattr(self.env, "rpl_height_sample_offsets", None))

    def _falcon_heightfield_heights(self, points, offsets):
        return self.heightfield.sample_points(points, offsets)


class RewardState:
    """Expose the pinned reward module's state contract for one MJLab control step."""

    def __init__(self, env):
        self.env = env
        self.num_envs, self.device, self.dt = env.num_envs, env.device, env.step_dt
        self.robot = env.scene["robot"]
        self.body_names = list(self.robot.body_names)
        control = env.action_manager.get_term("joint_control")
        self.joint_ids = control.joint_ids
        self.action_manager = env.action_manager
        self.command_manager = SimpleNamespace(commands=env.command_manager.get_command(LOCOMOTION_COMMAND))
        self.command_base_height_nominal = NOMINAL_COMMAND_HEIGHT
        self.ref_upper_dof_pos = env.command_manager.get_command(UPPER_BODY_COMMAND)
        self.robot_config = SimpleNamespace(
            **_PRESETS["robot"],
            dof_names=JOINT_NAMES,
            lower_dof_names=G1["lower_body_joint_names"],
            upper_dof_names=G1["upper_body_joint_names"],
        )
        self.upper_dof_indices = torch.tensor(
            [JOINT_NAMES.index(name) for name in self.robot_config.upper_dof_names], device=env.device
        )
        self.torso_index = self.body_names.index(self.robot_config.torso_name)
        self.feet_indices = torch.tensor(
            [i for i, body in enumerate(self.body_names) if self.robot_config.foot_body_name in body],
            device=env.device,
        )
        self.left_hand_link_index, self.right_hand_link_index = env.hand_forces.hand_ids
        self.foot_samples_local = torch.tensor(_PRESETS["foot_samples"], device=env.device)
        self.num_foot_samples = self.foot_samples_local.shape[1]
        if env.cfg.scene.spec_fn is set_terrain_geom_group:
            self._sole_rays = TerrainRays(env, self.num_foot_samples)
        self.dof_vel_limits, self.torque_limits = control.velocity_limits, control.effort_limits
        self.dof_pos_limits = self.robot.data.soft_joint_pos_limits[0, self.joint_ids]
        self.simulator = SimpleNamespace(
            find_rigid_body_indice=self.body_names.index,
            contact_forces=torch.zeros(env.num_envs, len(self.body_names), 3, device=env.device),
        )
        self.terrain = _RewardTerrain(env)
        self.terrain_manager = SimpleNamespace(get_state=lambda _: self.terrain)
        self.left_ee_apply_force = env.hand_forces.force_b[:, 0]
        self.right_ee_apply_force = env.hand_forces.force_b[:, 1]

    @property
    def episode_length_buf(self):
        return self.env.episode_length_buf

    def update(self):
        self.common_step_counter = self.env.common_step_counter
        self.reset_buf, self.time_out_buf = self.env.reset_buf, self.env.reset_time_outs
        body = self.robot.data
        sim = self.simulator
        self.terrain.root = _root_qpos(self.env)
        self.base_quat = self.terrain.root[:, [4, 5, 6, 3]]
        sim.robot_root_states = torch.cat(
            (self.terrain.root[:, :3], self.base_quat, body.root_com_lin_vel_w, body.root_link_ang_vel_w),
            dim=1,
        )
        self.default_dof_pos = body.default_joint_pos[:, self.joint_ids]
        sim.dof_pos, sim.dof_vel = body.joint_pos[:, self.joint_ids], body.joint_vel[:, self.joint_ids]
        sim._rigid_body_pos = body.body_link_pos_w
        sim._rigid_body_rot = body.body_link_quat_w[..., [1, 2, 3, 0]]
        sim._rigid_body_vel = body.body_com_lin_vel_w
        sim._rigid_body_ang_vel = body.body_link_ang_vel_w
        sim.contact_forces[:, self.feet_indices] = foot_contact_forces(self.env)
        self.terrain.feet = sim._rigid_body_pos[:, self.feet_indices]

    def _get_terrain_heights_at_points_world(self, points):
        return self._sole_rays.query(points)


def _evaluate(env, equation, **params):
    return equation(env.rpl_reward_state, **params)


def set_rpl_rewards(cfg, profile, *, distill=False):
    base = _PRESETS["base"]
    if distill:
        order = _PRESETS["distill_order"]
        overrides = _PRESETS["distill_patches"]
        cfg.scene.spec_fn = set_terrain_geom_group
    else:
        order = base["terms"]
        overrides = _PRESETS["profiles"].get(profile, {})
    cfg.reward_groups = {name: [] for name in base["multi_agent_body_keys"]}
    cfg.only_positive_reward = base["only_positive_rewards"]
    for name in order:
        spec = {**base["terms"].get(name, {}), **overrides.get(name, {})}
        module_path, symbol = spec["func"].split(":")
        module = reward if module_path.startswith("rpl_training.") else locomotion_rewards
        weight = spec["weight"]
        if not distill and "penalty_curriculum" in spec["tags"]:
            cfg.penalty_reward_weights[name] = weight
            weight *= 0.1
        cfg.rewards[name] = RewardTermCfg(
            func=partial(_evaluate, equation=getattr(module, symbol)),
            weight=weight,
            params=spec["params"],
        )
        group = spec["ma_reward_group"]
        for key in cfg.reward_groups:
            if key == group or group == "shared":
                cfg.reward_groups[key].append(name)
