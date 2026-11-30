"""Run MJLab physics with the released IsaacGym task's control-step order."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.utils.spaces import Box, batch_space

from rpl_mjlab.tasks.hand_forces import HandForces
from rpl_mjlab.tasks.locomotion_command import LOCOMOTION_COMMAND
from rpl_mjlab.tasks.motion_command import UPPER_BODY_COMMAND
from rpl_mjlab.tasks.observation_history import HistoryCfg, ObservationHistory
from rpl_mjlab.tasks.reward_manager import RplRewardManager
from rpl_mjlab.terrains.broadphase import TerrainBroadphase


@dataclass(kw_only=True)
class RplEnvCfg(ManagerBasedRlEnvCfg):
    randomization_seed: int | None = None
    spatial_broadphase: bool = False
    depth_camera: dict | None = None
    isaacgym_timeout_rounding: bool = False
    observation_history: dict[str, HistoryCfg] = field(default_factory=dict)
    hand_force_z_min: float | None = None
    reward_groups: dict[str, list[str]] = field(default_factory=dict)
    penalty_reward_weights: dict[str, float] = field(default_factory=dict)
    only_positive_reward: bool = False


def _store_terminal_rows(store, observations, env_ids):
    for name, value in observations.items():
        if isinstance(value, dict):
            _store_terminal_rows(store.setdefault(name, {}), value, env_ids)
        else:
            if name not in store:
                store[name] = torch.zeros_like(value)
            store[name][env_ids] = value[env_ids]


def _clip_observation(value):
    if isinstance(value, dict):
        return {name: _clip_observation(term) for name, term in value.items()}
    if value.is_floating_point() and value.ndim == 2:
        return value.clamp(-100.0, 100.0)
    return value


class RplEnv(ManagerBasedRlEnv):
    """Advance commands and events before scoring, and capture terminal observations."""

    @property
    def max_episode_length(self) -> int:
        if self.cfg.isaacgym_timeout_rounding:
            # The source computes its episode ceiling from the float32 physics timestep.
            source_dt = float(np.float32(self.physics_dt)) * self.cfg.decimation
            return math.ceil(self.max_episode_length_s / source_dt)
        return super().max_episode_length

    def load_managers(self):
        self.depth_camera = None
        if self.cfg.depth_camera is not None:
            from rpl_mjlab.tasks.depth_camera import RplDepthCamera

            self.depth_camera = RplDepthCamera(self, self.cfg.depth_camera)
        self.hand_forces = (
            HandForces(self, self.cfg.hand_force_z_min)
            if self.cfg.hand_force_z_min is not None else None
        )
        if self.hand_forces is not None:
            self.rpl_hand_forces_b = self.hand_forces.force_b
        super().load_managers()
        if self.cfg.reward_groups:
            from rpl_mjlab.tasks.rewards import RewardState

            self.reward_manager = RplRewardManager(
                self.cfg.rewards, self, scale_by_dt=self.cfg.scale_rewards_by_dt
            )
            self.rpl_reward_state = RewardState(self)
            terms = self.reward_manager.active_terms
            self._reward_groups = {
                group: [terms.index(name) for name in names]
                for group, names in self.cfg.reward_groups.items()
            }
            terrain = self.rpl_reward_state.terrain
            self._max_terrain_levels = terrain.terrain_levels.clone()
            routes = terrain.terrain_type_idx
            self._terrain_route_rows = {
                terrain.terrain_type_names[index]: (routes == index).nonzero(as_tuple=True)[0]
                for index in routes.unique().tolist()
            }
        self.terrain_broadphase = TerrainBroadphase.install(self.sim) if self.cfg.spatial_broadphase else None

    def step(self, action):
        if not self.cfg.auto_reset and self._manual_reset_pending.any():
            raise RuntimeError("Reset finished worlds before stepping RplEnv again")

        self.extras["log"] = {}
        self.extras.pop("rpl_reward_episodes", None)
        self.action_manager.process_action(action.to(self.device))
        if self.hand_forces is not None:
            self.hand_forces.prepare()
        for substep in range(self.cfg.decimation):
            self._sim_step_counter += 1
            if self.hand_forces is not None:
                self.hand_forces.apply(refresh_kinematics=substep > 0)
            self.action_manager.apply_action()
            self.scene.write_data_to_sim()
            self.sim.step()
            self.scene.update(dt=self.physics_dt)
            self.metrics_manager.compute_substep()

        self.episode_length_buf += 1
        self.common_step_counter += 1
        # Native mj_step computed kinematics before integrating its last substep.
        self.sim.forward()
        if self.hand_forces is not None:
            self.hand_forces.refresh_points()
        self.command_manager.compute(dt=self.step_dt)
        for mode in ("step", "interval"):
            if mode in self.event_manager.available_modes:
                self.event_manager.apply(mode=mode, dt=self.step_dt)
        if self.hand_forces is not None:
            locomotion = self.command_manager.get_term(LOCOMOTION_COMMAND)
            force_interval = (
                int(round(10.0 / self.step_dt))
                if locomotion.cfg.mid_terrain_stop
                else locomotion.interval
            )
            if not locomotion.cfg.evaluate and force_interval > 0:
                resample = (self.episode_length_buf % force_interval == 0).nonzero(as_tuple=True)[0]
                self.hand_forces.resample(resample)

        self.reset_buf = self.termination_manager.compute()
        self.reset_terminated = self.termination_manager.terminated
        self.reset_time_outs = self.termination_manager.time_outs
        self.extras["time_outs"] = self.reset_time_outs.clone()
        if self.cfg.reward_groups:
            self.rpl_reward_state.update()
        self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
        if self.cfg.reward_groups:
            terms = self.reward_manager.term_rewards
            self.extras["rewards_ma"] = {
                group: terms[:, indices].sum(dim=1) for group, indices in self._reward_groups.items()
            }
            self.extras["to_log"] = self._training_metrics()
        if self.cfg.only_positive_reward:
            self.reward_buf = self.reward_buf.clamp_min(0.0)
        self.metrics_manager.compute()

        reset_ids = self.reset_buf.nonzero(as_tuple=True)[0]
        self.extras["reset_ids"] = reset_ids
        if self.cfg.auto_reset and len(reset_ids) > 0:
            self.recorder_manager.record_pre_reset(reset_ids)
            terminal = self.terminal_observations()
            _store_terminal_rows(
                self.extras.setdefault("final_observations", {}), terminal, reset_ids
            )
            self._reset_idx(reset_ids)
            self.scene.write_data_to_sim(env_ids=reset_ids)
            self._forward_after_reset()
            if self.hand_forces is not None:
                self.hand_forces.refresh_points()
        elif len(reset_ids) > 0:
            self._manual_reset_pending[reset_ids] = True
        else:
            # Holosoma invokes its reset curricula even for an empty batch.
            self.curriculum_manager.compute(env_ids=reset_ids)
        if self.cfg.reward_groups:
            if hasattr(self, "rpl_reward_penalty_scale"):
                self.extras["to_log"]["penalty_scale"] = self.rpl_reward_penalty_scale
            if hasattr(self, "rpl_domain_rand_scale"):
                self.extras["to_log"]["domain_rand_scale"] = self.rpl_domain_rand_scale

        self.sim.sense()
        if self.depth_camera is not None:
            self.depth_camera.step()
        self.obs_buf = self._live_observations()
        if self.cfg.auto_reset and len(reset_ids) > 0:
            self.recorder_manager.record_post_reset(reset_ids)
        self.recorder_manager.record_post_step()
        return (
            self.obs_buf,
            self.reward_buf,
            self.reset_terminated,
            self.reset_time_outs,
            self.extras,
        )

    def terminal_observations(self):
        """Sample instantaneous observations without updating the live buffers."""
        # compute() caches the previous step's output when update_history=False.
        raw = {
            name: self.observation_manager.compute_group(name, update_history=False)
            for name in self.observation_manager.active_terms
        }
        return self._stack_observations(raw, advance=False)

    def _forward_after_reset(self):
        if self.terrain_broadphase is None:
            self.sim.forward()
        else:
            self.terrain_broadphase.forward_after_reset()

    def reset(self, *, seed=None, env_ids=None, options=None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        if seed is not None:
            self.seed(seed)
        self._reset_state(env_ids)
        self.command_manager.compute(dt=0.0, env_ids=env_ids)
        self.sim.sense()
        self.obs_buf = self._live_observations(env_ids=env_ids)
        self.recorder_manager.record_post_reset(env_ids)
        return self.obs_buf, self.extras

    def reset_all(self):
        """Prime training with the released zero-action control step."""
        env_ids = torch.arange(self.num_envs, device=self.device)
        self.common_step_counter = 0
        self.episode_length_buf.zero_()
        self.termination_manager.terminated.zero_()
        self.termination_manager.time_outs.zero_()
        self.extras.clear()
        if self.hand_forces is not None:
            self.hand_forces.initialize_rollout()
        self._reset_state(env_ids)
        action = torch.zeros(
            self.num_envs, self.action_manager.total_action_dim, device=self.device
        )
        observations, _, _, _, _ = self.step(action)
        return observations

    def _reset_state(self, env_ids):
        self.extras["log"] = {}
        self._reset_idx(env_ids)
        self.scene.write_data_to_sim(env_ids=env_ids)
        self.sim.forward()
        if self.hand_forces is not None:
            # Warp's wrenches use a world-space lever arm on the first substep too.
            self.hand_forces.refresh_points()

    def get_observations(self):
        return self.obs_buf

    def _configure_gym_env_spaces(self):
        super()._configure_gym_env_spaces()
        self._rpl_history = {}
        for name, cfg in self.cfg.observation_history.items():
            group = self.single_observation_space.spaces[name]
            terms = {term: space.shape[0] for term, space in group.spaces.items()}
            self._rpl_history[name] = ObservationHistory(cfg, terms, self.num_envs, self.device)
            self.single_observation_space.spaces[name] = Box(
                shape=(sum(terms.values()) * cfg.length,), low=-100.0, high=100.0
            )
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)

    def _reset_idx(self, env_ids=None):
        for history in self._rpl_history.values():
            history.reset(env_ids)
        super()._reset_idx(env_ids)
        if self.cfg.reward_groups:
            self.extras["rpl_reward_episodes"] = self.reward_manager.completed_episodes
            rows = slice(None) if env_ids is None else env_ids
            levels = self.scene.terrain.terrain_levels[rows]
            self._max_terrain_levels[rows] = torch.maximum(self._max_terrain_levels[rows], levels)
        if self.hand_forces is not None:
            self.hand_forces.reset(env_ids)
        if self.depth_camera is not None:
            self.depth_camera.reset(env_ids)

    def _training_metrics(self):
        levels = self.scene.terrain.terrain_levels.float()
        highest = self._max_terrain_levels.float()
        locomotion = self.command_manager.get_term(LOCOMOTION_COMMAND)
        motion = self.command_manager.get_term(UPPER_BODY_COMMAND)
        control = self.action_manager.get_term("joint_control")
        metrics = {
            "average_episode_length": torch.as_tensor(
                getattr(self, "rpl_average_episode_length", 0.0), device=self.device
            ),
            "terrain_level": levels.mean(),
            "max_terrain_level": highest.mean(),
            "command_height_scale": locomotion.height_scale.mean(),
            "waist_command_scale": locomotion.waist_scale.mean(),
            "upper_body_motion_scale": motion.scale.mean(),
            "apply_force_scale": self.hand_forces.scale.mean(),
            "action_clip_frac": control.action_clip_fraction(),
        }
        if locomotion.cfg.mid_terrain_stop:
            metrics["mid_terrain_stop_frac"] = locomotion.in_mid_terrain_stop.float().mean()
        for name, ids in self._terrain_route_rows.items():
            metrics[f"terrain_level_{name}"] = levels[ids].mean()
            metrics[f"max_terrain_level_{name}"] = highest[ids].mean()
        return metrics

    def _live_observations(self, env_ids=None):
        raw = self.observation_manager.compute(update_history=True, env_ids=env_ids)
        groups = self._stack_observations(raw, advance=True, env_ids=env_ids)
        return {name: _clip_observation(value) for name, value in groups.items()}

    def _stack_observations(self, raw, *, advance, env_ids=None):
        return {
            name: self._rpl_history[name].compute(value, advance=advance, env_ids=env_ids)
            if name in self._rpl_history else value
            for name, value in raw.items()
        }
