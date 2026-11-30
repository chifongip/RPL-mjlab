"""Bridge the pinned PPO-MA learner and the RPL task in MJLab."""

from math import prod
from types import SimpleNamespace

import torch

from rpl_mjlab.learning.presets import JOINT_SYMMETRY
from rpl_mjlab.robots.g1.config import G1, JOINT_NAMES
from rpl_mjlab.tasks.environment import RplEnv
from rpl_mjlab.tasks.loco_manip import make_loco_manip_cfg
from rpl_mjlab.terrains.heights import SCAN_SHAPE


def make_expert_task_cfg(profile, num_envs, seed, rank=0, *, mid_terrain_stop=False):
    cfg = make_loco_manip_cfg(profile, mid_terrain_stop=mid_terrain_stop)
    cfg.scene.num_envs = num_envs
    cfg.seed = seed + rank
    cfg.randomization_seed = seed
    cfg.scene.terrain.terrain_generator.seed = seed + rank
    return cfg


class ExpertEnv:
    height_scan_shape = SCAN_SHAPE

    def __init__(self, task: RplEnv):
        self.task = task
        self.device = task.device
        self.num_envs = task.num_envs
        self.max_episode_length = task.max_episode_length
        lower = G1["lower_body_joint_names"]
        upper = G1["upper_body_joint_names"]
        if tuple(lower + upper) != JOINT_NAMES:
            raise ValueError("PPO-MA action order must match the G1 joint controller")
        self.robot_config = SimpleNamespace(
            dof_names=JOINT_NAMES, lower_dof_names=lower, upper_dof_names=upper,
            **JOINT_SYMMETRY,
        )
        self.upper_dof_indices = torch.arange(len(lower), len(JOINT_NAMES), device=self.device)

        manager = task.observation_manager
        self.observation_term_widths = {
            group: dict(zip(terms, map(prod, manager.group_obs_term_dim[group]), strict=True))
            for group, terms in manager.active_terms.items()
        }
        self.history_length = {
            group: task.cfg.observation_history[group].length
            if group in task.cfg.observation_history else 1
            for group in self.observation_term_widths
        }
        self.observation_dims = {
            group: prod(space.shape)
            for group, space in task.single_observation_space.spaces.items()
        }
        for group, widths in self.observation_term_widths.items():
            if sum(widths.values()) * self.history_length[group] != self.observation_dims[group]:
                raise ValueError(f"PPO-MA observation layout mismatch in {group}")

    @property
    def episode_length_buf(self):
        return self.task.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, lengths):
        self.task.episode_length_buf.copy_(lengths)

    def reset_all(self):
        return self.task.reset_all()

    def step(self, actor_state):
        observations, rewards, terminated, timeouts, extras = self.task.step(actor_state["actions"])
        return observations, rewards, terminated | timeouts, extras

    def get_checkpoint_state(self):
        state = {
            "average_episode_tracker": {
                "average_episode_length": self._episode_average().detach().cpu(),
                "suppress_next_update": getattr(self.task, "rpl_suppress_episode_update", False),
            },
        }
        if hasattr(self.task, "rpl_reward_penalty_scale"):
            state["reward_penalty_scale"] = float(self.task.rpl_reward_penalty_scale)
        return state

    def load_checkpoint_state(self, state):
        if "average_episode_tracker" in state:
            tracker = state["average_episode_tracker"]
            if "average_episode_length" in tracker:
                self.task.rpl_average_episode_length = torch.as_tensor(
                    tracker["average_episode_length"], device=self.device, dtype=torch.float
                )
            self.task.rpl_suppress_episode_update = True
        if "reward_penalty_scale" in state:
            self.task.rpl_reward_penalty_scale = float(state["reward_penalty_scale"])

    def synchronize_curriculum_state(self):
        average = self._episode_average().clone()
        penalty = average.new_tensor(self.task.rpl_reward_penalty_scale)
        torch.distributed.broadcast(average, src=0)
        torch.distributed.broadcast(penalty, src=0)
        self.task.rpl_average_episode_length = average
        self.task.rpl_reward_penalty_scale = float(penalty)

    def _episode_average(self):
        return torch.as_tensor(
            getattr(self.task, "rpl_average_episode_length", 0.0),
            device=self.device,
            dtype=torch.float,
        )
