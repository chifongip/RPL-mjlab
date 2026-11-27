"""Policy-rate action delay and physics-rate torque control for the RPL G1."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.action_manager import ActionTerm

from rpl_mjlab._vendor.holosoma.sampler import STAGE_RESET, STAGE_SETUP, TermSampler
from rpl_mjlab.robots.g1.config import G1, JOINT_NAMES

if TYPE_CHECKING:
    from rpl_mjlab.tasks.actions import RplJointControlCfg


class RplJointControl(ActionTerm):
    def __init__(self, cfg: RplJointControlCfg, env):
        super().__init__(cfg, env)
        ids, names = self._entity.find_joints(JOINT_NAMES, preserve_order=True)
        if tuple(names) != JOINT_NAMES:
            raise ValueError("The RPL control term requires all 29 policy joints")
        self.joint_ids = torch.tensor(ids, device=self.device)
        self._raw_actions = torch.zeros(
            self.num_envs, len(JOINT_NAMES), device=self.device
        )
        self.clipped_actions = torch.zeros_like(self._raw_actions)
        self.delayed_actions = torch.zeros_like(self._raw_actions)
        self.torques = torch.zeros_like(self._raw_actions)
        self._prev_dof_vel = torch.zeros_like(self._raw_actions)
        self.kp = torch.tensor(G1["kp"], device=self.device)
        self.kd = torch.tensor(G1["kd"], device=self.device)
        self.scale = torch.tensor(G1["action_scale"], device=self.device)
        self.effort_limits = torch.tensor(G1["effort_limits_nm"], device=self.device)
        self.velocity_limits = torch.tensor(
            G1["joint_velocity_limits"], device=self.device
        )
        self.standing_pos = torch.tensor(
            G1["standing_joint_position_rad"], device=self.device
        )

        self._delay_mask = torch.tensor(
            [name in G1["delayed_joint_names"] for name in JOINT_NAMES],
            device=self.device,
        )
        self._action_queue = torch.zeros(
            self.num_envs,
            G1["delay_range"][1] + 1,
            len(JOINT_NAMES),
            device=self.device,
        )
        self.delay_steps = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._env_ids_cpu = torch.arange(self.num_envs, device="cpu")
        self._env_ids_device = self._env_ids_cpu.to(self.device)
        self._episode_count = torch.zeros_like(self._env_ids_cpu)
        self._seed = getattr(env.cfg, "randomization_seed", None)
        if self._seed is None:
            self._seed = env.cfg.seed if env.cfg.seed is not None else torch.initial_seed()
        self.delay_scale = 1.0
        if cfg.randomize_delay:
            self._draw_delay(
                self._env_ids_cpu, STAGE_SETUP, "setup_action_delay_buffers", 1.0
            )

    def _draw_delay(self, env_ids, stage, term, scale):
        sampler = TermSampler.bind(self._seed, term, stage, self._episode_count)
        low, high = (int(bound * scale) for bound in G1["delay_range"])
        self.delay_steps[env_ids.to(self.device)] = sampler.draw_int(
            low, high, env_ids=env_ids
        ).to(self.device)

    @property
    def action_dim(self) -> int:
        return len(JOINT_NAMES)

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions.copy_(actions)
        clip = G1["action_clip"]
        self.clipped_actions.copy_(actions.clamp(-clip, clip))
        if self.cfg.randomize_delay:
            self._action_queue[:, 1:] = self._action_queue[:, :-1].clone()
            self._action_queue[:, 0] = self.clipped_actions
            delayed = self._action_queue[self._env_ids_device, self.delay_steps]
            self.delayed_actions.copy_(
                torch.where(self._delay_mask, delayed, self.clipped_actions)
            )
        else:
            self.delayed_actions.copy_(self.clipped_actions)

    def apply_actions(self) -> None:
        joint_pos = self._entity.data.joint_pos[:, self.joint_ids]
        joint_vel = self._entity.data.joint_vel[:, self.joint_ids]
        torques = self.kp * (
            self.delayed_actions * self.scale + self.standing_pos - joint_pos
        )
        torques -= self.kd * joint_vel
        self.torques.copy_(torques.clamp(-self.effort_limits, self.effort_limits))
        self._entity.set_joint_effort_target(self.torques, joint_ids=self.joint_ids)
        self._prev_dof_vel.copy_(joint_vel)

    def get_prev_dof_vel(self):
        return self._prev_dof_vel

    def action_clip_fraction(self):
        return (self.clipped_actions.abs() == G1["action_clip"]).float().mean()

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        for buffer in (
            self._raw_actions,
            self.clipped_actions,
            self.delayed_actions,
            self.torques,
            self._prev_dof_vel,
            self._action_queue,
        ):
            buffer[env_ids] = 0
        if self.cfg.randomize_delay:
            ids_cpu = (
                self._env_ids_cpu[env_ids]
                if isinstance(env_ids, slice)
                else env_ids.cpu()
            )
            if self.cfg.increment_episode_count:
                self._episode_count[ids_cpu] += 1
            self._draw_delay(
                ids_cpu, STAGE_RESET, "randomize_action_delay", self.delay_scale
            )
