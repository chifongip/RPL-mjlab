"""MJLab manager integration for the ACCAD upper-body command."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from rpl_mjlab.tasks.motion import AccadMotions, UpperBodyMotion, UPPER_BODY_NAMES

UPPER_BODY_COMMAND = "upper_body_ref_pose"


@dataclass(kw_only=True)
class UpperBodyMotionCfg(CommandTermCfg):
    resampling_time_range: tuple[float, float] = (10.0, 10.0)
    evaluate: bool = False
    initial_scale: float = 0.0
    loop_motion: bool = False

    def build(self, env):
        return UpperBodyMotionTerm(self, env)


class UpperBodyMotionTerm(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        ids, _ = self.robot.find_joints(UPPER_BODY_NAMES, preserve_order=True)
        self.joint_ids = torch.tensor(ids, device=self.device)
        self.env_ids = torch.arange(self.num_envs, device=self.device)
        self.interval = int(cfg.resampling_time_range[0] / env.step_dt)
        self.scale = torch.full((self.num_envs, 1), cfg.initial_scale, device=self.device)
        self.motion = UpperBodyMotion(
            AccadMotions(self.num_envs, self.device, evaluate=cfg.evaluate),
            self.robot.data.default_joint_pos[:, self.joint_ids],
            env.step_dt,
            evaluate=cfg.evaluate,
            loop_motion=cfg.loop_motion,
        )

    @property
    def command(self):
        return self.motion.reference

    def reset(self, env_ids):
        position, velocity = self.motion.reset(env_ids, self.scale[env_ids])
        self.robot.write_joint_state_to_sim(
            position, velocity, joint_ids=self.joint_ids, env_ids=env_ids
        )
        self._update_command_after_reset(env_ids)
        return {}

    def compute(self, dt, env_ids=None):
        # Use the released episode-counter cadence. Reset poses have already
        # been drawn by reset(), including in the native MJLab auto-reset path.
        ids = self.env_ids if env_ids is None else env_ids
        steps = self._env.episode_length_buf[ids]
        if not self.cfg.evaluate and self.interval > 0:
            resample = ids[(steps > 0) & (steps % self.interval == 0)]
            self._resample_command(resample)
        self._update_command(ids)

    def _update_command_after_reset(self, env_ids):
        self.motion.update_reference(
            env_ids, torch.zeros_like(env_ids), self.scale[env_ids]
        )

    def _update_command(self, env_ids):
        self.motion.update_reference(
            env_ids, self._env.episode_length_buf[env_ids], self.scale[env_ids]
        )

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids):
        self.motion.resample_fixed_pose(env_ids)


def ref_upper_dof_pos(env):
    return env.command_manager.get_command(UPPER_BODY_COMMAND)


def motion_ends(env):
    command = env.command_manager.get_term(UPPER_BODY_COMMAND)
    return command.motion.ended(env.episode_length_buf)
