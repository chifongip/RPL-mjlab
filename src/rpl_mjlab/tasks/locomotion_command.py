"""Released RPL nine-component locomotion command for the terrain presets."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply

from rpl_mjlab.tasks.flat_control import _root_qpos

LOCOMOTION_COMMAND = "locomotion_command"
NOMINAL_COMMAND_HEIGHT = 0.75
_SLOPE_ROUTES = ("slopes", "slope_up", "slope_down")


@dataclass(kw_only=True)
class RplLocomotionCfg(CommandTermCfg):
    resampling_time_range: tuple[float, float] = (10.0, 10.0)
    distill: bool = False
    evaluate: bool = False
    fixed_forward_mps: float | None = None

    def build(self, env):
        return RplLocomotionCommand(self, env)


class RplLocomotionCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._commands = torch.zeros(self.num_envs, 9, device=self.device)
        self.env_ids = torch.arange(self.num_envs, device=self.device)
        self.walk = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.waist_scale = torch.full((self.num_envs, 1), 0.1, device=self.device)
        self.height_scale = torch.full((self.num_envs,), 0.1, device=self.device)
        self.interval = int(cfg.resampling_time_range[0] / env.step_dt)
        routes = tuple(
            tile.route for tile in env.scene.terrain.cfg.terrain_generator.sub_terrains.values()
        )
        slopes = ("slopes",) if cfg.distill else _SLOPE_ROUTES
        stairs = ("stairs_up", "stairs_down")
        stand = dict.fromkeys((*stairs, "stepping_stones_columns"), 0.2 if cfg.distill else 0.3)
        stand.update(dict.fromkeys(slopes, 0.4))
        self.stand_probability = torch.tensor(
            [stand.get(route, 0.3) for route in routes],
            device=self.device,
        )
        self.heading_allowed = torch.tensor(
            [route in (*slopes, *stairs) for route in routes], device=self.device
        )
        self.zero_fix_waist_probability = torch.tensor(
            [0.1 if cfg.distill else 0.25, 1.0, 0.25], device=self.device
        )
        self.forward = self._commands.new_tensor([1.0, 0.0, 0.0])

    @property
    def command(self):
        return self._commands

    def reset(self, env_ids):
        self._resample_command(env_ids)
        return {}

    def compute(self, dt, env_ids=None):
        # reset() already set yaw from the freshly written orientation.
        if env_ids is not None:
            return
        self._update_command(self.env_ids)
        if not self.cfg.evaluate and self.interval > 0:
            ids = self.env_ids[self._env.episode_length_buf % self.interval == 0]
            self._resample_command(ids)

    def _update_metrics(self):
        pass

    def _update_command(self, env_ids):
        if self.cfg.fixed_forward_mps is not None:
            return
        root_quat = _root_qpos(self._env)[env_ids, 3:7]
        forward = quat_apply(root_quat, self.forward.expand(len(env_ids), -1))
        heading = torch.atan2(forward[:, 1], forward[:, 0])
        # The source uses Tensor.__imod__, which keeps a signed remainder.
        # Negative errors below -pi stay negative and saturate the yaw command.
        error = torch.fmod(self.command[env_ids, 3] - heading, 2.0 * torch.pi)
        error = error - (2.0 * torch.pi) * (error > torch.pi)
        yaw = (0.5 * error).clamp(-1.0, 1.0)
        columns = self._env.scene.terrain.terrain_types[env_ids]
        active = self.walk[env_ids] & self.heading_allowed[columns]
        self.command[env_ids, 2] = torch.zeros_like(yaw) if self.cfg.evaluate else yaw * active

    def _resample_command(self, env_ids):
        count = len(env_ids)
        if count == 0:
            return
        if self.cfg.fixed_forward_mps is not None:
            speed = self.cfg.fixed_forward_mps
            self.command[env_ids] = 0
            self.command[env_ids, 0] = speed
            self.command[env_ids, 4] = float(speed != 0)
            self.walk[env_ids] = speed != 0
            return
        command = self.command[env_ids]
        command[:, 0] = self._uniform(-1.0, 1.0, count)
        command[:, 1] = self._uniform(-1.0, 1.0, count)
        command[:, 3] = self._uniform(-3.14, 3.14, count)
        command[:, :2] *= (command[:, :2].norm(dim=1) > 0.2)[:, None]

        columns = self._env.scene.terrain.terrain_types[env_ids]
        stand_probability = self.stand_probability[columns]
        first_walk = torch.rand(count, device=self.device) > stand_probability
        command[:, :3] *= first_walk[:, None]
        command[:, 1] = 0.0
        command[:, 3] *= self.heading_allowed[columns]

        walk = torch.rand(count, device=self.device) > stand_probability
        self.walk[env_ids] = walk
        command[:, :3] *= walk[:, None]
        command[:, 4] = walk.float()
        self.command[env_ids] = command
        self._update_command(env_ids)

        command[:, 5] = self._uniform(-1.0, 1.0, count)
        command[:, 6] = self._uniform(-0.0, 0.0, count)
        command[:, 7] = self._uniform(-0.5, 1.57, count)
        command[:, 5:8] *= self.waist_scale[env_ids]
        command[:, 5:8] *= (
            torch.rand(count, 3, device=self.device) > self.zero_fix_waist_probability
        )
        command[:, 8] = self._uniform(-0.3, 0.0, count) * self.height_scale[env_ids]
        command[:, 5:9] *= (~walk)[:, None]
        self.command[env_ids, 5:9] = command[:, 5:9]

    def _uniform(self, low, high, count):
        return (high - low) * torch.rand(count, 1, device=self.device).squeeze(1) + low
