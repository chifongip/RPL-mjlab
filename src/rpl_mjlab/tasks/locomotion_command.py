"""Released RPL nine-component locomotion command for the terrain presets."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply

from rpl_mjlab.tasks.flat_control import _root_qpos
from rpl_mjlab.terrains.simplified import PLATFORM_SIZE

LOCOMOTION_COMMAND = "locomotion_command"
NOMINAL_COMMAND_HEIGHT = 0.75
_SLOPE_ROUTES = ("slopes", "slope_up", "slope_down")


@dataclass(kw_only=True)
class RplLocomotionCfg(CommandTermCfg):
    resampling_time_range: tuple[float, float] = (10.0, 10.0)
    distill: bool = False
    evaluate: bool = False
    fixed_forward_mps: float | None = None
    mid_terrain_stop: bool = False
    plain_stance_prob: float = 0.5
    stop_schedule: tuple[float, float, float] | None = None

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
        self.resample_steps_min = int(round(cfg.resampling_time_range[0] / env.step_dt))
        self.resample_steps_max = int(round(cfg.resampling_time_range[1] / env.step_dt))
        if cfg.mid_terrain_stop:
            self.next_resample_step = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
            self.expected_walk_distance = torch.zeros(self.num_envs, device=self.device)
            self.mid_terrain_stop_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
            self.in_mid_terrain_stop = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        if cfg.stop_schedule is not None:
            walk_s, stop_s, resume_s = cfg.stop_schedule
            self._schedule_walk_steps = int(round(walk_s / env.step_dt))
            self._schedule_stop_end = self._schedule_walk_steps + int(round(stop_s / env.step_dt))
            self._schedule_cycle = self._schedule_stop_end + int(round(resume_s / env.step_dt))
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
        if self.cfg.mid_terrain_stop and len(env_ids) > 0:
            self.expected_walk_distance[env_ids] = 0.0
            self.mid_terrain_stop_steps[env_ids] = 0
            self.in_mid_terrain_stop[env_ids] = False
            self._schedule_next_resample(env_ids, base_step=0)
        self._resample_command(env_ids)
        return {}

    def compute(self, dt, env_ids=None):
        # reset() already set yaw from the freshly written orientation.
        if env_ids is not None:
            return
        if self.cfg.stop_schedule is not None:
            self._apply_stop_schedule(self.env_ids, self._env.episode_length_buf)
            return
        if self.cfg.mid_terrain_stop:
            self.expected_walk_distance += self._commands[:, :2].norm(dim=1) * dt
            origins = self._env.scene.terrain.env_origins[:, :2]
            rel_xy = (_root_qpos(self._env)[:, :2] - origins).abs()
            off_platform = (rel_xy[:, 0] > PLATFORM_SIZE * 0.5) | (rel_xy[:, 1] > PLATFORM_SIZE * 0.5)
            self.in_mid_terrain_stop = (~self.walk) & off_platform
            self.mid_terrain_stop_steps += self.in_mid_terrain_stop.long()
        self._update_command(self.env_ids)
        if not self.cfg.evaluate:
            if self.cfg.mid_terrain_stop:
                ids = self.env_ids[self._env.episode_length_buf >= self.next_resample_step]
                if len(ids) > 0:
                    self._resample_command(ids)
                    self._schedule_next_resample(ids, self._env.episode_length_buf[ids])
            elif self.interval > 0:
                ids = self.env_ids[self._env.episode_length_buf % self.interval == 0]
                self._resample_command(ids)

    def _schedule_next_resample(self, env_ids, base_step):
        count = len(env_ids)
        if count == 0:
            return
        low = max(self.resample_steps_min, 1)
        high = max(self.resample_steps_max, low)
        if high > low:
            delta = torch.randint(low, high + 1, (count,), device=self.device)
        else:
            delta = torch.full((count,), low, device=self.device, dtype=torch.long)
        self.next_resample_step[env_ids] = base_step + delta

    def _apply_stop_schedule(self, env_ids, steps):
        count = len(env_ids)
        if count == 0:
            return
        speed = 0.6 if self.cfg.fixed_forward_mps is None else self.cfg.fixed_forward_mps
        phase = steps % self._schedule_cycle if self._schedule_cycle > 0 else steps
        in_stop = (phase >= self._schedule_walk_steps) & (phase < self._schedule_stop_end)
        walking = (~in_stop) & (speed != 0)
        self.command[env_ids] = 0.0
        self.command[env_ids, 0] = torch.where(walking, float(speed), 0.0)
        self.command[env_ids, 4] = walking.float()
        self.walk[env_ids] = walking

    def _update_metrics(self):
        pass

    def _update_command(self, env_ids):
        if self.cfg.fixed_forward_mps is not None or self.cfg.stop_schedule is not None:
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
        if self.cfg.stop_schedule is not None:
            self._apply_stop_schedule(env_ids, torch.zeros(count, device=self.device, dtype=torch.long))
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
        if self.cfg.mid_terrain_stop and self.cfg.plain_stance_prob > 0.0:
            plain_stance = (~walk) & (
                torch.rand(count, device=self.device) < self.cfg.plain_stance_prob
            )
            command[:, 5:9] *= (~plain_stance)[:, None]
        self.command[env_ids, 5:9] = command[:, 5:9]

    def _uniform(self, low, high, count):
        return (high - low) * torch.rand(count, 1, device=self.device).squeeze(1) + low
