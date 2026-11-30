"""ACCAD joint references for RPL's upper-body command."""

from __future__ import annotations

import numpy as np
import torch

from rpl_mjlab.assets import ASSET_ROOT
from rpl_mjlab.robots.g1.config import G1, JOINT_NAMES

ACCAD_PATH = ASSET_ROOT / "motions/g1/falcon_accad_all"
MOTION_DURATION = 10.0
UPPER_BODY_NAMES = tuple(G1["upper_body_joint_names"])
_UPPER_INDICES = tuple(JOINT_NAMES.index(name) for name in UPPER_BODY_NAMES)


class AccadMotions:
    """One clip per world, with frame data stored once per selected clip."""

    def __init__(self, num_envs, device, *, evaluate=False, start_idx=0):
        paths = sorted(ACCAD_PATH.glob("*.npz"))
        self.num_clips = len(paths)
        if not self.num_clips:
            raise FileNotFoundError(f"No ACCAD motion clips in {ACCAD_PATH}")
        if evaluate:
            self.clip_ids = torch.arange(start_idx, start_idx + num_envs, device=device) % self.num_clips
        else:
            self.clip_ids = torch.randint(self.num_clips, (num_envs,), device=device)

        clip_ids, self.env_clip = self.clip_ids.cpu().unique(return_inverse=True)
        self.env_clip = self.env_clip.to(device)
        motion_pos, motion_vel, frames, frame_dt = [], [], [], []
        pos_indices = [7 + i for i in _UPPER_INDICES]
        vel_indices = [6 + i for i in _UPPER_INDICES]
        for clip_id in clip_ids.tolist():
            with np.load(paths[clip_id], allow_pickle=False) as clip:
                pos = clip["joint_pos"][:, pos_indices]
                vel = clip["joint_vel"][:, vel_indices]
            num_frames = len(pos)
            motion_pos.append(pos)
            motion_vel.append(vel)
            frames.append(num_frames)
            fps = max((num_frames - 1) / MOTION_DURATION, 1e-6)
            frame_dt.append(1.0 / fps)
        self.joint_pos = torch.tensor(np.concatenate(motion_pos), dtype=torch.float32, device=device)
        self.joint_vel = torch.tensor(np.concatenate(motion_vel), dtype=torch.float32, device=device)
        self.frames = torch.tensor(frames, device=device)
        self.first_frame = self.frames.cumsum(0) - self.frames
        self.frame_dt = torch.tensor(frame_dt, dtype=torch.float32, device=device)

    def sample(self, env_ids, time):
        """Interpolate the source joint positions and velocities at seconds `time`."""
        clips = self.env_clip[env_ids]
        last_frame = self.frames[clips] - 1
        frame = ((time / MOTION_DURATION).clamp(0, 1) * last_frame).long()
        dt = self.frame_dt[clips]
        blend = ((time - frame * dt) / dt).clamp(0, 1).unsqueeze(-1)
        first = self.first_frame[clips] + frame
        second = self.first_frame[clips] + torch.minimum(frame + 1, last_frame)
        position = (1.0 - blend) * self.joint_pos[first] + blend * self.joint_pos[second]
        velocity = (1.0 - blend) * self.joint_vel[first] + blend * self.joint_vel[second]
        return position, velocity


class UpperBodyMotion:
    """Episode-local ACCAD clock, fixed-pose sampling, and scaled arm targets."""

    def __init__(self, motions, initial_joint_pos, dt, *, evaluate=False, loop_motion=False):
        self.motions = motions
        self.initial_joint_pos = initial_joint_pos
        self.dt = dt
        self.evaluate = evaluate
        self.loop_motion = loop_motion
        device = initial_joint_pos.device
        num_envs = len(initial_joint_pos)
        self.start = torch.zeros(num_envs, device=device)
        self.fixed_pose = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.fixed_time = torch.zeros_like(self.start)
        self.reference = torch.zeros_like(initial_joint_pos)

    def reset(self, env_ids, scale):
        if not self.evaluate:
            self.start[env_ids] = torch.rand(len(env_ids), device=self.start.device) * MOTION_DURATION
        self.resample_fixed_pose(env_ids)

        # The released episode-length tracker clears the pending length before
        # command reset, so the physical reset samples at the clip start.
        position, velocity = self.motions.sample(env_ids, self.start[env_ids])
        if self.evaluate:
            return position, velocity
        return self._scale_position(env_ids, position, scale), velocity * scale

    def resample_fixed_pose(self, env_ids):
        if not self.evaluate and len(env_ids) > 0:
            device = self.start.device
            self.fixed_pose[env_ids] = torch.rand(len(env_ids), device=device) < 0.3
            self.fixed_time[env_ids] = torch.rand(len(env_ids), device=device) * MOTION_DURATION

    def update_reference(self, env_ids, episode_steps, scale):
        time = (episode_steps.float() + 1) * self.dt + self.start[env_ids]
        if self.loop_motion:
            period = 2.0 * MOTION_DURATION
            phase = torch.remainder(time, period)
            time = torch.where(phase <= MOTION_DURATION, phase, period - phase)
        time = torch.where(self.fixed_pose[env_ids], self.fixed_time[env_ids], time)
        position, _ = self.motions.sample(env_ids, time)
        self.reference[env_ids] = position if self.evaluate else self._scale_position(
            env_ids, position, scale
        )

    def ended(self, episode_steps):
        if self.loop_motion:
            return torch.zeros_like(episode_steps, dtype=torch.bool)
        return episode_steps.float() * self.dt + self.start > MOTION_DURATION

    def _scale_position(self, env_ids, position, scale):
        default = self.initial_joint_pos[env_ids]
        return default + (position - default) * scale
