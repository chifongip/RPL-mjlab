"""Quaternion and base-state helpers for the released reward equations."""

from __future__ import annotations

import torch
from mjlab.utils.lab_api import math


def quat_apply(quat, vec, w_last):
    if w_last:
        quat = quat[..., [3, 0, 1, 2]]
    return math.quat_apply(quat, vec)


def quat_rotate_inverse(quat, vec, w_last):
    if w_last:
        quat = quat[..., [3, 0, 1, 2]]
    return math.quat_apply_inverse(quat, vec)


def quat_rotate_batched(quat, vec):
    q = quat[:, None, :3]
    w = quat[:, None, 3:4]
    a = vec * (2.0 * w**2 - 1.0)
    b = torch.cross(q.expand_as(vec), vec, dim=-1) * w * 2.0
    c = q * (q * vec).sum(dim=-1, keepdim=True) * 2.0
    return a + b + c


def quat_from_euler_xyz(roll, pitch, yaw, w_last=True):
    quat = math.quat_from_euler_xyz(roll, pitch, yaw)
    return quat[..., [1, 2, 3, 0]] if w_last else quat


def wrap_to_pi(angles):
    remainder = torch.fmod(angles, 2.0 * torch.pi)
    return remainder - (2.0 * torch.pi) * (remainder > torch.pi)


def gravity_vector(env):
    return env.base_quat.new_tensor([0.0, 0.0, -1.0]).expand(env.num_envs, -1)


def base_forward_vector(env):
    return env.base_quat.new_tensor([1.0, 0.0, 0.0]).expand(env.num_envs, -1)


def get_base_lin_vel(env):
    return quat_rotate_inverse(env.base_quat, env.simulator.robot_root_states[:, 7:10], True)


def get_base_ang_vel(env):
    return quat_rotate_inverse(env.base_quat, env.simulator.robot_root_states[:, 10:13], True)


def get_projected_gravity(env):
    return quat_rotate_inverse(env.base_quat, gravity_vector(env), True)
