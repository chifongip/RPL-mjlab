"""Selected locomotion reward functions from Holosoma 91647eed.

Licensed under Apache-2.0. See the Holosoma license in this package.
"""

from __future__ import annotations

import torch

from .kinematics import (
    base_forward_vector,
    get_base_ang_vel,
    get_projected_gravity,
    quat_apply,
    quat_rotate_batched,
)

def termination(env: LeggedRobotLocomotionManager) -> torch.Tensor:
    """Terminal reward/penalty for early termination (excluding timeouts).

    Args:
        env: The environment instance

    Returns:
        Reward tensor [num_envs]
    """
    return (env.reset_buf * ~env.time_out_buf).float()

def penalty_orientation(env: LeggedRobotLocomotionManager, walk_only: bool = False) -> torch.Tensor:
    """Penalize non-flat base orientation.

    Args:
        env: The environment instance
        walk_only: Gate by the walk flag ``commands[:, 4]`` (FAR-FALCON decoupled loco-manip).

    Returns:
        Reward tensor [num_envs]
    """
    projected = get_projected_gravity(env)
    penalty = torch.sum(torch.square(projected[:, :2]), dim=1)
    if walk_only:
        penalty = penalty * env.command_manager.commands[:, 4]
    return penalty

def tracking_ang_vel(env, tracking_sigma: float = 0.25) -> torch.Tensor:
    """Reward tracking of angular velocity commands (yaw).

    Uses exponential reward: exp(-error / sigma)

    Args:
        env: The environment instance
        tracking_sigma: Sigma for exponential reward scaling

    Returns:
        Reward tensor [num_envs]
    """
    commands = env.command_manager.commands
    ang_vel = get_base_ang_vel(env)
    ang_vel_error = torch.square(commands[:, 2] - ang_vel[:, 2])
    return torch.exp(-ang_vel_error / tracking_sigma)

def penalty_ang_vel_xy(env) -> torch.Tensor:
    """Penalize xy axes base angular velocity.

    Args:
        env: The environment instance

    Returns:
        Reward tensor [num_envs]
    """
    ang_vel = get_base_ang_vel(env)
    return torch.sum(torch.square(ang_vel[:, :2]), dim=1)

def penalty_close_feet_xy(env, close_feet_threshold: float = 0.05, mode: str = "lateral") -> torch.Tensor:
    """Penalize when feet are too close together in xy plane.

    Args:
        env: The environment instance
        close_feet_threshold: Minimum distance threshold between feet
        mode: ``"lateral"`` measures the base-frame lateral gap; ``"norm"`` the world xy
            distance (FAR-FALCON ``_reward_penalty_close_feet_xy``).

    Returns:
        Reward tensor [num_envs]
    """
    left_foot_xy = env.simulator._rigid_body_pos[:, env.feet_indices[0], :2]
    right_foot_xy = env.simulator._rigid_body_pos[:, env.feet_indices[1], :2]
    if mode == "norm":
        return (torch.norm(left_foot_xy - right_foot_xy, dim=1) < close_feet_threshold).float()
    if mode != "lateral":
        raise ValueError(f"penalty_close_feet_xy: unknown mode {mode!r} (expected 'lateral' or 'norm')")

    # Get base orientation
    base_forward = quat_apply(env.base_quat, base_forward_vector(env), w_last=True)
    base_yaw = torch.atan2(base_forward[:, 1], base_forward[:, 0])

    # Calculate perpendicular distance in base-local coordinates
    feet_distance = torch.abs(
        torch.cos(base_yaw) * (left_foot_xy[:, 1] - right_foot_xy[:, 1])
        - torch.sin(base_yaw) * (left_foot_xy[:, 0] - right_foot_xy[:, 0])
    )

    # Return penalty when feet are too close
    return (feet_distance < close_feet_threshold).float()

def penalty_stumble(env, stumble_ratio: float = 0.5) -> torch.Tensor:
    """Penalize feet hitting vertical surfaces.

    Args:
        env: The environment instance
        stumble_ratio: Horizontal-to-vertical contact force ratio above which a
            foot is considered to be stumbling. Lower is more sensitive.

    Returns:
        Reward tensor [num_envs]
    """
    return torch.any(
        torch.norm(env.simulator.contact_forces[:, env.feet_indices, :2], dim=2)
        > stumble_ratio * torch.abs(env.simulator.contact_forces[:, env.feet_indices, 2]),
        dim=1,
    )

def penalty_foothold(env, foothold_epsilon: float = 0.05, **kwargs) -> torch.Tensor:
    """Sampling-based foothold penalty.

    For each foot in contact, sample a grid of points on the sole, transform to world,
    read terrain height at those XY, compute depth d_ij = z_sample - terrain_z, and count
    samples with d_ij < epsilon. Sum over both feet.

    Args:
        env: The environment instance
        foothold_epsilon: Threshold for foothold depth penalty (meters)
        **kwargs: Grid count keys from ``term_cfg.params`` (not used in this function).

    Returns:
        Reward tensor [num_envs]
    """
    # Contact mask per foot
    contact = env.simulator.contact_forces[:, env.feet_indices, 2] > 1.0  # [E,2]
    if not (contact.any()):
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)

    # Accumulator
    penalty = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)

    for foot_idx_local in range(2):
        # Skip if no env has contact on this foot to save work
        if not contact[:, foot_idx_local].any():
            continue
        rb_idx = env.feet_indices[foot_idx_local]
        foot_pos_w = env.simulator._rigid_body_pos[:, rb_idx, :]  # [E,3]
        foot_quat_w = env.simulator._rigid_body_rot[:, rb_idx, :]  # [E,4]

        # Use precomputed sample points in the foot frame
        pts_local = env.foot_samples_local[foot_idx_local].unsqueeze(0).repeat(env.num_envs, 1, 1)

        # Rotate to world and translate
        pts_world = quat_rotate_batched(foot_quat_w, pts_local) + foot_pos_w.unsqueeze(1)

        # Query terrain height at those XY positions
        terrain_h = env._get_terrain_heights_at_points_world(pts_world)

        # Depth: world z minus terrain height
        depth = pts_world[:, :, 2] - terrain_h  # [E,S]

        # Indicator for d_ij > epsilon, only for envs with this foot in contact
        bad = (depth > foothold_epsilon).float()
        bad *= contact[:, foot_idx_local].unsqueeze(1).float()

        penalty += torch.sum(bad, dim=1)

    return penalty / env.num_foot_samples
