"""RPL force limits and world-frame hand wrenches on Warp."""

from __future__ import annotations

import mujoco_warp as mjwarp
import torch
import warp as wp
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from rpl_mjlab.robots.g1.config import G1, JOINT_NAMES
from rpl_mjlab.tasks.locomotion_command import LOCOMOTION_COMMAND

_SIDES = ("left", "right")


class HandForces:
    """Apply the released expert or distillation hand perturbations."""

    def __init__(self, env, min_force_z):
        self.env = env
        self.sim = env.sim
        self.robot = env.scene["robot"]
        self.min_force_z = min_force_z
        self.hand_ids, _ = self.robot.find_bodies(
            [f"{side}_rubber_hand" for side in _SIDES], preserve_order=True
        )
        self.wrist_ids, _ = self.robot.find_bodies(
            [f"{side}_wrist_yaw_link" for side in _SIDES], preserve_order=True
        )
        self.hand_ids_sim = self.robot.indexing.body_ids[self.hand_ids]
        arm_indices = [
            [i for i, name in enumerate(JOINT_NAMES) if name in G1["upper_body_joint_names"] and name.startswith(side)]
            for side in _SIDES
        ]
        policy_ids = torch.tensor(arm_indices, device=env.device)
        all_ids, _ = self.robot.find_joints(JOINT_NAMES, preserve_order=True)
        self.arm_dofs = self.robot.indexing.joint_v_adr[torch.tensor(all_ids, device=env.device)[policy_ids]]
        self.effort_limits = torch.tensor(G1["effort_limits_nm"], device=env.device)[policy_ids]
        n, device = env.num_envs, env.device
        self.force = torch.zeros(n, 2, 3, device=device)
        self.force_b = torch.zeros_like(self.force)
        self.point = torch.zeros_like(self.force)
        self.scale = torch.full((n, 1), 0.1, device=device)
        self.extend_offset = self.force.new_tensor((0.18, -0.025, 0.0))
        self.zero_prob = self.force.new_tensor((1.0, 1.0, 0.25))
        self.initialize_rollout()

        self._jacobian = torch.empty(n, 3, self.sim.mj_model.nv, device=device)
        self._jac_point = torch.empty(n, 3, device=device)
        self._jacobian_wp = wp.from_torch(self._jacobian)
        self._jac_point_wp = wp.from_torch(self._jac_point, dtype=wp.vec3)
        self._jac_body = [
            torch.full((n,), int(body), device=device, dtype=torch.int32) for body in self.hand_ids_sim
        ]
        self._jac_body_wp = [wp.from_torch(body) for body in self._jac_body]

    def initialize_rollout(self):
        """Recreate the stochastic force settings on a full training reset."""
        n, device = self.env.num_envs, self.env.device
        self.force.zero_()
        self.force_b.zero_()
        self.point.zero_()
        self.ratio = self._draw_pair(1)
        self.zero = self._draw_pair(3) < self.zero_prob
        concentration = self.force.new_tensor([0.01, 0.01, 1.0])
        self.axis_scale = torch.distributions.Dirichlet(concentration).sample((n,))
        # Keep the release's draw order for its unused duration, flag, and
        # tapping direction. The configured forces act only along world Z.
        torch.randint(150, 251, (n, 1), device=device)
        self.phase = self._draw_pair(1)
        torch.rand(n, 1, device=device)
        torch.randint(0, 2, (n, 1), device=device)

    def _draw_pair(self, width, count=None):
        n = self.env.num_envs if count is None else count
        return torch.stack([torch.rand(n, width, device=self.env.device) for _ in _SIDES], dim=1)

    def reset(self, env_ids):
        self.force[env_ids] = 0
        self.force_b[env_ids] = 0
        zeros = self.force[env_ids]
        self.robot.write_external_wrench_to_sim(
            zeros, zeros, body_ids=self.hand_ids, env_ids=env_ids
        )
        self.resample(env_ids)

    def resample(self, env_ids):
        n = len(env_ids)
        if n == 0:
            return
        device = self.env.device
        # Preserve the released draws for the duration and random-force flag.
        # The activated presets apply forces continuously between resamples.
        torch.randint(150, 251, (n, 1), device=device)
        self.phase[env_ids] = self._draw_pair(1, n)
        self.zero[env_ids] = self._draw_pair(3, n) < self.zero_prob
        torch.rand(n, 1, device=device)
        command = self.env.command_manager.get_command(LOCOMOTION_COMMAND)[env_ids]
        tapping = (command[:, 4] == 1) & (command[:, :2] == 0).all(dim=1)
        torch.randint(0, 2, (int(tapping.sum()), 1), device=device)

    def refresh_points(self):
        data = self.robot.data
        hand = data.body_link_pos_w[:, self.hand_ids]
        wrist = data.body_link_pos_w[:, self.wrist_ids]
        wrist_quat = data.body_link_quat_w[:, self.wrist_ids]
        extended = wrist + quat_apply(wrist_quat, self.extend_offset.expand_as(wrist))
        self.point.copy_(hand + (extended - hand) * self.ratio)

    def prepare(self):
        """Compute a force once per control step from COM translational Jacobians."""
        with wp.ScopedDevice(self.sim.wp_device):
            limits = []
            for side, body in enumerate(self._jac_body_wp):
                self._jac_point.copy_(self.sim.data.xipos[:, self.hand_ids_sim[side]])
                mjwarp.jac(
                    self.sim.wp_model, self.sim.wp_data, self._jacobian_wp, None,
                    self._jac_point_wp, body,
                )
                vertical = self._jacobian[:, 2, self.arm_dofs[side]]
                margin = (1.0 / (vertical.abs() + 0.01)) * self.effort_limits[side]
                limits.append(margin.amin(dim=1))
        budget = torch.stack(limits, dim=1) * self.axis_scale[:, 2:3]
        low = (-budget).clamp(self.min_force_z, 5.0)
        high = budget.clamp(self.min_force_z, 5.0)
        sampled = low + (high - low) * self.phase[..., 0]
        # Both released presets set the X and Y zero probabilities to 1.
        vertical = (sampled * self.scale + self._draw_pair(3)[..., 2]) * ~self.zero[..., 2]
        self.force[..., 2] = vertical.clamp(self.min_force_z, 5.0)
        base_quat = self.robot.data.root_link_quat_w[:, None, :].expand(-1, 2, -1)
        self.force_b.copy_(quat_apply_inverse(base_quat, self.force))

    def apply(self, *, refresh_kinematics):
        if refresh_kinematics:
            with wp.ScopedDevice(self.sim.wp_device):
                mjwarp.kinematics(self.sim.wp_model, self.sim.wp_data)
        com = self.sim.data.xipos[:, self.hand_ids_sim]
        torque = torch.cross(self.point - com, self.force, dim=-1)
        self.robot.write_external_wrench_to_sim(self.force, torque, body_ids=self.hand_ids)
