"""Compare ACCAD motion data to the release and check staggered motion timeouts."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import torch


def capture_reference(path):
    from holosoma.managers.curriculum.terms.locomotion import AverageEpisodeLengthTracker
    from holosoma.utils.motion_lib import MotionLibRobot
    from rpl_training.config_values.experiment import g1_29dof_rpl_expert

    robot = g1_29dof_rpl_expert.robot
    term = MotionLibRobot(robot.motion, num_envs=5, device="cpu")
    term.load_motions(random_sample=False, start_idx=250)
    ids = torch.arange(5)
    times = torch.tensor([
        [-0.03, 0.0, 0.03, 2.341, 10.0],
        [0.0, 9.79, 9.999, 10.0, 10.01],
        [9.56, 6.34, 3.071, 0.001, -1.0],
    ])
    upper = [robot.dof_names.index(name) for name in robot.upper_dof_names]
    states = [term.get_motion_state(ids, time) for time in times]
    env = SimpleNamespace(
        device="cpu",
        num_envs=len(ids),
        _pending_episode_lengths=torch.tensor([57, 108, 231, 312, 468]),
        _pending_episode_update_mask=torch.ones(len(ids), dtype=torch.bool),
    )
    cfg = g1_29dof_rpl_expert.curriculum.setup_terms["average_episode_tracker"]
    tracker = AverageEpisodeLengthTracker(cfg, env)
    tracker.reset(ids)
    assert not env._pending_episode_lengths.any()
    torch.save({
        "clips": term._curr_motion_ids,
        "times": times,
        "pos": torch.stack([state["dof_pos"][:, upper] for state in states]),
        "vel": torch.stack([state["dof_vel"][:, upper] for state in states]),
    }, path)


def check_clips(path, device):
    from rpl_mjlab.tasks.motion import AccadMotions, UpperBodyMotion

    expected = torch.load(path, map_location=device, weights_only=True)
    motions = AccadMotions(5, device, evaluate=True, start_idx=250)
    assert motions.num_clips == 252
    torch.testing.assert_close(motions.clip_ids, expected["clips"])
    ids = torch.arange(5, device=device)
    for i, times in enumerate(expected["times"]):
        pos, vel = motions.sample(ids, times)
        torch.testing.assert_close(pos, expected["pos"][i], atol=1e-6, rtol=0)
        torch.testing.assert_close(vel, expected["vel"][i], atol=1e-6, rtol=0)

    default = torch.zeros_like(expected["pos"][0])
    motion = UpperBodyMotion(motions, default, dt=0.02)
    scale = default.new_full((5, 1), 0.5)
    motion.start[:] = 0.31
    motion.fixed_pose[::2] = True
    motion.fixed_time[::2] = 9.79
    steps = torch.tensor([0, 5, 11, 490, 500], device=device)
    motion.update_reference(ids, steps, scale)
    time = default.new_tensor([9.79, 0.43, 9.79, 10.13, 9.79])
    torch.testing.assert_close(motion.reference, motions.sample(ids, time)[0] * 0.5)


def _advance_marker(env, _env_ids):
    env.order_marker.add_(1)


def _marker_observation(env):
    return env.order_marker[:, None]


def _order_reward(env):
    assert env.rpl_reward_state.episode_length_buf is env.episode_length_buf
    command = env.command_manager.get_term("upper_body_ref_pose")
    ids = command.env_ids
    time = (env.episode_length_buf.float() + 1) * env.step_dt + command.motion.start
    time = torch.where(command.motion.fixed_pose, command.motion.fixed_time, time)
    pos, _ = command.motion.motions.sample(ids, time)
    torch.testing.assert_close(command.command, pos * command.scale)
    return env.order_marker.clone()


def check_rollout(device, *, distill=False):
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
    from mjlab.managers.reward_manager import RewardTermCfg
    from rpl_mjlab.tasks.environment import RplEnv
    from rpl_mjlab.tasks.loco_manip import make_loco_manip_cfg
    from rpl_mjlab.tasks.locomotion_command import LOCOMOTION_COMMAND
    from rpl_mjlab.tasks.motion_command import UPPER_BODY_COMMAND

    cfg = make_loco_manip_cfg("mixed", distill=distill)
    cfg.scene.num_envs = 22
    scale_step = 0.05 if distill else 0.02
    cfg.commands[UPPER_BODY_COMMAND].initial_scale = 0.5 + scale_step
    cfg.events["order_probe"] = EventTermCfg(mode="step", func=_advance_marker)
    cfg.rewards["order_probe"] = RewardTermCfg(func=_order_reward, weight=1.0)
    cfg.reward_groups["lower_body"].append("order_probe")

    # The observation manager evaluates terms while determining their shapes.
    class TestEnv(RplEnv):
        def load_managers(self):
            self.order_marker = torch.zeros(self.num_envs, device=self.device)
            super().load_managers()

    cfg.observations["order_probe"] = ObservationGroupCfg(
        terms={"marker": ObservationTermCfg(func=_marker_observation)}
    )
    env = TestEnv(cfg, device=device)
    try:
        assert env.max_episode_length == 501
        obs, _ = env.reset()
        command = env.command_manager.get_term(UPPER_BODY_COMMAND)
        locomotion = env.command_manager.get_term(LOCOMOTION_COMMAND)
        motions = command.motion
        robot = env.scene["robot"]
        spawn = robot.data.root_link_pos_w - env.scene.env_origins
        assert (spawn[:, :2].abs() <= 0.75).all()
        assert (spawn[env.rpl_stone_mask, 1].abs() <= 0.25).all()
        assert (spawn[~env.rpl_stone_mask, 1].abs() > 0.25).any()
        torch.testing.assert_close(spawn[:, 2], torch.full_like(spawn[:, 2], 0.8))

        reset_pos, reset_vel = motions.motions.sample(command.env_ids, motions.start)
        torch.testing.assert_close(robot.data.joint_pos[:, command.joint_ids], reset_pos * 0.5)
        torch.testing.assert_close(robot.data.joint_vel[:, command.joint_ids], reset_vel * 0.5)
        height_scale = 0.075 if distill else 0.08
        torch.testing.assert_close(
            locomotion.height_scale, torch.full_like(locomotion.height_scale, height_scale)
        )
        actor = obs["actor_state_obs"].reshape(22, 5, 115)
        assert obs["critic_state_obs"].shape == (22, 124 if distill else 620)
        if distill:
            origins = env.scene.env_origins
            points = origins[:, None].expand(-1, env.rpl_reward_state.num_foot_samples, -1)
            ground = env.rpl_reward_state._get_terrain_heights_at_points_world(points)
            torch.testing.assert_close(ground, points[..., 2], atol=1e-5, rtol=0)
            assert set(obs["terrain_idx_obs"].flatten().tolist()) == {0, 1, 2, 3}
        assert not actor[:, :4].any()
        torch.testing.assert_close(actor[:, -1, -14:], command.command)
        previous_frame = actor[:, -1].clone()

        # Lower the feet briefly to inspect the actual G1 contact materials.
        pose = robot.data.root_link_pose_w.clone()
        contact_pose = pose.clone()
        contact_pose[:, 2] -= 0.06
        robot.write_root_link_pose_to_sim(contact_pose)
        env.sim.forward()
        contacts = int(env.sim.data.nacon[0])
        assert contacts > 0
        worlds = env.sim.data.contact.worldid[:contacts].long()
        friction = env.sim.data.contact.friction[:contacts, :2]
        expected_friction = (env.rpl_friction_samples[worlds, None] + 1.0) * 0.5
        torch.testing.assert_close(friction, expected_friction.expand_as(friction))
        robot.write_root_link_pose_to_sim(pose)
        env.sim.forward()

        hand_forces = env.hand_forces
        ratios = hand_forces.ratio.clone()
        axis_scale = hand_forces.axis_scale.clone()
        hand_forces.zero[..., 2] = False
        hand_forces.phase.zero_()
        hand_forces.apply(refresh_kinematics=False)
        assert not robot.data.body_external_wrench[:, hand_forces.hand_ids].any()

        motions.start[:] = 1.0
        motions.start[0] = 9.99
        motions.fixed_pose.zero_()
        ids = command.env_ids[:1]
        terrain = env.scene.terrain
        before = terrain.terrain_levels.clone()
        pose = robot.data.root_link_pose_w[:1].clone()
        pose[0, 0] = terrain.env_origins[0, 0] + 3.0
        robot.write_root_link_pose_to_sim(pose, env_ids=ids)
        terminal_pos, _ = motions.motions.sample(ids, motions.start[ids] + 2 * env.step_dt)
        # Holosoma PPO replaces this buffer when randomizing initial episode lengths.
        env.episode_length_buf = env.episode_length_buf.clone()
        action = torch.zeros(22, 29, device=device)
        obs, reward, terminated, timeout, extras = env.step(action)
        assert not terminated.any()
        torch.testing.assert_close(timeout.nonzero(as_tuple=True)[0], ids)
        terms = env.reward_manager.term_rewards
        torch.testing.assert_close(terms[:, -1], torch.full_like(reward, env.step_dt))
        streams = extras["rewards_ma"]
        assert set(streams) == {"lower_body", "upper_body"}
        for value in streams.values():
            assert torch.isfinite(value).all() and value.abs().max() > 0.0
        torch.testing.assert_close(reward, terms.sum(dim=1))
        for name, indices in env._reward_groups.items():
            torch.testing.assert_close(streams[name], terms[:, indices].sum(dim=1))
        completed = extras["rpl_reward_episodes"]
        assert completed.weighted.shape[0] == 1
        probe = completed.terms.index("order_probe")
        expected_raw = 1.0 / env.max_episode_length_s
        torch.testing.assert_close(completed.raw[:, probe], reward.new_tensor([expected_raw]))
        torch.testing.assert_close(completed.weighted[:, probe], reward.new_tensor([expected_raw * env.step_dt]))
        torch.testing.assert_close(extras["to_log"]["terrain_level"], before.float().mean())
        torch.testing.assert_close(extras["to_log"]["command_height_scale"], reward.new_tensor(height_scale))
        final_actor = extras["final_observations"]["actor_state_obs"].reshape(22, 5, 115)
        torch.testing.assert_close(final_actor[0, -1, -14:], terminal_pos[0] * 0.5)
        torch.testing.assert_close(final_actor[0, -2], previous_frame[0])
        torch.testing.assert_close(extras["final_observations"]["order_probe"][0], torch.ones(1, device=device))
        actor = obs["actor_state_obs"].reshape(22, 5, 115)
        torch.testing.assert_close(actor[:, -1, -14:], command.command)
        torch.testing.assert_close(actor[:, -2], previous_frame)
        assert not hand_forces.force_b[0].any()
        torch.testing.assert_close(hand_forces.ratio, ratios)
        torch.testing.assert_close(hand_forces.axis_scale, axis_scale)
        assert not robot.data.body_external_wrench[0, hand_forces.hand_ids].any()
        wrench = robot.data.body_external_wrench[1:, hand_forces.hand_ids]
        torch.testing.assert_close(wrench[:, :, :3], hand_forces.force[1:])
        assert not wrench[:, :, :2].any()
        assert wrench[:, :, 2].abs().max() > 0.1
        hand_forces.apply(refresh_kinematics=False)
        com = env.sim.data.xipos[:, hand_forces.hand_ids_sim]
        torque = torch.cross(hand_forces.point - com, hand_forces.force, dim=-1)
        torch.testing.assert_close(
            robot.data.body_external_wrench[:, hand_forces.hand_ids, 3:], torque
        )
        assert env.episode_length_buf[0] == 0
        assert (env.episode_length_buf[1:] == 1).all()
        assert (motions.start[1:] == 1).all()
        assert terrain.terrain_levels[0] == before[0] + 1
        torch.testing.assert_close(terrain.terrain_levels[1:], before[1:])
        expected_scale = 0.5 - scale_step
        torch.testing.assert_close(command.scale[ids], command.scale.new_full((1, 1), expected_scale))
        reset_time = motions.start[ids]
        reset_pos, reset_vel = motions.motions.sample(ids, reset_time)
        torch.testing.assert_close(robot.data.joint_pos[0, command.joint_ids], reset_pos[0] * expected_scale)
        torch.testing.assert_close(robot.data.joint_vel[0, command.joint_ids], reset_vel[0] * expected_scale)

        motions.start.fill_(1.0)
        average = env.rpl_average_episode_length.clone()
        height = locomotion.height_scale.clone()
        if not distill:
            penalty = env.rpl_reward_penalty_scale
            domain_rand = env.rpl_domain_rand_scale
        _, _, terminated, timeout, extras = env.step(action)
        assert not (terminated | timeout).any()
        assert "rpl_reward_episodes" not in extras
        torch.testing.assert_close(extras["to_log"]["max_terrain_level"], terrain.terrain_levels.float().mean())
        terrain_rewards = env.reward_manager.term_rewards
        progress_index = env.reward_manager.active_terms.index("terrain_progress")
        levels = terrain.terrain_levels.float()
        normalized = levels / terrain.terrain_origins.shape[0]
        if not distill:
            normalized = (2 * normalized.mean()).expand_as(levels)
        torch.testing.assert_close(terrain_rewards[:, progress_index], 2.0 * env.step_dt * normalized)
        torch.testing.assert_close(env.rpl_average_episode_length, average)
        torch.testing.assert_close(locomotion.height_scale, height)
        if not distill:
            assert math.isclose(env.rpl_reward_penalty_scale, penalty * (1 - 1e-5))
            assert math.isclose(env.rpl_domain_rand_scale, domain_rand * (1 - 1e-5))

        # Restarting the trainer must use zero episode lengths and discard old
        # timeout and terminal-observation state before the warm-up step.
        env.episode_length_buf.fill_(300)
        env.termination_manager.time_outs.fill_(True)
        env.extras["old_rollout_probe"] = True
        previous_level = terrain.terrain_levels.clone()
        pose = robot.data.root_link_pose_w[:1].clone()
        pose[0, 0] = terrain.env_origins[0, 0] + 3.0
        robot.write_root_link_pose_to_sim(pose, env_ids=ids)
        prepare = hand_forces.prepare

        def check_warmup_force_points():
            hand_pos = robot.data.body_link_pos_w[:, hand_forces.hand_ids]
            lever = (hand_forces.point - hand_pos).norm(dim=-1)
            assert (lever < 0.25).all(), "Warm-up hand forces must use the spawned hand poses"
            prepare()

        hand_forces.prepare = check_warmup_force_points
        try:
            warmup = env.reset_all()
        finally:
            hand_forces.prepare = prepare
        assert env.common_step_counter == 1
        assert (env.episode_length_buf <= 1).all()
        assert "old_rollout_probe" not in env.extras
        assert not torch.equal(hand_forces.ratio, ratios)
        assert not torch.equal(hand_forces.axis_scale, axis_scale)
        running = env.episode_length_buf == 1
        assert running.any()
        height_step = 0.025 if distill else 0.02
        torch.testing.assert_close(
            locomotion.height_scale[running], (height[running] - height_step).clamp_min(0.0)
        )
        assert (terrain.terrain_levels[running] <= previous_level[running]).all()
        assert torch.isfinite(warmup["actor_state_obs"]).all()

        def nonfinite_reward(env):
            values = torch.zeros(env.num_envs, device=env.device)
            values[:3] = values.new_tensor([torch.nan, torch.inf, -torch.inf])
            return values

        env.reward_manager.get_term_cfg("order_probe").func = nonfinite_reward
        _, reward, _, _, extras = env.step(action)
        for values in (reward, extras["rewards_ma"]["lower_body"]):
            assert values[0].isnan() and values[1].isposinf() and values[2].isneginf()
        assert torch.isfinite(extras["rewards_ma"]["upper_body"]).all()
    finally:
        env.close()
    print(f"{device}: ACCAD, rollout resets, curriculum diagnostics, and reward streams passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--clips-only", action="store_true")
    parser.add_argument("--distill", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.reference:
        capture_reference(args.fixture)
    else:
        check_clips(args.fixture, args.device)
        if not args.clips_only:
            check_rollout(args.device, distill=args.distill)
