"""Capture pinned Holosoma PPO-MA results or compare the MJLab learner to them."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

TERM_WIDTHS = {
    "actions": 29, "base_ang_vel": 3, "base_lin_vel": 3, "command_ang_vel": 1,
    "command_base_height": 1, "command_lin_vel": 2, "command_stand": 1,
    "command_waist_dofs": 3, "dof_pos": 29, "dof_vel": 29, "ee_apply_force": 6,
    "height_measurements": 160, "projected_gravity": 3, "ref_upper_dof_pos": 14,
}


class FixedRollout:
    device = "cpu"
    num_envs = 4
    height_scan_shape = (16, 10)

    def __init__(self, released):
        robot = released["robot"]
        self.robot_config = SimpleNamespace(**robot)
        self.upper_dof_indices = torch.arange(len(robot["lower_dof_names"]), len(robot["dof_names"]))
        self.terrain_manager = SimpleNamespace(terrain_term=SimpleNamespace(
            num_height_scan_points_x=16, num_height_scan_points_y=10
        ))
        groups = released["observation"]["groups"]
        self.observation_term_widths = {
            name: {term: TERM_WIDTHS[term] for term in group["terms"]}
            for name, group in groups.items()
        }
        self.history_length = {name: group["history_length"] for name, group in groups.items()}
        self.observation_dims = {
            name: sum(widths.values()) * self.history_length[name]
            for name, widths in self.observation_term_widths.items()
        }
        self.observation_manager = SimpleNamespace(
            cfg=SimpleNamespace(groups={name: SimpleNamespace(**g) for name, g in groups.items()}),
            get_obs_dims=lambda: self.observation_dims,
            _compute_term=lambda _group, term, _cfg: torch.empty(1, TERM_WIDTHS[term]),
        )
        assert self.observation_dims == {
            "actor_state_obs": 575, "critic_state_obs": 620,
            "perception_obs": 160, "perception_obs_wo_noise": 160,
        }
        self.index = 0
        self.generator = torch.Generator().manual_seed(932)
        self.recorded = []

    def observations(self):
        return {
            name: torch.randn(self.num_envs, dim, generator=self.generator)
            for name, dim in self.observation_dims.items()
        }

    def step(self, actor_state):
        self.index += 1
        assert actor_state["actions"].shape == (self.num_envs, 29)
        timeouts = torch.tensor([self.index == 1, False, False, self.index == 8])
        dones = timeouts | torch.tensor([False, self.index % 3 == 1, False, False])
        rewards = {
            "lower_body": torch.randn(self.num_envs, generator=self.generator),
            "upper_body": torch.randn(self.num_envs, generator=self.generator),
        }
        terminal = self.observations()
        self.recorded.append((terminal, rewards, timeouts))
        return self.observations(), sum(rewards.values()), dones, {
            "rewards_ma": rewards,
            "time_outs": timeouts,
            "reset_ids": dones.nonzero(as_tuple=True)[0],
            "final_observations": terminal,
        }


def build_trainer(env, source):
    if source:
        from holosoma.agents.ppo.ppo_ma import PPOMultiActorCritic
        from rpl_training.config_values.algo import ppo_ma_cnn

        config = ppo_ma_cnn.config
    else:
        from rpl_mjlab.learning.ppo_ma import PPOMultiActorCritic
        from rpl_mjlab.learning.presets import expert_algorithm_settings, make_ppo_config

        config = make_ppo_config(expert_algorithm_settings())

    # Exercise both learners directly with the same deterministic simulator stream.
    trainer = PPOMultiActorCritic.__new__(PPOMultiActorCritic)
    trainer.config = config
    trainer.env = env
    trainer.device = env.device
    trainer.keys = tuple(config.body_keys)
    trainer.is_multi_gpu = False
    trainer.is_main_process = False
    trainer.log_dir = None
    trainer._init_config()
    trainer._setup_models_and_optimizer()
    trainer._setup_storage()
    return trainer


def weights(trainer):
    return {
        f"{kind}/{key}/{name}": value.detach().clone()
        for kind in ("actors", "critics") for key in trainer.keys
        for name, value in getattr(trainer, kind)[key].state_dict().items()
    }


def measure(trainer, initial_obs):
    trainer._rollout_step(initial_obs)
    results = {}
    for key, storage in trainer.storages.items():
        terminal, rewards, timeouts = trainer.env.recorded[0]
        with torch.no_grad():
            terminal_obs = torch.cat([terminal[name] for name in trainer.critic_obs_keys[key]], dim=1)
            terminal_value = trainer.critics[key].evaluate({"critic_obs": terminal_obs}).squeeze(1)
        expected = rewards[key] + trainer.config.gamma * terminal_value * timeouts
        torch.testing.assert_close(storage["rewards"][0, :, 0], expected)
        assert storage["dones"][0, :, 0].tolist() == [True, True, False, False]

        for name in (
            "actor_obs", "critic_obs", "actions", "values", "rewards",
            "dones", "returns", "advantages", "actions_log_prob",
        ):
            results[f"{key}/rollout/{name}"] = storage[name].clone()
        batch = next(storage.mini_batch_generator(trainer.config.num_mini_batches, 1))
        results[f"{key}/mirrored_observations"] = trainer.symmetry_utils.mirror_xz_plane(
            batch["actor_obs"], trainer.env, trainer.actor_obs_keys[key]
        )
        results[f"{key}/mirrored_actions"] = trainer.symmetry_utils.mirror_action_xz_plane(batch["actions"], key)
        with torch.no_grad():
            results[f"{key}/actor_mean"] = trainer.actors[key].act_inference(batch).clone()
            results[f"{key}/critic_value"] = trainer.critics[key].evaluate(batch).clone()
        losses = trainer._compute_ppo_loss(batch, key)
        results.update({f"{key}/loss/{name}": value.detach() for name, value in losses.items()})
        assert trainer._update_algo_step(batch, {}, key), f"{key} optimizer update skipped"
        results[f"{key}/learning_rates"] = torch.tensor([
            trainer.actor_learning_rates[key], trainer.critic_learning_rates[key],
        ])
    return results


def measure_episode_tracker(source):
    env = SimpleNamespace(device="cpu", num_envs=4096, BASE_NUM_ENVS=4096)
    env.episode_length_buf = torch.arange(4096, dtype=torch.long) % 300
    batches = [torch.arange(32), torch.arange(64, 192), torch.arange(256, 512)]
    if source:
        from holosoma.managers.curriculum.manager import CurriculumManager
        from rpl_training.config_values.curriculum import g1_29dof_rpl_curriculum_expert

        manager = CurriculumManager(g1_29dof_rpl_curriculum_expert, env, env.device)
        tracker = manager.get_term("average_episode_tracker")
        assert tracker.num_compute_average_epl == 1000
        tracker.update(batches[0], env.episode_length_buf[batches[0]])
        first = tracker.get_average()
        tracker.suppress_next_update()
        tracker.update(batches[1], env.episode_length_buf[batches[1]])
        skipped = tracker.get_average()
        tracker.update(batches[2], env.episode_length_buf[batches[2]])
        final = tracker.get_average()
    else:
        from rpl_mjlab.tasks.loco_manip import _episode_length_curriculum

        first = _episode_length_curriculum(env, batches[0], distill=True)
        env.rpl_suppress_episode_update = True
        skipped = _episode_length_curriculum(env, batches[1], distill=True)
        final = _episode_length_curriculum(env, batches[2], distill=True)
    torch.testing.assert_close(skipped, first)
    return torch.stack((first, final))


def compare(group, actual, expected):
    assert actual.keys() == expected.keys()
    max_error = 0.0
    for key, tensor in actual.items():
        other = expected[key]
        torch.testing.assert_close(tensor, other, atol=3e-6, rtol=3e-5, msg=f"{group} {key}")
        if tensor.is_floating_point():
            max_error = max(max_error, (tensor - other).abs().max().item())
    print(f"{group}: {len(actual)} tensors, max absolute difference {max_error:.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "check"))
    parser.add_argument("released_config", type=Path)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    source = args.mode == "capture"
    env = FixedRollout(json.loads(args.released_config.read_text()))
    torch.manual_seed(153)
    trainer = build_trainer(env, source)
    initial = weights(trainer)
    measurements = measure(trainer, env.observations())
    measurements["episode_tracker/averages"] = measure_episode_tracker(source)
    updated = weights(trainer)
    if source:
        torch.save({"initial": initial, "measurements": measurements, "updated": updated}, args.fixture)
    else:
        expected = torch.load(args.fixture, map_location="cpu", weights_only=True)
        compare("Initial parameters", initial, expected["initial"])
        compare("Rollout, symmetry, loss, and learning rates", measurements, expected["measurements"])
        compare("Parameters after one optimizer update per body", updated, expected["updated"])


if __name__ == "__main__":
    main()
