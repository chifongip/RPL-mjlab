"""Pinned Holosoma PPO-MA with an MJLab environment and local artifacts."""

from __future__ import annotations

import itertools
import logging
from pathlib import Path
from typing import Any, TypedDict, cast

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Normal, kl_divergence

from rpl_mjlab._vendor.holosoma.ppo.augmentation_utils import SymmetryUtils
from rpl_mjlab._vendor.holosoma.ppo.config import PPOMAConfig
from rpl_mjlab._vendor.holosoma.ppo.data_utils import RolloutStorage
from rpl_mjlab._vendor.holosoma.ppo.ppo_modules import setup_ppo_critic_module
from rpl_mjlab.learning.artifacts import export_expert, save_checkpoint
from rpl_mjlab.learning.environment import ExpertEnv
from rpl_mjlab.learning.logging import TrainingLog
from rpl_mjlab.learning.policy import build_expert_actor, mean_actions

logger = logging.getLogger(__name__)

# Avoid exp overflow in importance ratio r = π_new/π_old (stabilizes backward into actor).
_PPO_LOG_RATIO_CLAMP = 20.0
_KL_SIGMA_EPS = 1e-6
_PPO_METRIC_NAMES = {
    "value_loss": "Value",
    "surrogate_loss": "Surrogate",
    "entropy_loss": "Entropy",
    "kl_mean": "KL",
}


class MAMinibatch(TypedDict, total=False):
    actor_obs: torch.Tensor
    critic_obs: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    values: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    actions_log_prob: torch.Tensor
    action_mean: torch.Tensor
    action_sigma: torch.Tensor


class PPOMultiActorCritic:
    """Two policies / two value functions; env step uses concatenated actions and ``extras[\"rewards_ma\"]``."""

    def __init__(
        self,
        env: ExpertEnv,
        config: PPOMAConfig,
        log_dir: Path | None,
        experiment_config: dict,
        device: str,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.env = env
        self.config = config
        self.device = device
        self.gpu_world_size = world_size
        self.is_multi_gpu = world_size > 1
        self.is_main_process = rank == 0
        self.log_dir = log_dir
        self.experiment_config = experiment_config
        self.logging_helper = TrainingLog(
            log_dir if self.is_main_process else None,
            device=device,
            num_envs=env.num_envs,
            num_steps=config.num_steps_per_env,
            world_size=world_size,
            log_raw_episode=config.log_raw_episode,
        )

        self.keys = tuple(self.config.body_keys)
        self._init_config()
        self.current_learning_iteration = 0
        self.env.reset_all()

    def _init_config(self) -> None:
        self.algo_obs_dim_dict = self.env.observation_dims

        rc = self.env.robot_config
        self.num_act: dict[str, int] = {
            "lower_body": len(rc.lower_dof_names),
            "upper_body": len(rc.upper_dof_names),
        }

        self.actor_obs_keys: dict[str, list[str]] = {}
        self.critic_obs_keys: dict[str, list[str]] = {}
        self._reuse_symmetry_actor_mean: dict[str, bool] = {}
        md = self.config.module_dict
        deterministic_activations = ("ELU", "ReLU")
        for key in self.keys:
            actor_cfg = getattr(md, f"actor_{key}")
            self.actor_obs_keys[key] = list(actor_cfg.input_dim)
            self.critic_obs_keys[key] = list(getattr(md, f"critic_{key}").input_dim)
            layers = actor_cfg.layer_config
            self._reuse_symmetry_actor_mean[key] = (
                actor_cfg.type in ("MLP", "CNNEncoder")
                and layers.dropout_prob == 0.0
                and layers.activation in deterministic_activations
                and (actor_cfg.type == "MLP" or layers.encoder_activation in deterministic_activations)
            )

        self.actor_learning_rates: dict[str, float] = {k: self.config.actor_learning_rate for k in self.keys}
        self.critic_learning_rates: dict[str, float] = {k: self.config.critic_learning_rate for k in self.keys}
        self.max_actor_learning_rates: dict[str, float] = {
            k: self.config.max_actor_learning_rate or max(self.actor_learning_rates[k], 1e-2) for k in self.keys
        }
        self.min_actor_learning_rates: dict[str, float] = {
            k: self.config.min_actor_learning_rate or min(self.actor_learning_rates[k], 1e-5) for k in self.keys
        }
        self.max_critic_learning_rates: dict[str, float] = {
            k: self.config.max_critic_learning_rate or max(self.critic_learning_rates[k], 1e-2) for k in self.keys
        }
        self.min_critic_learning_rates: dict[str, float] = {
            k: self.config.min_critic_learning_rate or min(self.critic_learning_rates[k], 1e-5) for k in self.keys
        }

        self.use_symmetry = self.config.use_symmetry
        if self.use_symmetry:
            self.symmetry_utils = SymmetryUtils(self.env)

    def _history_for_module(self, obs_keys: list[str]) -> dict[str, int]:
        out: dict[str, int] = {}
        for k in obs_keys:
            out[k] = self.env.history_length[k]
        return out

    def _get_obs_dim(self, obs_keys: list[str]) -> int:
        obs_dim = 0
        for obs_key in obs_keys:
            key_dim = self.algo_obs_dim_dict[obs_key]
            assert isinstance(key_dim, int), f"Observation dimension for {obs_key} is not an integer: {key_dim}"
            obs_dim += key_dim
        return obs_dim

    def setup(self):
        logger.info("Setting up multi-actor PPO")
        self._setup_models_and_optimizer()
        logger.info("Setting up rollout storage")
        self._setup_storage()

    def _setup_models_and_optimizer(self) -> None:
        self.actors: dict[str, nn.Module] = {}
        self.critics: dict[str, nn.Module] = {}
        md = self.config.module_dict
        for key in self.keys:
            ccfg = getattr(md, f"critic_{key}")
            self.actors[key] = build_expert_actor(
                self.config, key, self.algo_obs_dim_dict, self.env.history_length,
                self.num_act[key], self.device,
            )
            self.critics[key] = setup_ppo_critic_module(
                obs_dim_dict=self.algo_obs_dim_dict,
                module_config=ccfg,
                device=self.device,
                history_length=self._history_for_module(list(ccfg.input_dim)),
            )

        if self.is_multi_gpu:
            for key in self.keys:
                for param in self.actors[key].parameters():
                    torch.distributed.broadcast(param.data, src=0)
                for param in self.critics[key].parameters():
                    torch.distributed.broadcast(param.data, src=0)
            logger.info("Synchronized multi-actor weights across %d ranks", self.gpu_world_size)

        self.actor_optimizers = {
            k: torch.optim.AdamW(
                params=self.actors[k].parameters(),
                lr=self.actor_learning_rates[k],
                weight_decay=self.config.actor_optimizer["weight_decay"],
            )
            for k in self.keys
        }
        self.critic_optimizers = {
            k: torch.optim.AdamW(
                params=self.critics[k].parameters(),
                lr=self.critic_learning_rates[k],
                weight_decay=self.config.critic_optimizer["weight_decay"],
            )
            for k in self.keys
        }

    def _setup_storage(self) -> None:
        self.storages: dict[str, RolloutStorage] = {}
        for key in self.keys:
            st = RolloutStorage(self.env.num_envs, self.config.num_steps_per_env, device=self.device)
            adim = self._get_obs_dim(self.actor_obs_keys[key])
            cdim = self._get_obs_dim(self.critic_obs_keys[key])
            logger.info("[PPO-MA] %s actor_obs=%d critic_obs=%d", key, adim, cdim)
            st.register("actor_obs", shape=(adim,), dtype=torch.float)
            st.register("critic_obs", shape=(cdim,), dtype=torch.float)
            na = self.num_act[key]
            for name, shape, dtype in [
                ("actions", (na,), torch.float),
                ("rewards", (1,), torch.float),
                ("dones", (1,), torch.bool),
                ("values", (1,), torch.float),
                ("returns", (1,), torch.float),
                ("advantages", (1,), torch.float),
                ("actions_log_prob", (1,), torch.float),
                ("action_mean", (na,), torch.float),
                ("action_sigma", (na,), torch.float),
            ]:
                st.register(name, shape=shape, dtype=dtype)
            self.storages[key] = st

    def _eval_mode(self) -> None:
        for k in self.keys:
            self.actors[k].eval()
            self.critics[k].eval()

    def _train_mode(self) -> None:
        for k in self.keys:
            self.actors[k].train()
            self.critics[k].train()

    def _concat_actions(self, actions_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([actions_dict[k] for k in self.keys], dim=1)

    def learn(self) -> None:
        self._train_mode()
        obs_dict = self.env.reset_all()
        if self.config.init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )
        for obs_key in obs_dict:
            obs_dict[obs_key] = obs_dict[obs_key].to(self.device)

        for it in range(
            self.current_learning_iteration,
            self.current_learning_iteration + self.config.num_learning_iterations,
        ):
            self.current_learning_iteration = it
            if self.is_multi_gpu:
                self.env.synchronize_curriculum_state()
            with self.logging_helper.record_collection_time():
                obs_dict = self._rollout_step(obs_dict)
            with self.logging_helper.record_learn_time():
                loss_dict = self._training_step()
            if self.is_main_process:
                self._post_epoch_logging(it, loss_dict)
            if self.is_main_process and it % self.config.save_interval == 0:
                self._save_iteration(it)

        if self.is_main_process and self.current_learning_iteration % self.config.save_interval != 0:
            self._save_iteration(self.current_learning_iteration)

    def _save_iteration(self, iteration: int) -> None:
        assert self.log_dir is not None
        path = self.log_dir / f"model_{iteration:05d}.pt"
        self.save(path)
        was_training = self.actors[self.keys[0]].training
        self._eval_mode()
        try:
            export_expert(
                path.with_suffix(".onnx"),
                self.actors,
                self.keys,
                {key: self._get_obs_dim(self.actor_obs_keys[key]) for key in self.keys},
                self.device,
                self._checkpoint_metadata(),
            )
        finally:
            if was_training:
                self._train_mode()
        logger.info("Saved %s and %s", path.name, path.with_suffix(".onnx").name)

    def _rollout_step(self, obs_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        with torch.inference_mode():
            for _ in range(self.config.num_steps_per_env):
                actions_dict: dict[str, torch.Tensor] = {}
                values_dict: dict[str, torch.Tensor] = {}
                actor_obs_t: dict[str, torch.Tensor] = {}
                critic_obs_t: dict[str, torch.Tensor] = {}
                for key in self.keys:
                    actor_obs = torch.cat([obs_dict[k] for k in self.actor_obs_keys[key]], dim=1)
                    critic_obs = torch.cat([obs_dict[k] for k in self.critic_obs_keys[key]], dim=1)
                    actor_obs_t[key] = actor_obs
                    critic_obs_t[key] = critic_obs
                    actions_dict[key] = self.actors[key].act({"actor_obs": actor_obs})
                    values_dict[key] = self.critics[key].evaluate({"critic_obs": critic_obs}).detach()

                actions_full = self._concat_actions(actions_dict)
                obs_dict, rew_total, dones, infos = self.env.step({"actions": actions_full})

                for obs_key in obs_dict:
                    obs_dict[obs_key] = obs_dict[obs_key].to(self.device)
                dones = dones.to(self.device)

                rewards_ma = infos.get("rewards_ma")
                if rewards_ma is None:
                    raise RuntimeError(
                        "Multi-agent PPO requires reward config with multi_agent_body_keys "
                        "so the env populates extras['rewards_ma']."
                    )

                timeout_ids = None
                timeouts = infos.get("time_outs")
                reset_ids = infos.get("reset_ids")
                if timeouts is not None:
                    timeouts = timeouts.to(self.device)
                    if reset_ids is None:
                        timeout_ids = timeouts.nonzero(as_tuple=True)[0]
                    elif reset_ids.numel():
                        timeout_ids = reset_ids[timeouts[reset_ids]]

                for key in self.keys:
                    r = rewards_ma[key].to(self.device).view(-1, 1)
                    if timeout_ids is not None and timeout_ids.numel():
                        fo = infos.get("final_observations") or {}
                        final_critic_obs = torch.cat([
                            fo[k].to(self.device)[timeout_ids] for k in self.critic_obs_keys[key]
                        ], dim=1)
                        fv = self.critics[key].evaluate({"critic_obs": final_critic_obs}).detach()
                        r = r.clone()
                        r[timeout_ids] += self.config.gamma * fv
                    self.storages[key].add(
                        actor_obs=actor_obs_t[key],
                        critic_obs=critic_obs_t[key],
                        actions=actions_dict[key],
                        values=values_dict[key],
                        actions_log_prob=self.actors[key].get_actions_log_prob(actions_dict[key]).detach().unsqueeze(1),
                        action_mean=self.actors[key].action_mean.detach(),
                        action_sigma=self.actors[key].action_std.detach(),
                        rewards=r,
                        dones=dones.view(-1, 1),
                    )
                    self.actors[key].reset(dones)
                    self.critics[key].reset(dones)

                if self.is_main_process:
                    self.logging_helper.update_episode_stats(rew_total.to(self.device), dones, infos)

            for key in self.keys:
                last_critic_obs = torch.cat([obs_dict[k] for k in self.critic_obs_keys[key]], dim=1)
                last_values = self.critics[key].evaluate({"critic_obs": last_critic_obs}).detach().to(self.device)
                returns, advantages = self._compute_returns_and_advantages(
                    last_values,
                    self.storages[key]["values"].to(self.device),
                    self.storages[key]["dones"].to(self.device),
                    self.storages[key]["rewards"].to(self.device),
                )
                self.storages[key]["returns"] = returns
                self.storages[key]["advantages"] = advantages

        return obs_dict

    def _compute_returns_and_advantages(
        self, last_values: torch.Tensor, values: torch.Tensor, dones: torch.Tensor, rewards: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        advantage = 0
        returns = torch.zeros_like(values)
        num_steps = returns.shape[0]
        for step in reversed(range(num_steps)):
            if step == num_steps - 1:
                next_values = last_values
            else:
                next_values = values[step + 1]
            next_is_not_terminal = 1.0 - dones[step].float()
            delta = rewards[step] + next_is_not_terminal * self.config.gamma * next_values - values[step]
            advantage = delta + next_is_not_terminal * self.config.gamma * self.config.lam * advantage
            returns[step] = advantage + values[step]
        advantages = returns - values
        if self.is_multi_gpu:
            advantages = self._normalize_advantages_multi_gpu(advantages)
        else:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return returns, advantages

    def _normalize_advantages_multi_gpu(self, advantages: torch.Tensor) -> torch.Tensor:
        local_stats = torch.stack([advantages.mean(), (advantages**2).mean()])
        torch.distributed.all_reduce(local_stats, op=torch.distributed.ReduceOp.SUM)
        global_mean = local_stats[0] / self.gpu_world_size
        global_sq_mean = local_stats[1] / self.gpu_world_size
        global_variance = global_sq_mean - global_mean**2
        global_std = torch.sqrt(global_variance + 1e-8)
        return (advantages - global_mean) / global_std

    def _training_step(self) -> dict[str, float]:
        metric_samples: dict[str, list[torch.Tensor]] = {}
        for key in self.keys:
            gen = self.storages[key].mini_batch_generator(self.config.num_mini_batches, self.config.num_learning_epochs)
            for minibatch in gen:
                mb = cast(MAMinibatch, minibatch)
                self._update_algo_step(mb, metric_samples, key)
        for key in self.keys:
            self.storages[key].clear()
        if not metric_samples:
            return {}
        # Transfer the diagnostics together and retain the released divisor,
        # including when a non-finite minibatch was skipped.
        packed_metrics = torch.stack([value for samples in metric_samples.values() for value in samples])
        values = iter(packed_metrics.tolist())
        num_updates = self.config.num_learning_epochs * self.config.num_mini_batches
        return {
            name: sum(itertools.islice(values, len(samples))) / num_updates
            for name, samples in metric_samples.items()
        }

    def _update_algo_step(
        self, minibatch: MAMinibatch, metric_samples: dict[str, list[torch.Tensor]], key: str
    ) -> dict[str, list[torch.Tensor]]:
        ppo_loss_dict = self._compute_ppo_loss(minibatch, key)
        self.actor_optimizers[key].zero_grad()
        self.critic_optimizers[key].zero_grad()
        loss_total = ppo_loss_dict["actor_loss"] + ppo_loss_dict["critic_loss"]
        nonfinite = (~torch.isfinite(loss_total.detach())).to(torch.int32)
        if self.is_multi_gpu:
            # Every rank must take the same branch before gradient reduction.
            torch.distributed.all_reduce(nonfinite, op=torch.distributed.ReduceOp.MAX)
        if nonfinite:
            logger.warning(
                f"[PPO-MA] Non-finite loss for {key} (actor+critic); skipping optimizer step for this minibatch."
            )
            return metric_samples
        loss_total.backward()
        if self.is_multi_gpu:
            self._reduce_parameters(key)
        nn.utils.clip_grad_norm_(self.actors[key].parameters(), self.config.max_grad_norm)
        nn.utils.clip_grad_norm_(self.critics[key].parameters(), self.config.max_grad_norm)
        finite_grads = [
            torch.isfinite(p.grad).all()
            for p in itertools.chain(self.actors[key].parameters(), self.critics[key].parameters())
            if p.grad is not None
        ]
        if finite_grads and not torch.stack(finite_grads).all():
            logger.warning(
                f"[PPO-MA] Non-finite gradients for {key}; skipping optimizer step for this minibatch."
            )
            self.actor_optimizers[key].zero_grad()
            self.critic_optimizers[key].zero_grad()
            return metric_samples
        self.actor_optimizers[key].step()
        self.critic_optimizers[key].step()

        for name, value in ppo_loss_dict.items():
            if name not in ("actor_loss", "critic_loss"):
                metric = f"{_PPO_METRIC_NAMES.get(name, name)}_{key}"
                metric_samples.setdefault(metric, []).append(value.detach())
        return metric_samples

    def _compute_ppo_loss(self, minibatch: MAMinibatch, key: str) -> dict[str, Any]:
        actions_batch = minibatch["actions"]
        target_values_batch = minibatch["values"]
        advantages_batch = minibatch["advantages"]
        returns_batch = minibatch["returns"]
        old_actions_log_prob_batch = minibatch["actions_log_prob"]
        old_mu_batch = minibatch["action_mean"]
        old_sigma_batch = minibatch["action_sigma"]

        original_batch_size = actions_batch.shape[0]
        obs_list_a = self.actor_obs_keys[key]
        obs_list_c = self.critic_obs_keys[key]

        if self.use_symmetry:
            actor_obs = self.symmetry_utils.augment_observations(
                obs=minibatch["actor_obs"], env=self.env, obs_list=obs_list_a
            )
            critic_obs = self.symmetry_utils.augment_observations(
                obs=minibatch["critic_obs"], env=self.env, obs_list=obs_list_c
            )
            actions_batch = self.symmetry_utils.augment_actions(actions=actions_batch, body_key=key)
            num_aug = int(actor_obs.shape[0] / original_batch_size)
            old_actions_log_prob_batch = old_actions_log_prob_batch.repeat(num_aug, 1)
            target_values_batch = target_values_batch.repeat(num_aug, 1)
            advantages_batch = advantages_batch.repeat(num_aug, 1)
            returns_batch = returns_batch.repeat(num_aug, 1)
        else:
            actor_obs = minibatch["actor_obs"]
            critic_obs = minibatch["critic_obs"]

        actor = self.actors[key]
        critic = self.critics[key]
        actor.act({"actor_obs": actor_obs})
        value_batch = critic.evaluate({"critic_obs": critic_obs})
        actions_log_prob_batch = actor.get_actions_log_prob(actions_batch)
        action_mean = actor.action_mean
        mu_batch = action_mean[:original_batch_size]
        sigma_batch = actor.action_std[:original_batch_size]
        entropy_batch = actor.entropy[:original_batch_size]

        kl_mean = torch.tensor(0.0, device=self.device)
        if self.config.desired_kl is not None and self.config.schedule == "adaptive":
            kl_mean = self._compute_kl_div(old_mu_batch, old_sigma_batch, mu_batch, sigma_batch)
            self._update_learning_rate(kl_mean, key)

        log_ratio = actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch)
        log_ratio = torch.clamp(log_ratio, -_PPO_LOG_RATIO_CLAMP, _PPO_LOG_RATIO_CLAMP)
        ratio = torch.exp(log_ratio)
        surrogate = -torch.squeeze(advantages_batch) * ratio
        surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
            ratio, 1.0 - self.config.clip_param, 1.0 + self.config.clip_param
        )
        surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

        value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
            -self.config.clip_param, self.config.clip_param
        )
        value_losses = (value_batch - returns_batch).pow(2)
        value_losses_clipped = (value_clipped - returns_batch).pow(2)
        value_loss = torch.max(value_losses, value_losses_clipped).mean()

        symmetry_actor_loss = torch.tensor(0.0, device=self.device)
        symmetry_critic_loss = torch.tensor(0.0, device=self.device)
        if self.use_symmetry and (self.config.symmetry_actor_coef > 0.0 or self.config.symmetry_critic_coef > 0.0):
            # The released actors produce the same mean in both passes. Keep
            # act() above so training still draws the same policy sample.
            if self._reuse_symmetry_actor_mean[key] and not actor_obs.requires_grad:
                mean_actions_batch = action_mean
            else:
                mean_actions_batch = actor.act_inference({"actor_obs": actor_obs.detach().clone()})
            m0, m1 = mean_actions_batch[:original_batch_size], mean_actions_batch[original_batch_size:]
            sym_a = self.symmetry_utils.augment_actions(actions=m0, body_key=key)[original_batch_size:]
            symmetry_actor_loss = F.mse_loss(m1, sym_a)
            symmetry_critic_loss = F.mse_loss(
                value_batch[:original_batch_size],
                value_batch[original_batch_size:],
            )

        entropy_loss = entropy_batch.mean()
        actor_loss = (
            surrogate_loss
            - self.config.entropy_coef * entropy_loss
            + self.config.symmetry_actor_coef * symmetry_actor_loss
        )
        critic_loss = self.config.value_loss_coef * value_loss + self.config.symmetry_critic_coef * symmetry_critic_loss

        return {
            "actor_loss": actor_loss,
            "critic_loss": critic_loss,
            "symmetry_actor_loss": symmetry_actor_loss,
            "symmetry_critic_loss": symmetry_critic_loss,
            "value_loss": value_loss,
            "surrogate_loss": surrogate_loss,
            "entropy_loss": entropy_loss,
            "kl_mean": kl_mean,
        }

    def _compute_kl_div(self, old_mu_batch, old_sigma_batch, mu_batch, sigma_batch) -> torch.Tensor:
        with torch.inference_mode():
            old_sigma_batch = torch.clamp(old_sigma_batch, min=_KL_SIGMA_EPS)
            sigma_batch = torch.clamp(sigma_batch, min=_KL_SIGMA_EPS)
            old_dist = Normal(old_mu_batch, old_sigma_batch)
            new_dist = Normal(mu_batch, sigma_batch)
            kl = kl_divergence(old_dist, new_dist).sum(-1)
            kl_mean = torch.mean(kl)
            if self.is_multi_gpu:
                torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                kl_mean /= self.gpu_world_size
        return kl_mean

    def _update_learning_rate(self, kl_mean: torch.Tensor, key: str) -> None:
        if kl_mean > self.config.desired_kl * 2.0:
            self.actor_learning_rates[key] = max(
                self.min_actor_learning_rates[key], self.actor_learning_rates[key] / 1.5
            )
            self.critic_learning_rates[key] = max(
                self.min_critic_learning_rates[key], self.critic_learning_rates[key] / 1.5
            )
        elif kl_mean < self.config.desired_kl / 2.0 and kl_mean > 0.0:
            self.actor_learning_rates[key] = min(
                self.max_actor_learning_rates[key], self.actor_learning_rates[key] * 1.5
            )
            self.critic_learning_rates[key] = min(
                self.max_critic_learning_rates[key], self.critic_learning_rates[key] * 1.5
            )

        # Broadcast rank-0 LR to all ranks so each body-part's adaptive schedule stays
        # identical across workers even under non-deterministic reductions.
        if self.is_multi_gpu:
            lr_tensor = torch.tensor(
                [self.actor_learning_rates[key], self.critic_learning_rates[key]],
                device=self.device,
                dtype=torch.float,
            )
            torch.distributed.broadcast(lr_tensor, src=0)
            self.actor_learning_rates[key] = float(lr_tensor[0].item())
            self.critic_learning_rates[key] = float(lr_tensor[1].item())

        for pg in self.actor_optimizers[key].param_groups:
            pg["lr"] = self.actor_learning_rates[key]
        for pg in self.critic_optimizers[key].param_groups:
            pg["lr"] = self.critic_learning_rates[key]

    def _reduce_parameters(self, key: str) -> None:
        grads = [
            param.grad.view(-1)
            for model in [self.actors[key], self.critics[key]]
            for param in model.parameters()
            if param.grad is not None
        ]
        if not grads:
            return
        all_grads = torch.cat(grads)
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size
        offset = 0
        for model in [self.actors[key], self.critics[key]]:
            for param in model.parameters():
                if param.grad is not None:
                    n = param.numel()
                    param.grad.data.copy_(all_grads[offset : offset + n].view_as(param.grad))
                    offset += n

    def load(self, ckpt_path: Path | None) -> dict | None:
        if ckpt_path is None:
            return None
        logger.info(f"Loading checkpoint from {ckpt_path}")
        loaded = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        for key in self.keys:
            self.actors[key].load_state_dict(loaded["actor_model_state_dict"][key])
            self.critics[key].load_state_dict(loaded["critic_model_state_dict"][key])
        if self.config.load_optimizer:
            for key in self.keys:
                self.actor_optimizers[key].load_state_dict(loaded["actor_optimizer_state_dict"][key])
                self.critic_optimizers[key].load_state_dict(loaded["critic_optimizer_state_dict"][key])
                self.actor_learning_rates[key] = loaded["actor_optimizer_state_dict"][key]["param_groups"][0]["lr"]
                self.critic_learning_rates[key] = loaded["critic_optimizer_state_dict"][key]["param_groups"][0]["lr"]
        self.current_learning_iteration = loaded["iter"]
        if loaded.get("env_state"):
            self.env.load_checkpoint_state(loaded["env_state"])
        return loaded.get("infos")

    def save(self, path: Path, infos=None) -> None:
        d: dict[str, Any] = {
            "actor_model_state_dict": {k: self.actors[k].state_dict() for k in self.keys},
            "critic_model_state_dict": {k: self.critics[k].state_dict() for k in self.keys},
            "actor_optimizer_state_dict": {k: self.actor_optimizers[k].state_dict() for k in self.keys},
            "critic_optimizer_state_dict": {k: self.critic_optimizers[k].state_dict() for k in self.keys},
            "iter": self.current_learning_iteration,
            "infos": infos,
        }
        d.update(self._checkpoint_metadata())
        d["env_state"] = self.env.get_checkpoint_state()
        save_checkpoint(d, path)

    def _checkpoint_metadata(self):
        return {
            "experiment_config": self.experiment_config,
            "iteration": self.current_learning_iteration,
        }

    def _post_epoch_logging(self, it: int, loss_dict: dict[str, float]) -> None:
        extra = {
            "Policy": {f"mean_noise_std_{k}": self.actors[k].std.mean().item() for k in self.keys},
        }
        for k in self.keys:
            loss_dict[f"actor_learning_rate_{k}"] = self.actor_learning_rates[k]
            loss_dict[f"critic_learning_rate_{k}"] = self.critic_learning_rates[k]
        self.logging_helper.post_epoch_logging(it=it, loss_dict=loss_dict, extra_log_dicts=extra)

    def get_inference_policy(self, device: str | None = None):
        for k in self.keys:
            self.actors[k].eval()
            if device is not None:
                self.actors[k].to(device)

        def policy(actor_obs_by_key: dict[str, torch.Tensor]) -> torch.Tensor:
            return mean_actions(self.actors, self.keys, actor_obs_by_key)

        return policy
