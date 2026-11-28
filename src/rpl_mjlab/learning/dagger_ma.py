"""Terrain-routed DAgger-MA for the released depth-only student preset."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from torch import nn

from rpl_mjlab._vendor.holosoma.ppo.dagger_loss import compute_per_terrain_loss
from rpl_mjlab._vendor.holosoma.ppo.data_utils import RolloutStorage
from rpl_mjlab.learning.artifacts import export_policy, save_checkpoint
from rpl_mjlab.learning.logging import TrainingLog
from rpl_mjlab.learning.teachers import load_teacher_weights, make_dagger_actor
from rpl_mjlab.tasks.observations import terrain_routes

logger = logging.getLogger(__name__)


class DAggerMultiActorMoE:
    def __init__(self, env, preset, teacher_paths, output: Path | None, metadata, rank=0, world_size=1):
        self.env = env
        self.device = env.device
        self.config = preset["algo"]
        self.keys = tuple(self.config["body_keys"])
        self.terrain_types = tuple(preset["routes"])
        self.terrain_proportions = list(preset["routes"].values())
        route_ids, route_names = terrain_routes(env.task)
        if tuple(route_names) != self.terrain_types or tuple(teacher_paths) != self.terrain_types:
            raise ValueError("The terrain atlas and checkpoints must follow the released MoE order")
        # The RPL curriculum changes a world's terrain level but keeps its column.
        self.teacher_route_rows = {
            route: (route_ids == route).nonzero(as_tuple=True)[0]
            for route in range(len(self.terrain_types))
        }
        self.command_ranges = preset["command_ranges"]
        self.teacher_paths = teacher_paths
        self.output = output
        self.metadata = metadata
        self.is_main_process = rank == 0
        self.world_size = world_size
        self.iteration = 0
        self.env.reset_all()

    def setup(self):
        self.actors = {}
        self.teachers = {}
        self.obs_keys = {}
        self.storages = {}
        for key in self.keys:
            names = getattr(self.env.robot_config, "lower_dof_names" if key == "lower_body" else "upper_dof_names")
            num_actions = len(names)
            modules = self.config["module_dict"]
            actor_cfg = modules[f"actor_{key}"]
            teacher_cfg = modules[f"actor_teacher_{key}"]
            teacher_cfg["layer_config"]["terrain_types"] = list(self.terrain_types)
            teacher_cfg["layer_config"]["terrain_proportions"] = self.terrain_proportions
            noise_std = self.config[f"init_noise_std_{key}"]
            self.actors[key] = make_dagger_actor(self.env, actor_cfg, num_actions, noise_std)
            self.teachers[key] = make_dagger_actor(self.env, teacher_cfg, num_actions, noise_std)
            self.obs_keys[key] = {
                "actor_obs": actor_cfg["input_dim"],
                "actor_teacher_obs": teacher_cfg["input_dim"],
                "critic_obs": modules[f"critic_{key}"]["input_dim"],
            }
        load_teacher_weights(self.teachers, self.teacher_paths)
        if self.world_size > 1:
            for key in self.keys:
                for model in (self.actors[key], self.teachers[key]):
                    for param in model.parameters():
                        torch.distributed.broadcast(param.data, src=0)

        config = self.config
        self.optimizers = {
            key: torch.optim.Adam(model.parameters(), lr=config["actor_learning_rate"],
                                  weight_decay=config["actor_optimizer"]["weight_decay"])
            for key, model in self.actors.items()
        }
        self.schedulers = {}
        if config.get("use_scheduler", True):
            self.schedulers = {
                key: torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=config["num_scheduler_iterations"], **config["scheduler_params"]
                )
                for key, opt in self.optimizers.items()
            }
        warmup = config["warmup_params"]
        self.warmup = {}
        if config.get("use_warmup", True) and warmup["warmup_steps"] > 0:
            self.warmup = {
                key: torch.optim.lr_scheduler.LinearLR(
                    opt, start_factor=warmup["warmup_start_factor"], end_factor=warmup["warmup_end_factor"],
                    total_iters=warmup["warmup_steps"],
                )
                for key, opt in self.optimizers.items()
            }
        for key in self.keys:
            storage = RolloutStorage(self.env.num_envs, config["num_steps_per_env"], device=self.device)
            for name, groups in self.obs_keys[key].items():
                storage.register(name, (sum(self.env.observation_dims[group] for group in groups),))
            num_actions = self.actors[key].std.numel()
            storage.register("actions", (num_actions,))
            storage.register("actions_teacher", (num_actions,))
            storage.register("rewards", (1,))
            storage.register("dones", (1,), dtype=torch.bool)
            storage.register("route_obs", (1,))
            self.storages[key] = storage
            logger.info("%s observation groups %s", key, self.obs_keys[key])

    def _multi_actor_rollout_step(self, observations):
        route = observations[self.config["route_obs_name"]]
        route_rows = getattr(self, "teacher_route_rows", None)
        data = {}
        for key in self.keys:
            body = {
                name: torch.cat([observations[group] for group in groups], dim=1)
                for name, groups in self.obs_keys[key].items()
            }
            body["actions"] = self.actors[key].act({"actor_obs": body["actor_obs"]})
            body["actions_teacher"] = self.teachers[key].act({
                "actor_obs": body["actor_teacher_obs"], "route_obs": route, "route_rows": route_rows,
            })
            body["route_obs"] = route
            data[key] = body
        return data

    @torch.inference_mode()
    def _rollout_step(self, observations, log):
        for _ in range(self.config["num_steps_per_env"]):
            data = self._multi_actor_rollout_step(observations)
            actions = torch.cat([data[key]["actions"] for key in self.keys], dim=1)
            observations, total, dones, extras = self.env.step({"actions": actions})
            for key in self.keys:
                data[key]["rewards"] = extras["rewards_ma"][key].view(-1, 1)
                data[key]["dones"] = dones.view(-1, 1)
                self.storages[key].add(**data[key])
                self.actors[key].reset(dones)
                self.teachers[key].reset(dones)
            if self.is_main_process:
                log.update_episode_stats(total, dones, extras)
        return observations

    def _update_dagger(self, batch, key):
        actor = self.actors[key]
        actor.act(batch)
        loss, breakdown = compute_per_terrain_loss(
            actor.action_mean, batch["actions_teacher"], batch["route_obs"], self.config["loss_types"][key],
        )
        optimizer = self.optimizers[key]
        optimizer.zero_grad()
        (self.config["bc_loss_coef"] * loss).backward()
        if self.world_size > 1:
            grads = [p.grad.view(-1) for p in actor.parameters() if p.grad is not None]
            flat = torch.cat(grads)
            torch.distributed.all_reduce(flat, op=torch.distributed.ReduceOp.SUM)
            flat /= self.world_size
            for grad, mean_grad in zip(grads, flat.split([g.numel() for g in grads]), strict=True):
                grad.copy_(mean_grad)
        nn.utils.clip_grad_norm_(actor.parameters(), self.config["max_grad_norm"])
        optimizer.step()
        return loss.item(), breakdown

    def _training_step(self):
        metrics = {}
        minibatches = self.config["num_mini_batches"]
        epochs = self.config["num_learning_epochs"]
        for key in self.keys:
            storage = self.storages[key]
            total = 0.0
            terrain_totals = [0.0] * len(self.terrain_types)
            terrain_counts = [0] * len(self.terrain_types)
            for batch in storage.mini_batch_generator(minibatches, epochs):
                loss, per_terrain = self._update_dagger(batch, key)
                total += loss
                for index, value in per_terrain.items():
                    terrain_totals[index] += value
                    terrain_counts[index] += 1
            metrics[f"BC_{key}"] = total / (epochs * minibatches)
            for index, name in enumerate(self.terrain_types):
                metrics[f"BC_{key}_{name}"] = terrain_totals[index] / max(1, terrain_counts[index])
            storage.clear()
        return metrics

    def learn(self):
        config = self.config
        log = TrainingLog(
            self.output, device=self.device, num_envs=self.env.num_envs,
            num_steps=config["num_steps_per_env"], world_size=self.world_size,
            log_raw_episode=config["log_raw_episode"],
        )
        try:
            for actor in self.actors.values():
                actor.train()
            observations = self.env.reset_all()
            if config["init_at_random_ep_len"]:
                self.env.episode_length_buf = torch.randint_like(
                    self.env.episode_length_buf, high=int(self.env.max_episode_length)
                )
            for it in range(self.iteration, self.iteration + config["num_learning_iterations"]):
                self.iteration = it
                with log.record_collection_time():
                    observations = self._rollout_step(observations, log)
                with log.record_learn_time():
                    loss = self._training_step()
                for key in self.keys:
                    if self.warmup and it < config["warmup_params"]["warmup_steps"]:
                        self.warmup[key].step()
                    elif self.schedulers and it < config["num_scheduler_iterations"]:
                        self.schedulers[key].step()
                    loss[f"actor_learning_rate_{key}"] = self.optimizers[key].param_groups[0]["lr"]
                if self.is_main_process:
                    log.post_epoch_logging(it=it, loss_dict=loss, extra_log_dicts={})
                    if it % config["save_interval"] == 0:
                        self.save()
            if self.is_main_process and self.iteration % config["save_interval"]:
                self.save()
        finally:
            log.close()

    def load(self, path):
        if path is None:
            return
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        for key in self.keys:
            self.actors[key].load_state_dict(checkpoint["actor_model_state_dict"][key])
        if self.config.get("load_optimizer", True):
            for key in self.keys:
                self.optimizers[key].load_state_dict(checkpoint["actor_optimizer_state_dict"][key])
        self.iteration = checkpoint["iter"]
        if checkpoint.get("env_state"):
            self.env.load_checkpoint_state(checkpoint["env_state"])

    def save(self):
        path = self.output / f"model_{self.iteration:05d}.pt"
        metadata = {"experiment_config": self.metadata, "iteration": self.iteration}
        save_checkpoint({
            "actor_model_state_dict": {key: model.state_dict() for key, model in self.actors.items()},
            "actor_optimizer_state_dict": {key: opt.state_dict() for key, opt in self.optimizers.items()},
            "iter": self.iteration,
            "infos": None,
            "env_state": self.env.get_checkpoint_state(),
            **metadata,
        }, path)
        for actor in self.actors.values():
            actor.eval()
        try:
            dims = {
                key: sum(self.env.observation_dims[group] for group in self.obs_keys[key]["actor_obs"])
                for key in self.keys
            }
            export_policy(path.with_suffix(".onnx"), self.actors, self.keys, dims, self.device,
                          metadata, policy="dagger_ma", opset=14, command_ranges=self.command_ranges)
        finally:
            for actor in self.actors.values():
                actor.train()
        logger.info("Saved %s and %s", path.name, path.with_suffix(".onnx").name)
