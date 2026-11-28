"""RPL training diagnostics with a rank-zero TensorBoard writer."""

import logging
from collections import defaultdict, deque
from contextlib import contextmanager
from statistics import mean
from time import perf_counter

import torch
from torch.utils.tensorboard import SummaryWriter

logger = logging.getLogger(__name__)


class TrainingLog:
    def __init__(self, log_dir, *, device, num_envs, num_steps, world_size, log_raw_episode=False):
        self.writer = SummaryWriter(log_dir=str(log_dir), flush_secs=10) if log_dir is not None else None
        self.frames_per_iteration = num_envs * num_steps * world_size
        self.collection_time = 0.0
        self.learn_time = 0.0
        self.log_raw_episode = log_raw_episode
        self._env_metrics = defaultdict(list)
        self._episode_sums = defaultdict(list)
        self._completed_episodes = []
        self._episode_count = 0
        self._reward_names = ()
        if self.writer is not None:
            self.reward_sum = torch.zeros(num_envs, device=device)
            self.episode_length = torch.zeros(num_envs, device=device)
            self.recent_rewards = deque(maxlen=100)
            self.recent_lengths = deque(maxlen=100)

    @contextmanager
    def record_collection_time(self):
        start = perf_counter()
        yield
        self.collection_time = perf_counter() - start

    @contextmanager
    def record_learn_time(self):
        start = perf_counter()
        yield
        self.learn_time = perf_counter() - start

    def update_episode_stats(self, rewards, dones, infos):
        self.reward_sum.add_(rewards)
        self.episode_length.add_(1)
        ended = infos.get("reset_ids")
        if ended is None:
            ended = dones.nonzero(as_tuple=True)[0]
        if ended.numel():
            self._completed_episodes.append(
                torch.stack((self.reward_sum[ended], self.episode_length[ended]), dim=1)
            )
            self.reward_sum[ended] = 0
            self.episode_length[ended] = 0
        for name, value in infos.get("to_log", {}).items():
            self._env_metrics[name].append(value)
        batch = infos.get("rpl_reward_episodes")
        if batch is not None and batch.weighted.shape[0]:
            self._reward_names = batch.terms
            self._episode_count += batch.weighted.shape[0]
            self._episode_sums["Episode"].append(batch.weighted.sum(dim=0))
            if self.log_raw_episode:
                self._episode_sums["RawEpisode"].append(batch.raw.sum(dim=0))

    def post_epoch_logging(self, *, it, loss_dict, extra_log_dicts):
        if self._completed_episodes:
            recent = torch.cat(self._completed_episodes)[-self.recent_rewards.maxlen:]
            for reward, length in recent.tolist():
                self.recent_rewards.append(reward)
                self.recent_lengths.append(length)
            self._completed_episodes.clear()
        fps = self.frames_per_iteration / (self.collection_time + self.learn_time)
        metrics = {
            "Loss": loss_dict,
            "Perf": {
                "total_fps": fps,
                "collection_time": self.collection_time,
                "learning_time": self.learn_time,
            },
            **extra_log_dicts,
        }
        if self.recent_rewards:
            metrics["Train"] = {
                "mean_reward": mean(self.recent_rewards),
                "mean_episode_length": mean(self.recent_lengths),
            }
        if self._env_metrics:
            metrics["Env"] = {
                name: torch.stack(values).mean().item() if isinstance(values[0], torch.Tensor) else mean(values)
                for name, values in self._env_metrics.items()
            }
        for group, sums in self._episode_sums.items():
            prefix = "rew_" if group == "Episode" else "raw_rew_"
            averages = (torch.stack(sums).sum(dim=0) / self._episode_count).tolist()
            metrics[group] = {prefix + name: avg for name, avg in zip(self._reward_names, averages, strict=True)}
        for group, values in metrics.items():
            for name, value in values.items():
                self.writer.add_scalar(f"{group}/{name}", value, it)
        self._env_metrics.clear()
        self._episode_sums.clear()
        self._episode_count = 0
        logger.info("Iteration %d | %.0f transitions/s | %s", it, fps, " ".join(
            f"{key}={value:.5g}" for key, value in loss_dict.items()
        ))

    def close(self):
        if self.writer is not None:
            self.writer.close()
