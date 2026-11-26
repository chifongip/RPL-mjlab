"""Local PPO-MA metrics with a rank-zero TensorBoard writer."""

import logging
from collections import deque
from contextlib import contextmanager
from statistics import mean
from time import perf_counter

import torch
from torch.utils.tensorboard import SummaryWriter

logger = logging.getLogger(__name__)


class TrainingLog:
    def __init__(self, log_dir, *, device, num_envs, num_steps, world_size):
        self.writer = SummaryWriter(log_dir=str(log_dir), flush_secs=10) if log_dir is not None else None
        self.frames_per_iteration = num_envs * num_steps * world_size
        self.collection_time = 0.0
        self.learn_time = 0.0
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

    def update_episode_stats(self, rewards, dones, _infos):
        self.reward_sum.add_(rewards)
        self.episode_length.add_(1)
        ended = dones.nonzero(as_tuple=True)[0]
        if ended.numel():
            self.recent_rewards.extend(self.reward_sum[ended].tolist())
            self.recent_lengths.extend(self.episode_length[ended].tolist())
            self.reward_sum[ended] = 0
            self.episode_length[ended] = 0

    def post_epoch_logging(self, *, it, loss_dict, extra_log_dicts):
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
        for group, values in metrics.items():
            for name, value in values.items():
                self.writer.add_scalar(f"{group}/{name}", value, it)
        logger.info("Iteration %d | %.0f transitions/s | %s", it, fps, " ".join(
            f"{key}={value:.5g}" for key, value in loss_dict.items()
        ))

    def close(self):
        if self.writer is not None:
            self.writer.close()
