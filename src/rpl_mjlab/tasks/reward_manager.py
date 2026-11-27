"""Accumulate the released RPL rewards and completed-episode diagnostics."""

from dataclasses import dataclass

import torch
from mjlab.managers.reward_manager import RewardManager


@dataclass(frozen=True)
class EpisodeRewardStats:
    """Reward sums per finished world and term, divided by the episode duration limit."""

    terms: tuple[str, ...]
    weighted: torch.Tensor
    raw: torch.Tensor


class RplRewardManager(RewardManager):
    """Keep non-finite terms intact so PPO applies its loss guard."""

    def __init__(self, cfg, env, *, scale_by_dt=True):
        super().__init__(cfg, env, scale_by_dt=scale_by_dt)
        self._weighted_episode_sums = torch.zeros_like(self._step_reward)
        self._raw_episode_sums = torch.zeros_like(self._step_reward)
        self._episode_sums = dict(zip(self.active_terms, self._weighted_episode_sums.unbind(1), strict=True))
        # Holosoma omits terms whose configured weights start at zero.
        self._enabled_columns = [i for i, cfg in enumerate(self._term_cfgs) if cfg.weight != 0.0]
        self._enabled_terms = tuple(self.active_terms[i] for i in self._enabled_columns)
        self.completed_episodes: EpisodeRewardStats | None = None

    @property
    def term_rewards(self):
        """Return weighted, time-scaled rewards for the last control step."""
        return self._step_reward

    def compute(self, dt):
        self._reward_buf.zero_()
        self._scale = dt if self._scale_by_dt else 1.0
        for index, name in zip(self._enabled_columns, self._enabled_terms, strict=True):
            cfg = self._term_cfgs[index]
            raw = cfg.func(self._env, **cfg.params)
            self._check_term_shape(name, raw)
            weighted = raw * cfg.weight * self._scale
            self._step_reward[:, index] = weighted
            self._reward_buf.add_(weighted)
            self._raw_episode_sums[:, index].add_(raw)
        self._weighted_episode_sums.add_(self._step_reward)
        return self._reward_buf

    def reset(self, env_ids=None):
        rows = slice(None) if env_ids is None else env_ids
        seconds = self._env.max_episode_length_s
        weighted = self._weighted_episode_sums[rows] / seconds
        raw = self._raw_episode_sums[rows] / seconds
        self.completed_episodes = EpisodeRewardStats(
            self._enabled_terms, weighted[:, self._enabled_columns], raw[:, self._enabled_columns]
        )
        self._weighted_episode_sums[rows] = 0.0
        self._raw_episode_sums[rows] = 0.0
        for cfg in self._class_term_cfgs:
            cfg.func.reset(env_ids=rows)
        # Keep MJLab's per-reset scalar summaries available to its viewers.
        means = weighted.mean(dim=0)
        return {f"Episode_Reward/{name}": value for name, value in zip(self.active_terms, means, strict=True)}

    def get_active_iterable_terms(self, env_idx):
        rates = (self._step_reward[env_idx] / self._scale).tolist()
        return [(name, [rate]) for name, rate in zip(self.active_terms, rates, strict=True)]
