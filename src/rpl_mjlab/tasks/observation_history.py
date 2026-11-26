"""Time-major RPL observations with episode-local sampling counters."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class HistoryCfg:
    length: int
    interval: int = 1
    retain_on_reset: bool = True


class ObservationHistory:
    """Buffer sorted, flat observation terms as a complete frame per world."""

    def __init__(self, cfg, terms, num_envs, device):
        self.cfg = cfg
        self.terms = tuple(sorted(terms))
        self.frames = torch.zeros(num_envs, cfg.length, sum(terms.values()), device=device)
        self.counter = torch.zeros(num_envs, dtype=torch.long, device=device)

    def reset(self, env_ids):
        self.counter[env_ids] = 0
        if not self.cfg.retain_on_reset:
            self.frames[env_ids] = 0

    def compute(self, terms, *, advance, env_ids=None):
        frame = torch.cat([terms[name] for name in self.terms], dim=1)
        due = self.counter % self.cfg.interval == 0
        if env_ids is not None:
            selected = torch.zeros_like(due)
            selected[env_ids] = True
            due &= selected
        shifted = torch.cat((self.frames[:, 1:], frame[:, None, :]), dim=1)
        frames = torch.where(due[:, None, None], shifted, self.frames)
        if advance:
            self.frames.copy_(frames)
            if env_ids is None:
                self.counter += 1
            else:
                self.counter[env_ids] += 1
        return frames.flatten(1)
