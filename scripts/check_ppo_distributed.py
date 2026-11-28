"""Check that non-finite PPO-MA losses and gradients skip updates on every rank."""

from types import SimpleNamespace

import torch
import torch.distributed as dist
from mjlab.managers.reward_manager import RewardTermCfg

from rpl_mjlab.learning.ppo_ma import PPOMultiActorCritic
from rpl_mjlab.tasks.reward_manager import RplRewardManager


def main() -> None:
    dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        trainer = PPOMultiActorCritic.__new__(PPOMultiActorCritic)
        trainer.is_multi_gpu = True
        trainer.device = "cpu"
        trainer.gpu_world_size = dist.get_world_size()
        trainer.config = SimpleNamespace(max_grad_norm=1.0)
        key = "lower_body"
        actor = torch.nn.Linear(1, 1, bias=False)
        critic = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            actor.weight.fill_(1)
            critic.weight.fill_(1)
        trainer.actors = {key: actor}
        trainer.critics = {key: critic}
        trainer.actor_optimizers = {key: torch.optim.AdamW(actor.parameters(), lr=0.1)}
        trainer.critic_optimizers = {key: torch.optim.AdamW(critic.parameters(), lr=0.1)}
        env = SimpleNamespace(num_envs=1, device="cpu", scene={}, reward=0.0)
        manager = RplRewardManager({
            "probe": RewardTermCfg(func=lambda env: torch.tensor([env.reward]), weight=1.0)
        }, env)

        def losses(batch, _key):
            actor_loss = actor.weight.sum() + batch["reward"].sum()
            critic_loss = critic.weight.sum()
            return dict(
                actor_loss=actor_loss, critic_loss=critic_loss, value_loss=critic_loss,
                surrogate_loss=actor_loss, entropy_loss=actor_loss, kl_mean=actor_loss,
            )

        trainer._compute_ppo_loss = losses
        for invalid in (torch.nan, torch.inf, -torch.inf):
            env.reward = invalid if rank == 1 else 0.0
            manager.compute(0.02)
            reward = manager.term_rewards[:, 0]
            assert torch.isfinite(reward).all().item() == (rank != 1)
            assert trainer._update_algo_step({"reward": reward}, {}, key) == {}
        assert actor.weight.item() == critic.weight.item() == 1.0
        env.reward = 0.0
        manager.compute(0.02)

        def losses_with_invalid_gradient(batch, key):
            result = losses(batch, key)
            if rank == 1:
                # sqrt(0) is finite, but its gradient is infinite.
                result["actor_loss"] += (actor.weight.sum() - 1.0).sqrt()
            return result

        trainer._compute_ppo_loss = losses_with_invalid_gradient
        assert trainer._update_algo_step({"reward": manager.term_rewards[:, 0]}, {}, key) == {}
        assert actor.weight.item() == critic.weight.item() == 1.0
        assert not trainer.actor_optimizers[key].state
        assert not trainer.critic_optimizers[key].state

        trainer._compute_ppo_loss = losses
        assert trainer._update_algo_step({"reward": manager.term_rewards[:, 0]}, {}, key)
        params = torch.stack((actor.weight.detach(), critic.weight.detach()))
        assert (params < 1).all()
        other = params.clone()
        dist.broadcast(other, src=0)
        torch.testing.assert_close(params, other, rtol=0, atol=0)
        print(f"rank {rank}: both optimizers skipped together, then updated identically", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
