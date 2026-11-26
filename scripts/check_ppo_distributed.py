"""Check that one non-finite PPO-MA loss skips the minibatch on every rank."""

from types import SimpleNamespace

import torch
import torch.distributed as dist

from rpl_mjlab.learning.ppo_ma import PPOMultiActorCritic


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

        def losses(batch, _key):
            actor_loss = actor.weight.sum()
            critic_loss = critic.weight.sum()
            if batch["inject_nonfinite"] and rank == 1:
                actor_loss = actor_loss * torch.nan
            return dict(
                actor_loss=actor_loss, critic_loss=critic_loss, value_loss=critic_loss,
                surrogate_loss=actor_loss, entropy_loss=actor_loss, kl_mean=actor_loss,
            )

        trainer._compute_ppo_loss = losses
        assert trainer._update_algo_step({"inject_nonfinite": True}, {}, key) == {}
        assert actor.weight.item() == critic.weight.item() == 1.0
        assert trainer._update_algo_step({"inject_nonfinite": False}, {}, key)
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
