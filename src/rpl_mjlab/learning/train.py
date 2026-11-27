"""Train a released RPL expert with the local MJLab task."""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime
from pathlib import Path

import torch
import torch.distributed as dist

from rpl_mjlab.learning.environment import ExpertEnv, make_expert_task_cfg
from rpl_mjlab.learning.ppo_ma import PPOMultiActorCritic
from rpl_mjlab.learning.presets import EXPERTS, expert_algorithm_settings, make_ppo_config
from rpl_mjlab.tasks.environment import RplEnv

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=EXPERTS)
    parser.add_argument("--device", default="cuda", help="cpu, cuda, or cuda:N for a single rank")
    parser.add_argument("--num-envs", type=int, help="Total worlds across ranks (default is the released preset)")
    parser.add_argument("--iterations", type=int, help="Updates to run (default is the released preset)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path, help="New output directory")
    parser.add_argument("--resume", type=Path, help="Local PPO-MA .pt checkpoint")
    parser.add_argument("--log-raw-episode", action="store_true", help="Log unweighted episode rewards")
    args = parser.parse_args()

    preset = EXPERTS[args.profile]
    settings = expert_algorithm_settings()
    if args.log_raw_episode:
        settings["log_raw_episode"] = True
    if args.iterations is not None:
        settings["num_learning_iterations"] = args.iterations
    if settings["num_learning_iterations"] < 1:
        parser.error("--iterations must be positive")
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    total_envs = args.num_envs if args.num_envs is not None else preset["num_envs"]
    if total_envs < world_size:
        parser.error("--num-envs must provide at least one world per rank")
    num_envs = total_envs // world_size
    if num_envs * settings["num_steps_per_env"] % settings["num_mini_batches"]:
        parser.error("Each rank's rollout must divide evenly into PPO minibatches")
    seed = args.seed if args.seed is not None else preset["seed"]
    if not 0 <= seed <= 2**32 - world_size:
        parser.error("--seed and its largest rank offset must fit in uint32")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("Training supports CPU and CUDA devices")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable in the local MJLab environment")
        if world_size > 1:
            if device.index is not None:
                parser.error("Use --device cuda with torchrun to select devices by LOCAL_RANK")
            device = torch.device("cuda", local_rank)
        elif device.index is None:
            device = torch.device("cuda", 0)
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = True

    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s [rank {rank}] %(message)s")
    if world_size > 1:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    try:
        _train(args, preset, settings, device, seed, rank, world_size, num_envs, total_envs)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _train(args, preset, settings, device, seed, rank, world_size, num_envs, total_envs):
    metadata = {
        "profile": args.profile,
        "terrain": "Simplified",
        "simulator": "mjlab",
        "training": {
            "name": preset["name"],
            "seed": seed,
            "requested_total_num_envs": total_envs,
            "total_num_envs": num_envs * world_size,
            "num_envs": num_envs,
            "world_size": world_size,
            "device": device.type,
            "checkpoint": str(args.resume) if args.resume is not None else None,
        },
        "algo": {"config": settings},
    }
    output = args.output
    # Only rank zero writes artifacts or creates a run directory.
    if rank == 0:
        if output is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            output = Path("logs") / "ppo_ma" / args.profile / timestamp
        output.mkdir(parents=True, exist_ok=False)
        (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
        logger.info(
            "%s | %d worlds/rank x %d ranks | %d rollout steps | %d iterations | %s",
            preset["name"], num_envs, world_size, settings["num_steps_per_env"],
            settings["num_learning_iterations"], output,
        )
    if world_size > 1:
        dist.barrier()

    cfg = make_expert_task_cfg(args.profile, num_envs, seed, rank)
    task = RplEnv(cfg, device=str(device))
    try:
        trainer = PPOMultiActorCritic(
            ExpertEnv(task), make_ppo_config(settings), output, metadata, str(device), rank, world_size
        )
        try:
            trainer.setup()
            trainer.load(args.resume)
            trainer.learn()
        finally:
            trainer.logging_helper.close()
    finally:
        task.close()


if __name__ == "__main__":
    main()
