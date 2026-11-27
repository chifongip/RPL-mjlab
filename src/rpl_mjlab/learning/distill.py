"""Train the released DAgger-MA depth student in the local MJLab task."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import torch
import torch.distributed as dist

from rpl_mjlab.assets import ASSET_ROOT
from rpl_mjlab.learning.artifacts import create_run_directory
from rpl_mjlab.learning.dagger_ma import DAggerMultiActorMoE
from rpl_mjlab.learning.distill_config import distillation_settings, make_distill_task_cfg
from rpl_mjlab.learning.environment import ExpertEnv
from rpl_mjlab.learning.teachers import resolve_teacher_paths
from rpl_mjlab.tasks.environment import RplEnv

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", help="cpu, cuda, or cuda:N for a single rank")
    parser.add_argument("--num-envs", type=int, help="Total worlds across all ranks")
    parser.add_argument("--iterations", type=int, help="Additional DAgger iterations")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path, help="Parent directory for timestamped runs")
    parser.add_argument("--resume", type=Path, help="DAgger-MA student checkpoint")
    parser.add_argument("--log-raw-episode", action="store_true", help="Log unweighted episode rewards")
    parser.add_argument("--teacher-root", type=Path, help="Teacher checkpoint tree, default is bundled assets")
    parser.add_argument("--teacher", metavar="ROUTE=PATH_OR_WANDB_URI", action="append", default=[])
    args = parser.parse_args()
    preset = distillation_settings()
    config, training, routes = preset["algo"], preset["training"], preset["routes"]
    if args.log_raw_episode:
        config["log_raw_episode"] = True
    overrides = {}
    for value in args.teacher:
        route, _, path = value.partition("=")
        if route not in routes or not path or route in overrides:
            parser.error(f"Expected a unique --teacher ROUTE=PATH for one of {', '.join(routes)}")
        overrides[route] = path

    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    total = training["num_envs"] if args.num_envs is None else args.num_envs
    if total < world_size:
        parser.error("--num-envs must provide at least one world per rank")
    worlds = total // world_size
    if worlds * config["num_steps_per_env"] % config["num_mini_batches"]:
        parser.error("Each rank's rollout must divide evenly into DAgger minibatches")
    if args.iterations is not None:
        config["num_learning_iterations"] = args.iterations
    if config["num_learning_iterations"] < 1:
        parser.error("--iterations must be positive")
    seed = training["seed"] if args.seed is None else args.seed
    if not 0 <= seed <= 2**32 - world_size:
        parser.error("--seed and its rank offsets must fit in uint32")

    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("Distillation supports CPU and CUDA")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable in the local MJLab environment")
        if world_size > 1 and device.index is not None:
            parser.error("Use --device cuda with torchrun")
        device = torch.device("cuda", local_rank if device.index is None else device.index)
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = True

    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s [rank {rank}] %(message)s")
    if world_size > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        _run(args, preset, overrides, total, worlds, seed, str(device), rank, world_size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _run(args, preset, overrides, total, worlds, seed, device, rank, world_size):
    packet = [None]
    output = None
    if rank == 0:
        output = create_run_directory(args.output or Path("logs/dagger_ma"), preset["training"]["name"])
        logger.info("Writing training artifacts to %s", output)
        root = args.teacher_root or ASSET_ROOT / preset["algo"]["ckpt_teacher"]
        paths = resolve_teacher_paths(root, preset["routes"], overrides, output / "teacher_cache")
        packet[0] = {route: str(path.resolve()) for route, path in paths.items()}
    if world_size > 1:
        dist.broadcast_object_list(packet, src=0)
    metadata = {
        "terrain": "Simplified",
        "simulator": "mjlab",
        "algo": {"config": preset["algo"]},
        "routes": preset["routes"],
        "teachers": packet[0],
        "training": {
            "name": preset["training"]["name"], "seed": seed, "num_envs": worlds,
            "world_size": world_size, "requested_total_num_envs": total,
            "total_num_envs": worlds * world_size, "device": device,
            "checkpoint": str(args.resume) if args.resume is not None else None,
        },
    }
    cfg = make_distill_task_cfg(worlds, seed, preset["camera"], rank)
    task = RplEnv(cfg, device=device)
    try:
        algo = DAggerMultiActorMoE(ExpertEnv(task), preset, packet[0], output, metadata, rank, world_size)
        algo.setup()
        if output is not None:
            (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
        algo.load(args.resume)
        algo.learn()
    finally:
        task.close()


if __name__ == "__main__":
    main()
