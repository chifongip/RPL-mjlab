"""Profile bounded RPL expert or student rollouts without an optimizer update."""

import argparse
import json
import sys
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout
from functools import partial
from importlib import import_module
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import torch

from rpl_mjlab.assets import ASSET_ROOT
from rpl_mjlab.learning.dagger_ma import DAggerMultiActorMoE
from rpl_mjlab.learning.distill_config import distillation_settings, make_distill_task_cfg
from rpl_mjlab.learning.environment import ExpertEnv, make_expert_task_cfg
from rpl_mjlab.learning.logging import TrainingLog
from rpl_mjlab.learning.ppo_ma import PPOMultiActorCritic
from rpl_mjlab.learning.presets import EXPERTS, expert_algorithm_settings, make_ppo_config
from rpl_mjlab.learning.teachers import resolve_teacher_paths
from rpl_mjlab.tasks.environment import RplEnv


class RolloutTimers:
    def __init__(self, nvtx):
        self.nvtx = nvtx
        self.forward_count = 0
        self.child_times = []
        self.stats = defaultdict(lambda: [0, 0.0, 0.0])

    @contextmanager
    def range(self, name):
        if self.nvtx:
            torch.cuda.nvtx.range_push(name)
        start = perf_counter()
        self.child_times.append(0.0)
        try:
            yield
        finally:
            elapsed = perf_counter() - start
            child_time = self.child_times.pop()
            if self.child_times:
                self.child_times[-1] += elapsed
            count, inclusive, exclusive = self.stats[name]
            self.stats[name] = [count + 1, inclusive + elapsed, exclusive + elapsed - child_time]
            if self.nvtx:
                torch.cuda.nvtx.range_pop()

    def wrap(self, stack, obj, method, name):
        original = getattr(obj, method)

        def timed(*args, **kwargs):
            with self.range(name() if callable(name) else name):
                return original(*args, **kwargs)

        stack.enter_context(patch.object(obj, method, timed))

    def begin_env_step(self):
        self.forward_count = 0
        return "env.step"

    def forward_stage(self):
        # RplEnv forwards once after integration and again only after a reset.
        self.forward_count += 1
        return "physics.forward_after_step" if self.forward_count == 1 else "physics.forward_after_reset"

    def install(self, stack, task, learner, log, cpu_eager):
        self.wrap(stack, task, "step", self.begin_env_step)
        self.wrap(stack, task.sim, "step", "physics.substep")
        self.wrap(stack, task.sim, "forward", self.forward_stage)
        if task.terrain_broadphase is not None:
            self.wrap(stack, task, "_forward_after_reset", "physics.forward_after_reset")
        for obj, method, label in (
            (task.sim, "sense", "sensors.mjlab"),
            (task, "terminal_observations", "observations.terminal"),
            (task, "_live_observations", "observations.live"),
            (task, "_reset_idx", "reset.managers"),
            (task, "_training_metrics", "telemetry.environment"),
            (task.reward_manager, "compute", "rewards"),
            (task.termination_manager, "compute", "terminations"),
            (task.command_manager, "compute", "commands"),
            (task.curriculum_manager, "compute", "curriculum"),
            (task.event_manager, "apply", "events"),
            (task.hand_forces, "prepare", "hand_forces.prepare"),
            (task.hand_forces, "apply", "hand_forces.apply"),
            (task.hand_forces, "resample", "hand_forces.resample"),
            (log, "update_episode_stats", "telemetry.episodes"),
        ):
            self.wrap(stack, obj, method, label)
        for actor in learner.actors.values():
            self.wrap(stack, actor, "act", "policy.actor")
        for storage in learner.storages.values():
            self.wrap(stack, storage, "add", "rollout.storage")
        if isinstance(learner, DAggerMultiActorMoE):
            self.wrap(stack, task.depth_camera, "step", "sensors.depth")
            self.wrap(stack, task.depth_camera, "capture_raw", "sensors.depth_rays")
            for teacher in learner.teachers.values():
                self.wrap(stack, teacher, "act", "policy.teacher")
        else:
            for critic in learner.critics.values():
                self.wrap(stack, critic, "evaluate", "policy.critic")
            self.wrap(stack, learner, "_compute_returns_and_advantages", "rollout.gae")
        if cpu_eager:
            # Eager execution exposes the dispatchers hidden inside Warp's graph replay.
            forward = import_module("mujoco_warp._src.forward")
            self.wrap(stack, forward.collision_driver, "collision", "physics.collision")
            self.wrap(stack, forward.collision_driver, "nxn_broadphase", "physics.collision_broadphase")
            self.wrap(stack, forward.collision_driver, "_narrowphase", "physics.collision_narrowphase")
            self.wrap(stack, forward.solver, "solve", "physics.constraint_solver")

    def summary(self, steps):
        return {
            name: {
                "calls": calls,
                "host_ms_per_policy_step": round(1000 * inclusive / steps, 4),
                "host_self_ms_per_policy_step": round(1000 * exclusive / steps, 4),
            }
            for name, (calls, inclusive, exclusive) in sorted(self.stats.items())
        }


def build(stack, profile, device, worlds, seed, output, baseline_broadphase):
    if profile == "mixed":
        preset = distillation_settings()
        cfg = make_distill_task_cfg(worlds, seed, preset["camera"])
        if baseline_broadphase:
            cfg.spatial_broadphase = False
        paths = resolve_teacher_paths(ASSET_ROOT / preset["algo"]["ckpt_teacher"], preset["routes"], {}, output)
        task = RplEnv(cfg, device=str(device))
        stack.callback(task.close)
        learner = DAggerMultiActorMoE(ExpertEnv(task), preset, paths, output, {})
        learner.setup()
        config = preset["algo"]
        log = TrainingLog(
            output, device=str(device), num_envs=worlds, num_steps=config["num_steps_per_env"],
            world_size=1, log_raw_episode=config["log_raw_episode"],
        )
        stack.callback(log.close)
        for actor in learner.actors.values():
            actor.train()
        rollout = partial(learner._rollout_step, log=log)
        return task, learner, log, rollout, config

    config = expert_algorithm_settings()
    cfg = make_expert_task_cfg(profile, worlds, seed)
    if baseline_broadphase:
        cfg.spatial_broadphase = False
    task = RplEnv(cfg, device=str(device))
    stack.callback(task.close)
    learner = PPOMultiActorCritic(ExpertEnv(task), make_ppo_config(config), output, {}, str(device))
    stack.callback(learner.logging_helper.close)
    learner.setup()
    learner._train_mode()
    return task, learner, learner.logging_helper, learner._rollout_step, config


def profile(args, device):
    with ExitStack() as resources:
        directory = resources.enter_context(TemporaryDirectory(prefix="rpl-rollout-"))
        task, learner, log, rollout, config = build(
            resources, args.profile, device, args.num_envs, args.seed, Path(directory), args.baseline_broadphase,
        )
        if args.cpu_eager:
            task.sim.use_cuda_graph = False
        learner.load(args.checkpoint)
        obs = learner.env.reset_all()
        if config["init_at_random_ep_len"]:
            learner.env.episode_length_buf = torch.randint_like(
                learner.env.episode_length_buf, high=int(learner.env.max_episode_length)
            )

        timers = RolloutTimers(args.nsys)
        wall_ms = []
        with ExitStack() as instrumentation:
            for iteration in range(args.warmup + args.rollouts):
                measured = iteration >= args.warmup
                if iteration == args.warmup:
                    if args.nsys:
                        torch.cuda.profiler.start()
                        instrumentation.callback(torch.cuda.profiler.stop)
                    timers.install(instrumentation, task, learner, log, args.cpu_eager)

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = perf_counter()
                with (timers.range("rollout") if measured else nullcontext()):
                    obs = rollout(obs)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                log.collection_time = perf_counter() - start

                if measured:
                    wall_ms.append(1000 * log.collection_time)
                with (timers.range("telemetry.flush") if measured else nullcontext()):
                    log.post_epoch_logging(it=iteration, loss_dict={}, extra_log_dicts={})
                for storage in learner.storages.values():
                    storage.clear()

        measured_steps = args.rollouts * config["num_steps_per_env"]
        return {
            "profile": args.profile,
            "device": str(device),
            "execution": "graph" if task.sim.use_cuda_graph else "eager",
            "seed": args.seed,
            "worlds": args.num_envs,
            "checkpoint": str(args.checkpoint) if args.checkpoint is not None else None,
            "model_geoms": task.sim.mj_model.ngeom,
            "spatial_broadphase": task.terrain_broadphase is not None,
            "nxn_candidate_pairs_per_world": task.sim.wp_model.nxn_geom_pair_filtered.shape[0],
            "warmup_rollouts": args.warmup,
            "measured_policy_steps": measured_steps,
            "median_synchronized_wall_ms_per_rollout": round(median(wall_ms), 3),
            "stages": timers.summary(measured_steps),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=(*EXPERTS, "mixed"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--checkpoint", type=Path, help="Profile a local teacher or student checkpoint")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--rollouts", type=int, default=4)
    parser.add_argument("--cpu-eager", action="store_true", help="Break down collision and solving on CPU without graph replay")
    parser.add_argument("--baseline-broadphase", action="store_true", help="Use unmodified Warp NXN for comparison")
    parser.add_argument("--nsys", action="store_true", help="Bracket warmed rollouts with CUDA profiler API and NVTX ranges")
    parser.add_argument("--output", type=Path, help="Write the timing summary as JSON")
    args = parser.parse_args()
    if args.num_envs < 1 or args.warmup < 1 or args.rollouts < 1:
        parser.error("--num-envs, --warmup, and --rollouts must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must fit in uint32")
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f"checkpoint file does not exist: {args.checkpoint}")
    try:
        device = torch.device(args.device)
    except RuntimeError:
        parser.error(f"invalid device: {args.device}")
    if device.type == "cuda":
        if args.cpu_eager:
            parser.error("--cpu-eager requires --device cpu")
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable")
        if device.index is None:
            device = torch.device("cuda:0")
        if device.index >= torch.cuda.device_count():
            parser.error(f"CUDA device is unavailable: {device}")
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = True
    elif device.type != "cpu" or args.nsys:
        parser.error("Use CPU or CUDA, with --nsys available on CUDA")
    torch.set_num_threads(2)
    with redirect_stdout(sys.stderr):
        result = json.dumps(profile(args, device), indent=2) + "\n"
    if args.output is not None:
        args.output.write_text(result)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
