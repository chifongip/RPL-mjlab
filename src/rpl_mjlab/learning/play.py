"""Play a PPO-MA teacher or DAgger-MA student checkpoint in its MJLab terrain task."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from mjlab.managers.event_manager import EventTermCfg

from rpl_mjlab.learning.distill_config import distillation_settings, make_distill_task_cfg
from rpl_mjlab.learning.environment import ExpertEnv, make_expert_task_cfg
from rpl_mjlab.learning.policy import build_expert_actor, mean_actions
from rpl_mjlab.learning.presets import EXPERTS, expert_algorithm_settings, make_ppo_config
from rpl_mjlab.learning.teachers import make_dagger_actor
from rpl_mjlab.tasks.environment import RplEnv
from rpl_mjlab.tasks.locomotion_command import LOCOMOTION_COMMAND
from rpl_mjlab.terrains.simplified import PROFILE_COLUMNS

STUDENT_PROFILE = "student"


def load_policy(env: ExpertEnv, checkpoint: dict, *, student: bool = False):
    """Build lower- and upper-body actors from a teacher or student checkpoint."""
    settings = checkpoint.get("experiment_config", {}).get("algo", {}).get("config")
    if student:
        config = settings if settings is not None else distillation_settings()["algo"]
        keys = tuple(config["body_keys"])
        expected_error = "Expected a DAgger-MA student in lower-body then upper-body motor order"
    else:
        config = make_ppo_config(settings if settings is not None else expert_algorithm_settings())
        keys = tuple(config.body_keys)
        expected_error = "Expected a PPO-MA teacher in lower-body then upper-body motor order"
    if keys != ("lower_body", "upper_body"):
        raise ValueError(expected_error)

    robot = env.robot_config
    sizes = {"lower_body": len(robot.lower_dof_names), "upper_body": len(robot.upper_dof_names)}
    actors = {}
    inputs = {}
    for key in keys:
        if student:
            spec = config["module_dict"][f"actor_{key}"]
            actors[key] = make_dagger_actor(env, spec, sizes[key], config[f"init_noise_std_{key}"])
            inputs[key] = spec["input_dim"]
        else:
            actors[key] = build_expert_actor(
                config, key, env.observation_dims, env.history_length, sizes[key], env.device
            )
            inputs[key] = getattr(config.module_dict, f"actor_{key}").input_dim
        actors[key].load_state_dict(checkpoint["actor_model_state_dict"][key])
        actors[key].eval()

    label = "Student" if student else "Teacher"

    @torch.no_grad()
    def policy(observations):
        by_body = {
            key: torch.cat([observations[group] for group in inputs[key]], dim=1)
            for key in keys
        }
        actions = mean_actions(actors, keys, by_body)
        if not torch.isfinite(actions).all():
            raise RuntimeError(f"{label} produced non-finite actions")
        return actions

    return policy


def _select_spawn(env, _env_ids, *, columns, level):
    terrain = env.scene.terrain
    if columns:
        selected = torch.tensor(columns, device=env.device)
        terrain.terrain_types.copy_(selected[torch.arange(env.num_envs, device=env.device) % len(columns)])
        routes = terrain.cfg.terrain_generator.sub_terrains.values()
        stone_columns = torch.tensor(
            [tile.route == "stepping_stones_columns" for tile in routes], device=env.device
        )
        env.rpl_stone_mask = stone_columns[terrain.terrain_types]
    if level is not None:
        terrain.terrain_levels.fill_(level)
    terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])


def make_play_cfg(profile, num_envs, seed, *, route, level, forward_mps, focus):
    """Build an RplEnv configuration for teacher or student playback."""
    if profile == STUDENT_PROFILE:
        cfg = make_distill_task_cfg(num_envs, seed, distillation_settings()["camera"])
    else:
        cfg = make_expert_task_cfg(profile, num_envs, seed)
    cfg.commands[LOCOMOTION_COMMAND].fixed_forward_mps = forward_mps
    cfg.viewer.env_idx = focus
    generator = cfg.scene.terrain.terrain_generator
    if route is not None or level is not None:
        columns = [
            i for i, tile in enumerate(generator.sub_terrains.values()) if tile.route == route
        ]
        cfg.events["play_spawn"] = EventTermCfg(
            mode="startup", func=_select_spawn, params={"columns": columns, "level": level}
        )
    if level is not None:
        del cfg.curriculum["terrain"]
    return cfg


@torch.no_grad()
def run_headless(task: RplEnv, policy, steps: int) -> None:
    terrain = task.scene.terrain
    routes = tuple(tile.route for tile in terrain.cfg.terrain_generator.sub_terrains.values())
    world_routes = [routes[i] for i in terrain.terrain_types.tolist()]
    masks = {
        route: torch.tensor([r == route for r in world_routes], device=task.device)
        for route in dict.fromkeys(world_routes)
    }
    robot = task.scene["robot"]
    early_ends = torch.zeros(task.num_envs, device=task.device, dtype=torch.long)
    timeouts = torch.zeros_like(early_ends)
    vx_error = torch.zeros(task.num_envs, device=task.device)
    rewards = {key: torch.zeros_like(vx_error) for key in ("lower_body", "upper_body")}
    for _ in range(steps):
        command = task.command_manager.get_command(LOCOMOTION_COMMAND)
        vx_error += (command[:, 0] - robot.data.root_com_lin_vel_b[:, 0]).abs()
        actions = policy(task.get_observations())
        _, _, terminated, truncated, extras = task.step(actions)
        early_ends += terminated & ~truncated
        timeouts += truncated
        for key, total in rewards.items():
            total += extras["rewards_ma"][key]

    if not torch.isfinite(torch.stack([vx_error, *rewards.values()])).all():
        raise RuntimeError("Playback produced non-finite velocity or reward statistics")
    print(f"Playback completed {steps} control steps in {task.num_envs} worlds ({task.step_dt:g} s/step)")
    for route, mask in masks.items():
        mean_error = float(vx_error[mask].mean()) / steps
        print(
            f"{route} | worlds={int(mask.sum())} | early_terminations={int(early_ends[mask].sum())}"
            f" | timeouts={int(timeouts[mask].sum())} | mean_abs_vx_error={mean_error:.3f} m/s"
            f" | mean_step_reward_lower={float(rewards['lower_body'][mask].mean()) / steps:.4f}"
            f" | mean_step_reward_upper={float(rewards['upper_body'][mask].mean()) / steps:.4f}"
        )


def _resolve_profile(profile: str) -> tuple[dict, tuple[float, float], int]:
    if profile == STUDENT_PROFILE:
        preset = distillation_settings()
        return (
            dict(PROFILE_COLUMNS["mixed"]),
            tuple(preset["command_ranges"]["lin_vel_x"]),
            preset["training"]["seed"],
        )
    preset = EXPERTS[profile]
    return (
        dict(PROFILE_COLUMNS[profile]),
        tuple(preset["command_ranges"]["lin_vel_x"]),
        preset["seed"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "profile", choices=(*EXPERTS, STUDENT_PROFILE),
        help="Teacher terrain family (stones, stairs, slopes) or 'student' for DAgger-MA",
    )
    parser.add_argument("checkpoint", type=Path, help="PPO-MA or DAgger-MA .pt checkpoint")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:N")
    parser.add_argument("--headless", action="store_true", help="Print rollout metrics without a window")
    parser.add_argument("--viewer", choices=("viser", "native"), default="viser")
    parser.add_argument("--steps", type=int, help="Control steps (headless default 500, viewer default unlimited)")
    parser.add_argument("--num-envs", type=int, help="Default is one world in the viewer or one per column headlessly")
    parser.add_argument("--world", type=int, default=0, help="World index tracked by the viewer")
    parser.add_argument("--route", help="Select an exact route, such as stairs_down or slope_up")
    parser.add_argument("--level", type=int, help="Hold a fixed terrain row, from 0 through 9")
    parser.add_argument("--forward-mps", type=float, help="Hold forward velocity, with 0 for standing")
    parser.add_argument("--seed", type=int, help="Default is the profile's training seed")
    args = parser.parse_args()

    is_student = args.profile == STUDENT_PROFILE
    routes, (lo, hi), default_seed = _resolve_profile(args.profile)
    if args.route is not None and args.route not in routes:
        parser.error(f"--route for {args.profile} must be one of {', '.join(routes)}")
    if args.level is not None and not 0 <= args.level < 10:
        parser.error("--level must be between 0 and 9")
    if args.forward_mps is not None and not lo <= args.forward_mps <= hi:
        parser.error(f"--forward-mps must be between {lo} and {hi}")
    num_envs = args.num_envs
    if num_envs is None:
        num_envs = sum(routes.values()) if args.headless and args.route is None else 1
    if not 0 <= args.world < num_envs:
        parser.error("--world must index an existing world and --num-envs must be positive")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    seed = args.seed if args.seed is not None else default_seed
    if not 0 <= seed < 2**32:
        parser.error("--seed must fit in uint32")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("Select CPU or an available CUDA device")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "actor_model_state_dict" not in checkpoint:
        parser.error("The checkpoint does not contain actor weights")
    has_critic = "critic_model_state_dict" in checkpoint
    if is_student and has_critic:
        parser.error("The checkpoint contains PPO-MA critic weights; use stones, stairs, or slopes for a teacher")
    if not is_student and not has_critic:
        parser.error("The checkpoint has no PPO-MA critic weights; use 'student' to play a DAgger-MA student")

    cfg = make_play_cfg(
        args.profile, num_envs, seed, route=args.route, level=args.level,
        forward_mps=args.forward_mps, focus=args.world,
    )
    task = RplEnv(cfg, device=str(device))
    try:
        policy = load_policy(ExpertEnv(task), checkpoint, student=is_student)
        task.reset_all()
        print(f"Loaded {args.checkpoint} at iteration {checkpoint.get('iter', 'unknown')} on {args.profile}")
        if args.headless:
            run_headless(task, policy, args.steps if args.steps is not None else 500)
        else:
            _view(task, policy, args.viewer, args.steps, label="RPL student" if is_student else "RPL teacher")
    finally:
        task.close()


def _view(task, policy, backend, steps, *, label="RPL teacher"):
    from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

    if backend == "native":
        viewer = NativeMujocoViewer(task, policy)
        viewer.run(num_steps=steps)
    else:
        from viser import ViserServer

        server = ViserServer(host="127.0.0.1", label=label)
        try:
            viewer = ViserPlayViewer(task, policy, viser_server=server)
            viewer.run(num_steps=steps)
        finally:
            server.stop()
    status = viewer.get_status()
    if status.last_error:
        raise RuntimeError(status.last_error)
    print(f"Viewer completed {status.step_count} control steps")


if __name__ == "__main__":
    main()
