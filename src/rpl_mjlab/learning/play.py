"""Play a PPO-MA teacher checkpoint in its MJLab terrain task."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from mjlab.managers.event_manager import EventTermCfg

from rpl_mjlab.learning.environment import ExpertEnv, make_expert_task_cfg
from rpl_mjlab.learning.policy import build_expert_actor, mean_actions
from rpl_mjlab.learning.presets import EXPERTS, expert_algorithm_settings, make_ppo_config
from rpl_mjlab.tasks.environment import RplEnv
from rpl_mjlab.tasks.locomotion_command import LOCOMOTION_COMMAND
from rpl_mjlab.tasks.motion_command import UPPER_BODY_COMMAND
from rpl_mjlab.terrains.simplified import PROFILE_COLUMNS


def load_policy(env: ExpertEnv, checkpoint: dict):
    settings = checkpoint.get("experiment_config", {}).get("algo", {}).get("config")
    config = make_ppo_config(settings if settings is not None else expert_algorithm_settings())
    keys = tuple(config.body_keys)
    if keys != ("lower_body", "upper_body"):
        raise ValueError("Expected a PPO-MA teacher in lower-body then upper-body motor order")
    robot = env.robot_config
    sizes = {"lower_body": len(robot.lower_dof_names), "upper_body": len(robot.upper_dof_names)}
    actors = {}
    inputs = {}
    for key in keys:
        actors[key] = build_expert_actor(
            config, key, env.observation_dims, env.history_length, sizes[key], env.device
        )
        actors[key].load_state_dict(checkpoint["actor_model_state_dict"][key])
        actors[key].eval()
        inputs[key] = getattr(config.module_dict, f"actor_{key}").input_dim

    @torch.no_grad()
    def policy(observations):
        by_body = {
            key: torch.cat([observations[group] for group in inputs[key]], dim=1)
            for key in keys
        }
        actions = mean_actions(actors, keys, by_body)
        if not torch.isfinite(actions).all():
            raise RuntimeError("Teacher produced non-finite actions")
        return actions

    return policy


def _select_spawn(env, _env_ids, *, columns, level):
    terrain = env.scene.terrain
    if columns:
        selected = torch.tensor(columns, device=env.device)
        terrain.terrain_types.copy_(selected[torch.arange(env.num_envs, device=env.device) % len(columns)])
    if level is not None:
        terrain.terrain_levels.fill_(level)
    terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])


def make_play_cfg(profile, num_envs, seed, *, route, level, forward_mps, focus, stop_schedule=None):
    cfg = make_expert_task_cfg(profile, num_envs, seed)
    cfg.commands[LOCOMOTION_COMMAND].fixed_forward_mps = forward_mps
    cfg.commands[LOCOMOTION_COMMAND].stop_schedule = stop_schedule
    if stop_schedule is not None:
        cfg.commands[UPPER_BODY_COMMAND].loop_motion = True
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=EXPERTS, help="Terrain family to play")
    parser.add_argument("checkpoint", type=Path, help="PPO-MA .pt checkpoint")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:N")
    parser.add_argument("--headless", action="store_true", help="Print rollout metrics without a window")
    parser.add_argument("--viewer", choices=("viser", "native"), default="viser")
    parser.add_argument("--steps", type=int, help="Control steps (headless default 500, viewer default unlimited)")
    parser.add_argument("--num-envs", type=int, help="Default is one world in the viewer or one per column headlessly")
    parser.add_argument("--world", type=int, default=0, help="World index tracked by the viewer")
    parser.add_argument("--route", help="Select an exact route, such as stairs_down or slope_up")
    parser.add_argument("--level", type=int, help="Hold a fixed terrain row, from 0 through 9")
    parser.add_argument("--forward-mps", type=float, help="Hold forward velocity, with 0 for standing")
    parser.add_argument(
        "--stop-schedule", metavar="WALK_S,STOP_S,RESUME_S",
        help="Scripted walk -> mid-terrain stand -> resume durations in seconds (e.g. 4.0,3.0,3.0)",
    )
    parser.add_argument("--seed", type=int, help="Default is the profile's training seed")
    args = parser.parse_args()

    stop_schedule = None
    if args.stop_schedule is not None:
        parts = args.stop_schedule.split(",")
        if len(parts) != 3:
            parser.error("--stop-schedule expects WALK_S,STOP_S,RESUME_S")
        try:
            stop_schedule = tuple(float(part) for part in parts)
        except ValueError:
            parser.error("--stop-schedule durations must be numbers")
        if any(value < 0.0 for value in stop_schedule) or sum(stop_schedule) <= 0.0:
            parser.error("--stop-schedule durations must be nonnegative with positive total")

    routes = dict(PROFILE_COLUMNS[args.profile])
    if args.route is not None and args.route not in routes:
        parser.error(f"--route for {args.profile} must be one of {', '.join(routes)}")
    if args.level is not None and not 0 <= args.level < 10:
        parser.error("--level must be between 0 and 9")
    preset = EXPERTS[args.profile]
    lo, hi = preset["command_ranges"]["lin_vel_x"]
    if args.forward_mps is not None and not lo <= args.forward_mps <= hi:
        parser.error(f"--forward-mps must be between {lo} and {hi}")
    num_envs = args.num_envs
    if num_envs is None:
        num_envs = sum(routes.values()) if args.headless and args.route is None else 1
    if not 0 <= args.world < num_envs:
        parser.error("--world must index an existing world and --num-envs must be positive")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    seed = args.seed if args.seed is not None else preset["seed"]
    if not 0 <= seed < 2**32:
        parser.error("--seed must fit in uint32")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("Select CPU or an available CUDA device")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "actor_model_state_dict" not in checkpoint:
        parser.error("The checkpoint does not contain PPO-MA actor weights")
    cfg = make_play_cfg(
        args.profile, num_envs, seed, route=args.route, level=args.level,
        forward_mps=args.forward_mps, focus=args.world, stop_schedule=stop_schedule,
    )
    task = RplEnv(cfg, device=str(device))
    try:
        policy = load_policy(ExpertEnv(task), checkpoint)
        task.reset_all()
        print(f"Loaded {args.checkpoint} at iteration {checkpoint.get('iter', 'unknown')} on {args.profile}")
        if args.headless:
            run_headless(task, policy, args.steps if args.steps is not None else 500)
        else:
            _view(task, policy, args.viewer, args.steps)
    finally:
        task.close()


def _view(task, policy, backend, steps):
    from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

    if backend == "native":
        viewer = NativeMujocoViewer(task, policy)
        viewer.run(num_steps=steps)
    else:
        from viser import ViserServer

        server = ViserServer(host="127.0.0.1", label="RPL teacher")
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
