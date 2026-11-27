"""Measure identical release checkpoints on matched RPL evaluation scenarios."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

from release_onnx import StudentOnnx

PACKAGE = Path(__file__).resolve().parents[1] / "src/rpl_mjlab"
ASSETS = PACKAGE / "assets"
KEYS = ("lower_body", "upper_body")
ROUTES = ("stepping_stones_columns", "slopes", "stairs_up", "stairs_down")
CASES = {
    "stand_l0": (0.0, 0, 0.0),
    "stand_l4_loaded": (0.0, 4, 0.35),
    "forward_l2": (0.6, 2, 0.0),
    "backward_l2": (-0.6, 2, 0.0),
    "forward_l4_loaded": (0.6, 4, 0.35),
    "backward_l4_loaded": (-0.6, 4, 0.35),
}


def scenario_rows(routes, device):
    counts = dict.fromkeys(range(len(ROUTES)), 0)
    cases = []
    for route in routes.tolist():
        if route not in counts:
            raise ValueError(f"Unexpected route {route}")
        cases.append(counts[route] % len(CASES))
        counts[route] += 1
    if min(counts.values()) < len(CASES):
        raise ValueError("Use at least 40 worlds to exercise every case on every route")
    ids = torch.tensor(cases, device=device)
    menu = torch.tensor(list(CASES.values()), device=device)
    return ids, menu[ids].unbind(dim=1)


def command_override(term, speed, reference):
    commands = term.commands if reference else term.command
    ids = torch.arange(len(speed), device=speed.device)

    def apply(rows):
        commands[rows] = 0
        commands[rows, 0] = speed[rows]
        commands[rows, 4] = (speed[rows] != 0).float()

    original_reset = term.reset

    def reset(env_ids):
        original_reset(env_ids)
        apply(env_ids)
        if not reference:
            return {}

    term.reset = reset
    if reference:
        step = term.step

        def update():
            step()
            apply(ids)

        term.step = update
    else:
        compute = term.compute

        def update(dt, env_ids=None):
            compute(dt, env_ids)
            apply(ids if env_ids is None else env_ids)

        term.compute = update


def build_mjlab(args, configure=None):
    from rpl_mjlab.learning.distill_config import distillation_settings, make_distill_task_cfg
    from rpl_mjlab.learning.environment import ExpertEnv
    from rpl_mjlab.learning.teachers import load_teacher_weights, make_dagger_actor, resolve_teacher_paths
    from rpl_mjlab.tasks.environment import RplEnv
    from rpl_mjlab.tasks.observations import terrain_routes

    preset = distillation_settings()
    cfg = make_distill_task_cfg(args.worlds, args.seed, preset["camera"])
    del cfg.curriculum["terrain"]
    del cfg.curriculum["command_scale"]
    if configure is not None:
        configure(cfg)
    env = RplEnv(cfg, device=args.device)
    routes, names = terrain_routes(env)
    assert tuple(names) == ROUTES
    cases, (speed, levels, force) = scenario_rows(routes, args.device)
    terrain = env.scene.terrain
    terrain.terrain_levels.copy_(levels.long())
    terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])
    env.hand_forces.scale[:, 0] = force
    term = env.command_manager.get_term("locomotion_command")
    command_override(term, speed, reference=False)
    motion = env.command_manager.get_term("upper_body_ref_pose").motion
    reset_motion = motion.reset

    def reset_motion_at_start(ids, scale):
        out = reset_motion(ids, scale)
        motion.start[ids] = 0
        return out

    motion.reset = reset_motion_at_start

    teacher = None
    if args.policy == "teacher":
        dims = ExpertEnv(env)
        config = preset["algo"]
        teachers = {}
        for key, dofs in zip(KEYS, (15, 14)):
            module = config["module_dict"][f"actor_teacher_{key}"]
            module["layer_config"]["terrain_types"] = list(ROUTES)
            module["layer_config"]["terrain_proportions"] = list(preset["routes"].values())
            teachers[key] = make_dagger_actor(dims, module, dofs, config[f"init_noise_std_{key}"])
        paths = resolve_teacher_paths(ASSETS / "models", ROUTES, {}, args.output.parent / "cache")
        load_teacher_weights(teachers, paths)
        teacher = routed_teacher(teachers)

    robot = env.scene["robot"].data
    robot_ctrl = env.action_manager.get_term("joint_control")

    def state():
        return robot.root_link_pos_w[:, 0], robot.root_com_lin_vel_b[:, 0], robot.joint_vel[:, robot_ctrl.joint_ids]

    def step(action):
        obs, _, terminated, timeout, info = env.step(action)
        return obs, terminated | timeout, timeout, info["rewards_ma"]

    return env, teacher, routes, cases, speed, state, step, env.close


def build_reference(args):
    from holosoma.config_types.env import get_tyro_env_config
    from holosoma.managers.observation.terms.locomotion import base_lin_vel
    from holosoma.utils.common import seeding
    from holosoma.utils.eval_utils import init_sim_imports
    from holosoma.utils.helpers import get_class
    from holosoma.utils.sim_utils import close_simulation_app
    from rpl_training.config_values.experiment import g1_29dof_rpl_distill

    preset = g1_29dof_rpl_distill
    terms = dict(preset.curriculum.setup_terms)
    for term in ("terrain_curriculum", "command_scale_curriculum", "force_scale_curriculum"):
        del terms[term]
    cfg = replace(
        preset, training=replace(preset.training, headless=True, num_envs=args.worlds, seed=args.seed),
        curriculum=replace(preset.curriculum, setup_terms=terms),
        algo=replace(preset.algo, config=replace(preset.algo.config, ckpt_teacher=str(ASSETS / "models"))),
    )
    sim_app = init_sim_imports(cfg)
    seeding(args.seed)
    env = get_class(cfg.env_class)(get_tyro_env_config(cfg), device=args.device)
    terrain = env.terrain_manager.get_state("locomotion_terrain")
    routes = terrain.terrain_type_idx.clone()
    known_types = list(terrain.terrain_type_names)
    routes = torch.tensor([ROUTES.index(known_types[i]) for i in routes.tolist()], device=env.device)
    cases, (speed, levels, force) = scenario_rows(routes, args.device)
    world_ids = torch.arange(args.worlds, device=env.device)
    terrain.set_terrain_levels(world_ids, levels.long())
    env.apply_force_scale[:, 0] = force
    env.upper_body_motion_scale.zero_()
    term = env.command_manager.get_state("locomotion_command")
    command_override(term, speed, reference=True)
    motion = env.command_manager.get_state("upper_body_ref_pose")
    motion_reset = motion.reset

    def reset_motion(ids):
        motion_reset(ids)
        env.motion_start_times[ids] = 0

    motion.reset = reset_motion

    teacher = None
    if args.policy == "teacher":
        from holosoma.agents.modules.module_utils import setup_student_teacher_actor_module

        actors = {}
        config = cfg.algo.config
        dims = env.observation_manager.get_obs_dims()
        for key, size in zip(KEYS, (15, 14)):
            module = getattr(config.module_dict, f"actor_teacher_{key}")
            module = replace(module, layer_config=replace(
                module.layer_config, terrain_types=list(ROUTES),
                terrain_proportions=list(preset.terrain.terrain_term.terrain_config.values()),
            ))
            history = {name: cfg.observation.groups[name].history_length for name in module.input_dim}
            actors[key] = setup_student_teacher_actor_module(
                dims, module, size, getattr(config, f"init_noise_std_{key}"), args.device, history,
            ).eval()
        for index, route in enumerate(ROUTES):
            path = next((ASSETS / "models" / route).glob("*/*.pt"))
            state = torch.load(path, map_location="cpu", weights_only=True)["actor_model_state_dict"]
            for key in KEYS:
                actors[key].experts[index].load_state_dict(state[key])
        teacher = routed_teacher(actors)

    def step(action):
        obs, _, dones, info = env.step({"actions": action})
        return obs, dones, info["time_outs"], info["rewards_ma"]

    def state():
        return env.simulator.robot_root_states[:, 0], base_lin_vel(env)[:, 0], env.simulator.dof_vel

    def close():
        close_simulation_app(sim_app)

    return env, teacher, routes, cases, speed, state, step, close


def routed_teacher(actors):
    def predict(obs):
        upper = obs["actor_teacher_state_obs"]
        lower = torch.cat((upper, obs["perception_obs_wo_noise"]), dim=1)
        route = obs["terrain_idx_obs"]
        return torch.cat([
            actors[key].act({"actor_obs": x, "route_obs": route})
            for key, x in zip(KEYS, (lower, upper))
        ], dim=1)

    return predict


def student_inputs(obs):
    upper = obs["actor_state_obs"]
    lower = torch.cat((upper, obs["perception_obs"], obs["command_lin_vel_obs"]), dim=1)
    return lower, upper


def student_policy(runtime, device):
    def predict(obs):
        lower, upper = student_inputs(obs)
        result = runtime(lower.cpu().numpy(), upper.cpu().numpy())
        return torch.from_numpy(result).to(device)

    return predict


def evaluate(args, runtime):
    builder = build_reference if args.backend == "isaacgym" else build_mjlab
    env, teacher, routes, cases, speed, state, step, close = builder(args)
    try:
        observations = env.reset_all()
        predict = teacher if teacher else student_policy(runtime, args.device)
        position, _, _ = state()
        origin = position.clone()
        steps_alive = torch.zeros_like(speed)
        reached = torch.zeros_like(speed, dtype=torch.bool)
        counters = {key: torch.zeros_like(speed) for key in (
            "falls", "timeouts", "traversals", "completed_steps", "vx_abs_error",
            "progress_sum", "lower_reward", "upper_reward", "near_limit_steps",
        )}
        limits = torch.as_tensor(args.limits, device=speed.device)
        speed_max = torch.zeros_like(speed)
        captured = []
        cuda = speed.is_cuda
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        for index in range(args.steps):
            if args.capture is not None and index in (8, 32, 128, 256):
                captured.append(tuple(x.detach().cpu().clone() for x in student_inputs(observations)))
            action = predict(observations)
            if not torch.isfinite(action).all():
                raise RuntimeError(f"Non-finite action at step {index}")
            position, vx, qvel = state()
            progress = (position - origin) * speed.sign()
            crossed = (~reached) & (speed != 0) & (progress >= 2.5)
            reached |= crossed
            counters["traversals"] += crossed
            counters["vx_abs_error"] += (speed - vx).abs()
            counters["progress_sum"] += progress
            ratio = (qvel.abs() / limits).amax(dim=1)
            counters["near_limit_steps"] += ratio >= 0.95
            speed_max = torch.maximum(speed_max, ratio)
            observations, done, timeout, reward = step(action)
            done, timeout = done.bool(), timeout.bool()
            steps_alive += 1
            counters["completed_steps"] += steps_alive * done
            counters["falls"] += done & ~timeout
            counters["timeouts"] += timeout
            counters["lower_reward"] += reward["lower_body"]
            counters["upper_reward"] += reward["upper_body"]
            steps_alive.masked_fill_(done, 0)
            reached &= ~done
            if done.any():
                position, _, _ = state()
                origin[done] = position[done]
        if cuda:
            torch.cuda.synchronize()
        elapsed = perf_counter() - start
        if captured and args.capture:
            import numpy as np

            np.savez_compressed(args.capture, lower=torch.cat([x[0] for x in captured]).numpy(),
                                upper=torch.cat([x[1] for x in captured]).numpy())
        results = []
        for i, route in enumerate(ROUTES):
            for j, name in enumerate(CASES):
                mask = (routes == i) & (cases == j)
                worlds = int(mask.sum())
                values = {k: float(v[mask].sum()) for k, v in counters.items()}
                results.append({
                    "route": route, "scenario": name, "worlds": worlds,
                    "world_steps": worlds * args.steps, **values,
                    "max_speed_ratio": float(speed_max[mask].max()),
                })
        return {
            "backend": args.backend, "policy": args.policy, "seed": args.seed,
            "worlds": args.worlds, "steps": args.steps,
            "step_sec": float(env.dt if args.backend == "isaacgym" else env.step_dt),
            "max_episode_steps": int(env.max_episode_length),
            "world_steps_per_second": args.worlds * args.steps / elapsed,
            "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if cuda else None,
            "scenarios": CASES, "results": results,
        }
    finally:
        close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mjlab", "isaacgym"), default="mjlab")
    parser.add_argument("--policy", choices=("teacher", "holosoma", "original"), required=True)
    parser.add_argument("--worlds", type=int, default=40)
    parser.add_argument("--steps", type=int, default=550)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--onnx-python", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    if args.worlds < 40 or args.steps < 1:
        parser.error("Use at least 40 worlds and a positive number of steps")
    if args.backend == "isaacgym":
        import isaacgym  # noqa: F401  # Must load before torch.
    global torch
    import torch

    if args.device.startswith("cuda"):
        torch.cuda.set_device(torch.device(args.device))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (PACKAGE / "robots/g1/g1_model.json").open() as f:
        g1 = json.load(f)
    args.limits = g1["joint_velocity_limits"]
    runtime = None if args.policy == "teacher" else StudentOnnx(
        ASSETS / "sim2sim/models" / f"rpl_{args.policy}_model_19999.onnx",
        args.onnx_python,
    )
    try:
        with torch.no_grad():
            result = evaluate(args, runtime)
    finally:
        if runtime:
            runtime.close()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    results = result["results"]
    print(f'{args.backend} {args.policy} seed={args.seed} | {result["world_steps_per_second"]:.1f} world steps/s')
    for name in ROUTES:
        rows = [x for x in results if x["route"] == name]
        print(name, {metric: int(sum(x[metric] for x in rows)) for metric in ("falls", "timeouts", "traversals")})


if __name__ == "__main__":
    main()
