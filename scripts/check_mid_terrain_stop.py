"""Self-test and benchmark for mid-terrain stopping on Simplified RPL terrains."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from release_onnx import StudentOnnx

PACKAGE = Path(__file__).resolve().parents[1] / "src/rpl_mjlab"
ASSETS = PACKAGE / "assets"
KEYS = ("lower_body", "upper_body")
ROUTES = ("stepping_stones_columns", "slopes", "stairs_up", "stairs_down")


def run_self_test(device: str) -> None:
    from rpl_mjlab.tasks.loco_manip import _terrain_curriculum, make_loco_manip_cfg
    from rpl_mjlab.tasks.locomotion_command import LOCOMOTION_COMMAND, RplLocomotionCfg
    from rpl_mjlab.tasks.motion import AccadMotions, MOTION_DURATION, UpperBodyMotion
    from rpl_mjlab.tasks.motion_command import UPPER_BODY_COMMAND

    # 1. Config defaults vs. opt-in mid_terrain_stop
    default_cfg = make_loco_manip_cfg("stones")
    assert default_cfg.episode_length_s == 10.0
    assert default_cfg.commands[LOCOMOTION_COMMAND].mid_terrain_stop is False
    assert default_cfg.commands[LOCOMOTION_COMMAND].resampling_time_range == (10.0, 10.0)
    assert default_cfg.commands[UPPER_BODY_COMMAND].loop_motion is False

    stop_cfg = make_loco_manip_cfg("stones", mid_terrain_stop=True)
    assert stop_cfg.episode_length_s == 10.0
    assert stop_cfg.commands[LOCOMOTION_COMMAND].mid_terrain_stop is True
    assert stop_cfg.commands[LOCOMOTION_COMMAND].resampling_time_range == (4.0, 6.0)
    assert stop_cfg.commands[UPPER_BODY_COMMAND].loop_motion is True

    # 2. Continuous triangle-wave ACCAD motion looping
    num_envs = 16
    motions = AccadMotions(num_envs, device, evaluate=True)
    init_pos = torch.zeros(num_envs, 14, device=device)
    scale = torch.ones(num_envs, 1, device=device)
    looped = UpperBodyMotion(motions, init_pos, dt=0.02, evaluate=False, loop_motion=True)
    env_ids = torch.arange(num_envs, device=device)
    looped.reset(env_ids, scale)
    looped.fixed_pose.zero_()
    looped.start.fill_(9.96)
    looped.update_reference(env_ids, torch.zeros(num_envs, device=device, dtype=torch.long), scale)
    ref_before = looped.reference.clone()
    looped.update_reference(env_ids, torch.ones(num_envs, device=device, dtype=torch.long), scale)
    ref_peak = looped.reference.clone()
    looped.update_reference(env_ids, torch.full((num_envs,), 2, device=device, dtype=torch.long), scale)
    ref_after = looped.reference.clone()
    # Triangle fold reflects t=10.02 back to t=9.98 (same as step 0), guaranteeing continuity.
    torch.testing.assert_close(ref_before, ref_after, atol=1e-5, rtol=0.0)
    assert not looped.ended(torch.full((num_envs,), 500, device=device, dtype=torch.long)).any()
    assert torch.isfinite(ref_peak).all()

    # 3. Per-env 4-6 s resampling, plain stance, accumulators, and stop_schedule
    count = 200
    routes = torch.arange(count, device=device) % len(ROUTES)
    sub_terrains = {name: SimpleNamespace(route=name) for name in ROUTES}
    origins = torch.zeros(count, 3, device=device)
    qpos = torch.zeros(count, 7, device=device)
    qpos[:, 3] = 1.0  # identity quaternion (wxyz)
    terrain = SimpleNamespace(
        cfg=SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains=sub_terrains)),
        terrain_types=routes,
        env_origins=origins,
    )
    robot = SimpleNamespace(indexing=SimpleNamespace(free_joint_q_adr=slice(None)))

    class Scene(dict):
        pass

    scene = Scene(robot=robot)
    scene.terrain = terrain
    env = SimpleNamespace(
        scene=scene,
        num_envs=count,
        device=device,
        step_dt=0.02,
        episode_length_buf=torch.zeros(count, device=device, dtype=torch.long),
        sim=SimpleNamespace(data=SimpleNamespace(qpos=qpos)),
    )
    torch.manual_seed(7)
    term = RplLocomotionCfg(resampling_time_range=(4.0, 6.0), mid_terrain_stop=True).build(env)
    term.reset(term.env_ids)
    assert int(term.next_resample_step.min()) >= 200
    assert int(term.next_resample_step.max()) <= 300
    assert int(term.next_resample_step.unique().numel()) > 1

    # Check plain-stance sampling occurs on roughly half of stance envs
    stance = ~term.walk
    assert stance.any()
    plain = stance & (term.command[:, 5:9].abs().sum(dim=1) == 0.0)
    non_plain = stance & (term.command[:, 5:9].abs().sum(dim=1) > 0.0)
    assert plain.any() and non_plain.any()

    # Place robots off the flat 2 m center platform and step across 500 steps
    qpos[:, 0] = 2.0
    initial_cmd = term.command.clone()
    resampled_any = torch.zeros(count, device=device, dtype=torch.bool)
    for step in range(1, 501):
        env.episode_length_buf.fill_(step)
        prev = term.command.clone()
        term.compute(env.step_dt)
        resampled_any |= (term.command - prev).abs().sum(dim=1) > 1e-6
    assert resampled_any.float().mean() > 0.8
    assert (term.expected_walk_distance > 0).any()
    assert (term.mid_terrain_stop_steps > 0).any()
    assert not torch.equal(term.command, initial_cmd)

    # Verify stop_schedule = (4.0, 3.0, 3.0)
    sched = RplLocomotionCfg(fixed_forward_mps=0.6, stop_schedule=(4.0, 3.0, 3.0)).build(env)
    sched.reset(sched.env_ids)
    assert torch.allclose(sched.command[:, 0], torch.full((count,), 0.6, device=device))
    assert (sched.command[:, 4] == 1.0).all()
    for step, expected_vx, expected_walk in ((199, 0.6, 1.0), (200, 0.0, 0.0), (349, 0.0, 0.0), (350, 0.6, 1.0)):
        env.episode_length_buf.fill_(step)
        sched.compute(env.step_dt)
        assert torch.allclose(sched.command[:, 0], torch.full((count,), expected_vx, device=device))
        assert (sched.command[:, 4] == expected_walk).all()
        assert (sched.command[:, 5:9] == 0.0).all()

    # 4. Curriculum promote/demote logic in mid_terrain_stop mode
    curr_n = 4
    curr_qpos = torch.zeros(curr_n, 7, device=device)
    curr_qpos[:, 3] = 1.0
    # 0: walked 2.0 m (expected 2.2 m), stopped cleanly 100 steps, timed out -> move_up
    # 1: walked 0.4 m (expected 2.2 m), timed out -> move_down
    # 2: walked 2.0 m, fell during mid-terrain stop -> move_down
    # 3: stood on platform (expected 0.0 m, stop_steps 0), timed out -> stay
    curr_qpos[:, 0] = torch.tensor([2.0, 0.4, 2.0, 0.0], device=device)
    captured = {}

    def update_env_origins(ids, move_up, move_down):
        captured["up"] = move_up.clone()
        captured["down"] = move_down.clone()

    curr_terrain = SimpleNamespace(
        env_origins=torch.zeros(curr_n, 3, device=device),
        terrain_levels=torch.full((curr_n,), 2, device=device, dtype=torch.long),
        update_env_origins=update_env_origins,
    )
    curr_scene = Scene(robot=robot)
    curr_scene.terrain = curr_terrain
    fake_loco = SimpleNamespace(
        cfg=SimpleNamespace(mid_terrain_stop=True),
        expected_walk_distance=torch.tensor([2.2, 2.2, 2.2, 0.0], device=device),
        mid_terrain_stop_steps=torch.tensor([100, 0, 20, 0], device=device, dtype=torch.long),
    )
    curr_env = SimpleNamespace(
        scene=curr_scene,
        sim=SimpleNamespace(data=SimpleNamespace(qpos=curr_qpos)),
        command_manager=SimpleNamespace(get_term=lambda _: fake_loco),
        termination_manager=SimpleNamespace(
            time_outs=torch.tensor([True, True, False, True], device=device),
            terminated=torch.tensor([False, False, True, False], device=device),
        ),
    )
    _terrain_curriculum(curr_env, torch.arange(curr_n, device=device))
    assert captured["up"].tolist() == [True, False, False, False], captured
    assert captured["down"].tolist() == [False, True, True, False], captured
    print(f"{device}: mid-terrain stop self-test passed (MOTION_DURATION={MOTION_DURATION:g}s)")


def _build_policy(env, preset, policy_arg: str, teacher_overrides: dict[str, str], cache_dir: Path, onnx_python):
    from rpl_mjlab.learning.environment import ExpertEnv
    from rpl_mjlab.learning.teachers import load_teacher_weights, make_dagger_actor, resolve_teacher_paths

    if policy_arg == "teacher":
        dims = ExpertEnv(env)
        config = preset["algo"]
        teachers = {}
        for key, dofs in zip(KEYS, (15, 14)):
            module = config["module_dict"][f"actor_teacher_{key}"]
            module["layer_config"]["terrain_types"] = list(ROUTES)
            module["layer_config"]["terrain_proportions"] = list(preset["routes"].values())
            teachers[key] = make_dagger_actor(dims, module, dofs, config[f"init_noise_std_{key}"])
        paths = resolve_teacher_paths(ASSETS / "models", ROUTES, teacher_overrides, cache_dir)
        load_teacher_weights(teachers, paths)

        def predict(obs):
            upper = obs["actor_teacher_state_obs"]
            lower = torch.cat((upper, obs["perception_obs_wo_noise"]), dim=1)
            route = obs["terrain_idx_obs"]
            return torch.cat([
                teachers[key].act({"actor_obs": x, "route_obs": route})
                for key, x in zip(KEYS, (lower, upper))
            ], dim=1)

        return predict, None

    if policy_arg in ("holosoma", "original"):
        onnx_path = ASSETS / "sim2sim/models" / f"rpl_{policy_arg}_model_19999.onnx"
    else:
        onnx_path = Path(policy_arg)
    runtime = StudentOnnx(onnx_path, onnx_python)

    def predict(obs):
        upper = obs["actor_state_obs"]
        lower = torch.cat((upper, obs["perception_obs"], obs["command_lin_vel_obs"]), dim=1)
        out = runtime(lower.cpu().numpy(), upper.cpu().numpy())
        return torch.from_numpy(out).to(env.device)

    return predict, runtime


def run_benchmark(args) -> dict:
    from rpl_mjlab.learning.distill_config import distillation_settings, make_distill_task_cfg
    from rpl_mjlab.tasks.environment import RplEnv
    from rpl_mjlab.tasks.flat_control import foot_contact_forces
    from rpl_mjlab.tasks.locomotion_command import LOCOMOTION_COMMAND
    from rpl_mjlab.tasks.motion_command import UPPER_BODY_COMMAND
    from rpl_mjlab.tasks.observations import terrain_routes
    from rpl_mjlab.terrains.simplified import PLATFORM_SIZE

    walk_s, stop_s, resume_s = args.schedule
    total_steps = int(round((walk_s + stop_s + resume_s) / 0.02))
    walk_steps = int(round(walk_s / 0.02))
    stop_end = walk_steps + int(round(stop_s / 0.02))
    settle_check_start = walk_steps + int(round(0.5 / 0.02))
    drift_start = walk_steps + int(round(1.0 / 0.02))

    preset = distillation_settings()
    cfg = make_distill_task_cfg(args.worlds, args.seed, preset["camera"])
    cfg.episode_length_s = max(10.0, walk_s + stop_s + resume_s + 0.5)
    cfg.commands[LOCOMOTION_COMMAND].fixed_forward_mps = args.speed
    cfg.commands[LOCOMOTION_COMMAND].stop_schedule = (walk_s, stop_s, resume_s)
    cfg.commands[UPPER_BODY_COMMAND].loop_motion = True
    del cfg.curriculum["terrain"]
    del cfg.curriculum["command_scale"]

    env = RplEnv(cfg, device=args.device)
    runtime = None
    try:
        routes, names = terrain_routes(env)
        assert tuple(names) == ROUTES
        levels = torch.tensor(args.levels, device=args.device, dtype=torch.long)
        env_levels = levels[torch.arange(args.worlds, device=args.device) % len(levels)]
        terrain = env.scene.terrain
        terrain.terrain_levels.copy_(env_levels)
        terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])
        env.hand_forces.scale.fill_(args.force_scale)

        overrides = {}
        for item in args.teacher:
            route, _, path = item.partition("=")
            if route not in ROUTES or not path:
                raise ValueError(f"Expected --teacher ROUTE=PATH for one of {', '.join(ROUTES)}")
            overrides[route] = path
        cache_dir = (args.output.parent if args.output else Path("/tmp")) / "mid_stop_cache"
        predict, runtime = _build_policy(env, preset, args.policy, overrides, cache_dir, args.onnx_python)

        obs = env.reset_all()
        robot = env.scene["robot"].data
        origins = terrain.env_origins[:, :2].clone()

        alive = torch.ones(args.worlds, device=args.device, dtype=torch.bool)
        walk_falls = torch.zeros(args.worlds, device=args.device, dtype=torch.bool)
        stop_falls = torch.zeros(args.worlds, device=args.device, dtype=torch.bool)
        resume_falls = torch.zeros(args.worlds, device=args.device, dtype=torch.bool)
        reached_obstacle = torch.zeros(args.worlds, device=args.device, dtype=torch.bool)
        settled_step = torch.full((args.worlds,), -1, device=args.device, dtype=torch.long)
        drift_anchor = torch.zeros(args.worlds, 2, device=args.device)
        hold_drift = torch.zeros(args.worlds, device=args.device)
        both_feet_steps = torch.zeros(args.worlds, device=args.device)
        hold_metric_steps = 0

        with torch.no_grad():
            for step in range(total_steps):
                if step == walk_steps:
                    rel_xy = (robot.root_link_pos_w[:, :2] - origins).abs()
                    off_platform = (rel_xy[:, 0] > PLATFORM_SIZE * 0.5) | (rel_xy[:, 1] > PLATFORM_SIZE * 0.5)
                    reached_obstacle = alive & off_platform
                if step == drift_start:
                    drift_anchor = robot.root_link_pos_w[:, :2].clone()

                action = predict(obs)
                if not torch.isfinite(action).all():
                    raise RuntimeError(f"Non-finite action at step {step}")
                obs, _, terminated, truncated, _ = env.step(action)
                fell_now = alive & terminated & ~truncated
                if step < walk_steps:
                    walk_falls |= fell_now
                elif step < stop_end:
                    stop_falls |= fell_now
                else:
                    resume_falls |= fell_now
                alive &= ~(terminated | truncated)

                if walk_steps <= step < stop_end:
                    xy_speed = robot.root_com_lin_vel_b[:, :2].norm(dim=1)
                    contact_z = foot_contact_forces(env)[:, :, 2] > 1.0
                    both_down = contact_z.all(dim=1)
                    newly_settled = alive & (settled_step < 0) & both_down & (xy_speed < 0.05)
                    settled_step = torch.where(newly_settled, step - walk_steps, settled_step)
                    if step >= settle_check_start:
                        both_feet_steps += (alive & both_down).float()
                        hold_metric_steps += 1
                    if step == stop_end - 1:
                        hold_drift = (robot.root_link_pos_w[:, :2] - drift_anchor).norm(dim=1)

        summary = []
        for idx, route in enumerate(ROUTES):
            mask = routes == idx
            reached = mask & reached_obstacle
            survived_stop = reached & ~stop_falls
            n_worlds = int(mask.sum())
            n_reached = int(reached.sum())
            n_survived = int(survived_stop.sum())
            settled_mask = survived_stop & (settled_step >= 0)
            row = {
                "route": route,
                "worlds": n_worlds,
                "reached_obstacle": n_reached,
                "walk_falls": int((mask & walk_falls).sum()),
                "stop_falls": int((reached & stop_falls).sum()),
                "resume_falls": int((survived_stop & resume_falls).sum()),
                "stop_hold_success_rate": (n_survived / n_reached) if n_reached else 0.0,
                "settled_frac": (int(settled_mask.sum()) / n_survived) if n_survived else 0.0,
                "mean_settling_time_s": (
                    float(settled_step[settled_mask].float().mean()) * 0.02 if settled_mask.any() else None
                ),
                "mean_hold_drift_m": (
                    float(hold_drift[survived_stop].mean()) if n_survived and drift_start < stop_end else None
                ),
                "both_feet_contact_frac": (
                    float(both_feet_steps[survived_stop].mean()) / hold_metric_steps
                    if n_survived and hold_metric_steps > 0
                    else 0.0
                ),
            }
            summary.append(row)
        return {
            "policy": args.policy,
            "seed": args.seed,
            "worlds": args.worlds,
            "levels": args.levels,
            "speed_mps": args.speed,
            "schedule_s": {"walk": walk_s, "stop": stop_s, "resume": resume_s},
            "force_scale": args.force_scale,
            "results": summary,
        }
    finally:
        if runtime is not None:
            runtime.close()
        env.close()


def _parse_schedule(value: str) -> tuple[float, float, float]:
    parts = value.split(",")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Expected WALK_S,STOP_S,RESUME_S")
    schedule = tuple(float(p) for p in parts)
    if any(x < 0.0 for x in schedule) or sum(schedule) <= 0.0:
        raise argparse.ArgumentTypeError("Schedule durations must be nonnegative with positive total")
    return schedule


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run unit checks for mid-terrain stop mechanics")
    parser.add_argument("--policy", default="teacher", help="teacher, holosoma, original, or path to a student .onnx")
    parser.add_argument("--teacher", metavar="ROUTE=PATH", action="append", default=[])
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:N")
    parser.add_argument("--worlds", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--speed", type=float, default=0.6)
    parser.add_argument("--schedule", type=_parse_schedule, default=(4.0, 3.0, 3.0))
    parser.add_argument("--levels", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--force-scale", type=float, default=0.0)
    parser.add_argument("--onnx-python", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.self_test:
        run_self_test(args.device)
        return

    result = run_benchmark(args)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"Mid-terrain stop benchmark | policy={result['policy']} | levels={result['levels']} "
        f"| speed={result['speed_mps']} m/s | schedule={args.schedule}"
    )
    for row in result["results"]:
        settle = "n/a" if row["mean_settling_time_s"] is None else f"{row['mean_settling_time_s']:.2f}s"
        drift = "n/a" if row["mean_hold_drift_m"] is None else f"{row['mean_hold_drift_m']:.3f}m"
        print(
            f"{row['route']:24s} | worlds={row['worlds']:2d} | reached={row['reached_obstacle']:2d} "
            f"| falls(w/s/r)={row['walk_falls']}/{row['stop_falls']}/{row['resume_falls']} "
            f"| hold_ok={row['stop_hold_success_rate']*100:5.1f}% | 2feet={row['both_feet_contact_frac']*100:5.1f}% "
            f"| settle={settle} | drift={drift}"
        )


if __name__ == "__main__":
    main()
