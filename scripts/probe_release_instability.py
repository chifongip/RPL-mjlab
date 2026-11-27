"""Locate extreme joint speeds within an MJLab release-teacher rollout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import evaluate_release as release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--zero-hand-force", action="store_true")
    parser.add_argument("--njmax", type=int, help="Override constraint capacity for a diagnostic run")
    parser.add_argument("--solver", choices=("newton", "cg", "pgs"))
    args = parser.parse_args()
    if args.device.startswith("cuda"):
        torch.cuda.set_device(torch.device(args.device))
    args.worlds, args.policy = 40, "teacher"
    release.torch = torch

    def configure(cfg):
        if args.njmax is not None:
            cfg.sim.njmax = args.njmax
        if args.solver is not None:
            cfg.sim.mujoco.solver = args.solver

    g1 = json.loads((release.PACKAGE / "robots/g1/g1_model.json").read_text())
    env, teacher, routes, cases, _, _, step, close = release.build_mjlab(args, configure)
    try:
        if args.zero_hand_force:
            prepare = env.hand_forces.prepare

            def prepare_zero():
                prepare()
                env.hand_forces.force.zero_()
                env.hand_forces.force_b.zero_()

            env.hand_forces.prepare = prepare_zero

        control = env.action_manager.get_term("joint_control")
        addresses = env.scene["robot"].indexing.joint_v_adr[control.joint_ids]
        limits = torch.tensor(g1["joint_velocity_limits"], device=args.device)
        phases = tuple(release.CASES)
        recorded = torch.zeros(args.worlds, dtype=torch.bool, device=args.device)
        events = []
        physics_step = env.sim.step
        substep = 0
        peak = 0.0
        constraint_peak = 0
        warmup_lever_m = 0.0

        def monitor():
            nonlocal substep, peak, constraint_peak, warmup_lever_m
            data = env.sim.data
            if substep == 0:
                center = data.xipos[:, env.hand_forces.hand_ids_sim]
                warmup_lever_m = float((env.hand_forces.point - center).norm(dim=-1).max())
            previous = data.qvel[:, addresses].clone()
            physics_step()
            substep += 1
            speeds = data.qvel[:, addresses]
            ratio, joint = (speeds.abs() / limits).max(dim=1)
            peak = max(peak, float(ratio.max()))
            constraint_peak = max(constraint_peak, int(data.nefc.max()))
            extreme = (~recorded) & (ratio > 100)
            recorded.logical_or_(extreme)
            for world in extreme.nonzero(as_tuple=True)[0].tolist():
                axis = int(joint[world])
                events.append({
                    "substep": substep,
                    "world": world,
                    "route": release.ROUTES[int(routes[world])],
                    "scenario": phases[int(cases[world])],
                    "joint": g1["joint_names"][axis],
                    "speed_ratio": float(ratio[world]),
                    "previous_speed_rad_s": float(previous[world, axis]),
                    "current_speed_rad_s": float(speeds[world, axis]),
                    "max_motor_effort_nm": float(data.ctrl[world].abs().max()),
                    "hand_force_z_n": env.hand_forces.force[world, :, 2].tolist(),
                    "constraints_at_substep": int(data.nefc[world]),
                    "max_constraint_force": float(data.qfrc_constraint[world].abs().max()),
                    "root_xyz": data.qpos[world, :3].tolist(),
                })

        env.sim.step = monitor
        falls = torch.zeros((), device=args.device, dtype=torch.long)
        with torch.no_grad():
            obs = env.reset_all()
            for _ in range(args.steps):
                obs, done, timeout, _ = step(teacher(obs))
                falls += (done & ~timeout).sum()
        result = {
            "seed": args.seed, "policy_steps": args.steps, "zero_hand_force": args.zero_hand_force,
            "constraint_capacity": env.sim.wp_data.njmax, "solver": env.cfg.sim.mujoco.solver,
            "peak_constraints": constraint_peak, "early_terminations": int(falls),
            "warmup_max_lever_m": warmup_lever_m,
            "peak_ratio_at_physics_substep": peak, "first_extreme_by_world": events,
        }
    finally:
        close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
