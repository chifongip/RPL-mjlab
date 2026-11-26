"""Replay the released expert reward terms on the same mixed state batch."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

PACKAGE = Path(__file__).resolve().parents[1] / "src/rpl_mjlab"
PRESET = json.loads((PACKAGE / "_vendor/rpl/reward_presets.json").read_text())
G1 = json.loads((PACKAGE / "robots/g1/g1_model.json").read_text())
ROUTES = ("stepping_stones_columns", "slope_up", "slope_down", "stairs_up", "stairs_down", "slopes")
N = len(ROUTES)


def state_batch(device):
    # Build on CPU so both devices see the same state and contact inputs.
    rng = torch.Generator().manual_seed(224)

    def draw(*shape):
        return (torch.rand(*shape, generator=rng) - 0.5).to(device)

    def tensor(data):
        return torch.tensor(data, device=device)

    q = draw(N, 4)
    q[:, 3] += 1.5
    q /= q.norm(dim=-1, keepdim=True)
    dof_names = G1["joint_names"]
    body_names = G1["body_names"]
    feet = tensor([body_names.index(f"{side}_ankle_roll_link") for side in ("left", "right")])
    command = draw(N, 9)
    command[:, 4] = tensor([0, 1, 1, 0, 1, 0])
    cmd = SimpleNamespace(commands=command)
    force = draw(N, len(body_names), 3) * 200.0
    force[:, feet, 2] = force.new_tensor(
        [[200, 0], [0, 300], [80, 100], [0, 0], [500, 60], [2, 4]]
    )
    contact = SimpleNamespace(
        contact_forces=force,
        _rigid_body_pos=draw(N, len(body_names), 3),
        _rigid_body_rot=q[:, None, :].expand(-1, len(body_names), -1),
        _rigid_body_vel=draw(N, len(body_names), 3),
        _rigid_body_ang_vel=draw(N, len(body_names), 3),
        dof_pos=draw(N, 29),
        dof_vel=draw(N, 29) * 25,
        robot_root_states=torch.cat((draw(N, 3), q, draw(N, 6)), dim=1),
        find_rigid_body_indice=body_names.index,
    )
    previous_dof_vel = draw(N, 29) * 20
    control = SimpleNamespace(torques=draw(N, 29) * 150, get_prev_dof_vel=lambda: previous_dof_vel)
    action = SimpleNamespace(action=draw(N, 29), prev_action=draw(N, 29), get_term=lambda _: control)
    terrain = SimpleNamespace(
        terrain_type_names=list(ROUTES), terrain_type_idx=tensor(list(range(N))),
        terrain_levels=tensor([9, 4, 3, 7, 1, 5]),
        base_heights=0.8 + draw(N), feet_heights=draw(N, 2),
        height_measurements=lambda: draw(N, 160),
        has_edge_masks=True, x_edge_mask=draw(40, 40) > 0.2, y_edge_mask=draw(40, 40) > 0.2,
        terrain=SimpleNamespace(horizontal_scale=0.05, border_size=1.0),
        _height_samples=draw(40, 40), _falcon_heightfield_heights=lambda pts, _: pts[..., 0] * 0.25,
    )
    rc = SimpleNamespace(
        **PRESET["robot"], dof_names=dof_names,
        lower_dof_names=G1["lower_body_joint_names"], upper_dof_names=G1["upper_body_joint_names"],
    )
    return SimpleNamespace(
        num_envs=N, device=device, dt=0.02, action_manager=action, command_manager=cmd,
        command_base_height_nominal=0.75, robot_config=rc, simulator=contact,
        terrain_manager=SimpleNamespace(get_state=lambda _: terrain),
        base_quat=q, body_names=body_names, feet_indices=feet,
        torso_index=body_names.index("torso_link"),
        left_hand_link_index=body_names.index("left_rubber_hand"),
        right_hand_link_index=body_names.index("right_rubber_hand"),
        dof_pos_limits=tensor([[-0.4, 0.4]] * 29), dof_vel_limits=tensor(G1["joint_velocity_limits"]),
        torque_limits=tensor(G1["effort_limits_nm"]), default_dof_pos=draw(N, 29),
        ref_upper_dof_pos=draw(N, 14), upper_dof_indices=tensor(list(range(15, 29))),
        left_ee_apply_force=draw(N, 3) * 10, right_ee_apply_force=draw(N, 3) * 10,
        foot_samples_local=tensor(PRESET["foot_samples"]), num_foot_samples=50,
        _get_terrain_heights_at_points_world=lambda points: points[..., 0] * 0.25,
        common_step_counter=12, episode_length_buf=tensor([1, 11, 5, 1, 3, 12]),
        reset_buf=tensor([False, True, False, False, True, False]),
        time_out_buf=tensor([False, False, False, False, True, False]),
    )


def capture(path):
    from rpl_training.config_values import reward

    result = {}
    for route in ("mixed", "stones", "stairs", "slopes", "distill"):
        suffix = "" if route == "mixed" else "_" + route
        spec = (
            reward.g1_29dof_falcon_hm_reward if route == "distill"
            else getattr(reward, "g1_29dof_rpl_reward_expert" + suffix)
        )
        env = state_batch("cpu")
        terms = {}
        for name, cfg in spec.terms.items():
            module, fn = cfg.func.split(":")
            use_penalty_scale = route != "distill" and "penalty_curriculum" in cfg.tags
            weight = cfg.weight * (0.1 if use_penalty_scale else 1.0)
            value = getattr(importlib.import_module(module), fn)(env, **cfg.params) if weight else torch.zeros(N)
            terms[name] = value * weight * env.dt
        result[route] = terms
    torch.save(result, path)


def check_port(path, device):
    from rpl_mjlab.tasks.rewards import set_rpl_rewards

    expected = torch.load(path, map_location=device, weights_only=True)
    for route, baseline in expected.items():
        cfg = SimpleNamespace(rewards={}, penalty_reward_weights={}, scene=SimpleNamespace())
        set_rpl_rewards(cfg, route, distill=route == "distill")
        env = SimpleNamespace(rpl_reward_state=state_batch(device))
        assert tuple(cfg.rewards) == tuple(baseline)
        for name, term in cfg.rewards.items():
            raw = term.func(env, **term.params) if term.weight else torch.zeros(N, device=device)
            actual = raw * term.weight * env.rpl_reward_state.dt
            torch.testing.assert_close(
                actual, baseline[name], atol=2e-6, rtol=2e-5, msg=lambda m: f"{route} {name}\n{m}"
            )
    print(f"{device}: {sum(map(len, expected.values()))} weighted rewards match the release")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.reference:
        capture(args.fixture)
    else:
        check_port(args.fixture, args.device)
