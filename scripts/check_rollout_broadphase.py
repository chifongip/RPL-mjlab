"""Compare spatial collision pairs and task rollouts against Warp NXN on CUDA."""

import argparse
import sys
from contextlib import redirect_stdout
from functools import partial

import numpy as np
import torch
import warp as wp
from mjlab.managers.termination_manager import TerminationTermCfg
from mujoco_warp._src import collision_driver

from rpl_mjlab.learning.environment import make_expert_task_cfg
from rpl_mjlab.tasks.environment import RplEnv
from rpl_mjlab.tasks.flat_control import foot_contact_forces
from rpl_mjlab.tasks.simplified_control import PROFILE_COLUMNS


def assert_same_pairs(env):
    sim = env.sim
    model, data = sim.wp_model, sim.wp_data

    def pairs(search):
        data.ncollision.zero_()
        ctx = collision_driver.create_collision_context(data.naconmax)
        search(model, data, ctx, None)
        count = int(data.ncollision.numpy()[0])
        assert count < data.naconmax, (count, data.naconmax)
        rows = np.column_stack((
            ctx.collision_worldid.numpy()[:count], ctx.collision_pair.numpy()[:count],
            ctx.collision_pairid.numpy()[:count],
        ))
        return rows[np.lexsort(rows.T)]

    with wp.ScopedDevice(sim.wp_device):
        expected = pairs(collision_driver.nxn_broadphase)
        actual = pairs(env.terrain_broadphase._broadphase)
        reused = pairs(partial(env.terrain_broadphase._broadphase, reuse=True))
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(reused, expected)


def staggered_timeout(env):
    env_ids = torch.arange(env.num_envs, device=env.device)
    return (env.common_step_counter % 4 == 1) & (env_ids % 4 == env.common_step_counter // 4 % 4)


def capture(profile, worlds, device, spatial):
    cfg = make_expert_task_cfg(profile, worlds, seed=1)
    cfg.spatial_broadphase = spatial
    cfg.terminations["test_timeout"] = TerminationTermCfg(func=staggered_timeout, time_out=True)
    actions = torch.Generator(device=device).manual_seed(721)
    with redirect_stdout(sys.stderr):
        env = RplEnv(cfg, device=device)
    try:
        assert (env.terrain_broadphase is not None) == spatial
        env.reset_all()
        samples = []
        for step in range(12):
            action = torch.randn(
                worlds, env.action_manager.total_action_dim, device=device, generator=actions,
            ) * 0.08
            obs, reward, terminated, timeout, extras = env.step(action)
            assert not env.sim.data.overflow.any()
            fields = {
                **obs, "reward": reward, "terminated": terminated, "timeout": timeout,
                "qpos": env.sim.data.qpos, "qvel": env.sim.data.qvel, "contacts": foot_contact_forces(env),
            }
            for name, value in extras.get("final_observations", {}).items():
                fields[f"terminal/{name}"] = value[extras["reset_ids"]]
            for name, value in extras["rewards_ma"].items():
                fields[f"reward/{name}"] = value
            samples.append({name: value.cpu() for name, value in fields.items()})
            if spatial and step in (0, 3, 7, 11):
                assert_same_pairs(env)
        return samples
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILE_COLUMNS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(2)
    expected = capture(args.profile, args.num_envs, args.device, spatial=False)
    actual = capture(args.profile, args.num_envs, args.device, spatial=True)
    errors = {}
    for step, (before, after) in enumerate(zip(expected, actual, strict=True)):
        assert before.keys() == after.keys()
        for name, value in before.items():
            # Brief impacts can amplify solver round-off in the unscaled velocity.
            atol, rtol = {
                "contacts": (0.1, 5.0e-4),
                "qvel": (0.06, 1.0e-4),
            }.get(name, (0.003, 1.0e-4))
            torch.testing.assert_close(
                value, after[name], atol=atol, rtol=rtol,
                msg=lambda details: f"step {step}/{name}\n{details}",
            )
            if value.is_floating_point() and value.numel():
                errors[name] = max(errors.get(name, 0.0), (value - after[name]).abs().max().item())
    print(f"{args.profile}: exact collision pairs and matching rollout for {args.num_envs} worlds")
    print(errors)


if __name__ == "__main__":
    main()
