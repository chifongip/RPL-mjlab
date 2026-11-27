# RPL-MJLab

This repository ports the released Unitree G1 RPL training workflow from IsaacGym to local MJLab. It trains PPO-MA experts for stones, stairs, and slopes and distills them into a DAgger-MA depth student with bundled assets and the **Simplified** terrain implementation. Local validation covers training smoke tests, released teachers and students, and standalone student playback. Full training runs on the GPU server. [Migration plan](MIGRATION_PLAN.md) · [Released-model results](docs/PHASE_5_VALIDATION.md)

## Local setup

Place the pinned `mjlab` checkout beside `RPL-mjlab`. The wrapper uses the local MJLab lockfile and creates `RPL-mjlab/.venv`. The pinned `RPL` checkout and its Holosoma submodule are used for reference runs. [Pinned revisions](MIGRATION_PLAN.md#pinned-references)

Run from `RPL-mjlab`.

```bash
./mjlab-env.sh sync cu130
./mjlab-env.sh install
./mjlab-env.sh run python -B scripts/check_simplified_terrain.py --device cuda:0 --num-envs 22
```

The wrapper also supports `sync cu126` and `sync cpu`. Use `--device cpu` for the CPU test. Run `./mjlab-env.sh run list-envs --keyword RPL` to list the registered control-validation tasks. Full RPL task rollouts use `RplEnv` with `make_loco_manip_cfg`. [Control tasks](src/rpl_mjlab/tasks/simplified_control.py) · [RPL task factory](src/rpl_mjlab/tasks/loco_manip.py) · [Phase 2 checks](docs/PHASE_2_VALIDATION.md)

## Train a PPO-MA expert

Run a two-iteration CUDA smoke test or start a server job from the same entry point.

```bash
./mjlab-env.sh run python -m rpl_mjlab.learning.train stones --device cuda --num-envs 8 --iterations 2
./mjlab-env.sh run torchrun --standalone --nproc-per-node=4 -m rpl_mjlab.learning.train stones --device cuda
```

Choose `stones`, `stairs`, or `slopes`. The released defaults are 16,384 total worlds for stones and stairs and 4,096 for slopes, with 24 steps per rollout and 50,000 iterations. `--num-envs` sets the total across ranks and `--iterations` sets the number of updates for this invocation. Pass `--resume path/to/model_00001.pt` to restore the actors, critics, optimizers, and curriculum fields. The entry point writes a resolved configuration, TensorBoard events, checkpoints, and ONNX policies under `logs/ppo_ma/` by default. [Smoke results and exact resume behavior](docs/PHASE_3_VALIDATION.md)

## Play a trained teacher in MJLab

Load a `.pt` checkpoint in the browser viewer, or add `--headless --steps 1000` to report metrics by terrain route. Use `--forward-mps 0` to test standing and `--route stairs_down` to select the stair descent on the stairs profile. [Training and playback commands for all three teachers](docs/TEACHER_TRAIN_AND_PLAY.md)

```bash
./mjlab-env.sh run python -m rpl_mjlab.learning.play stones logs/teachers/stones/model_49999.pt --forward-mps 0.5
```

## Distill the depth student

Run a smoke test with the bundled teachers. The 20 worlds cover all four routes. Omit the overrides for the released training size and schedule. [Full training, resume, and teacher overrides](docs/PHASE_4_VALIDATION.md#run)

```bash
./mjlab-env.sh run python -m rpl_mjlab.learning.distill --device cuda:0 --num-envs 20 --iterations 2
```

## Documentation

| Document | Contents |
| --- | --- |
| [Migration plan](MIGRATION_PLAN.md) | Completed stages, pinned revisions, and final acceptance criteria. |
| [Baseline validation](docs/BASELINE_VALIDATION.md) | UV smoke runs, IsaacGym references, and G1 model and controller checks. |
| [Phase 2 validation](docs/PHASE_2_VALIDATION.md) | Task parity results, reproducible checks, and the PPO-MA adapter contract. |
| [Phase 3 validation](docs/PHASE_3_VALIDATION.md) | PPO-MA parity, training smoke tests, checkpoints, and ONNX. |
| [Teacher train and play](docs/TEACHER_TRAIN_AND_PLAY.md) | Server training commands and interactive or headless checkpoint playback in MJLab. |
| [Phase 4 validation](docs/PHASE_4_VALIDATION.md) | Depth and DAgger parity, distillation commands, teacher overrides, and checkpoint resume. |
| [Phase 5 validation](docs/PHASE_5_VALIDATION.md) | Released models, matched IsaacGym and MJLab rollouts, and standalone MuJoCo results. |
| [GPU server validation](docs/PHASE_5_SERVER_VALIDATION.md) | Released-size four-GPU smoke tests, checkpoint resume, memory, and throughput. |
| [Simulator differences](docs/SIMULATOR_BACKEND_DIFFERENCES.md) | Active terrain, velocity limits, contact, friction, and force mapping. |
| [Paper and source differences](docs/PAPER_SOURCE_DIFFERENCES.md) | Released behaviors that govern the port. |
| [Archived rough-terrain experiments](docs/ROUGH_TERRAIN_EXPERIMENTS.md) | Earlier collider prototypes and capacity measurements. |

## Package layout

| Path | Responsibility |
| --- | --- |
| [`src/rpl_mjlab/assets`](src/rpl_mjlab/assets/README.md) | Packaged G1 models, motions, teacher checkpoints, and sim2sim assets. |
| [`src/rpl_mjlab/robots/g1`](src/rpl_mjlab/robots/g1) | G1 model construction and released joint control. |
| [`src/rpl_mjlab/tasks`](src/rpl_mjlab/tasks) | Task configuration, environment lifecycle, observations, commands, and rewards. |
| [`src/rpl_mjlab/terrains`](src/rpl_mjlab/terrains) | Simplified terrain geometry, height sampling, and terrain rays. |
| [`src/rpl_mjlab/learning`](src/rpl_mjlab/learning) | Expert and distillation presets, PPO-MA and DAgger-MA trainers, task adapter, and artifacts. |
| [`src/rpl_mjlab/_vendor`](src/rpl_mjlab/_vendor) | Pinned sampling, rewards, policy, and camera components with provenance and licenses. |
| [`scripts`](scripts) and [`tests/fixtures`](tests/fixtures) | CPU and GPU checks and the checked-in joint-control fixture. |
