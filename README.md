# RPL-MJLab

This repository ports Unitree G1 RPL training from IsaacGym to local MJLab. Train PPO-MA teachers on the **Simplified** stones, slopes, and stairs, then distill a DAgger-MA depth student. The original `RPL/rpl_sim2sim` application is the end-to-end test for the trained student's ONNX export. [Migration plan](MIGRATION_PLAN.md)

## Local setup

Place the pinned `mjlab` checkout beside `RPL-mjlab`. The wrapper uses its lockfile and creates `RPL-mjlab/.venv`. Keep the pinned `RPL` checkout and its Holosoma submodule alongside it for reference runs and the original sim2sim application. [Pinned revisions](MIGRATION_PLAN.md#pinned-references)

Run from `RPL-mjlab`.

```bash
./mjlab-env.sh sync cu130
./mjlab-env.sh install
./mjlab-env.sh run python -B scripts/check_simplified_terrain.py --device cuda:0 --num-envs 22
```

The wrapper also supports `sync cu126` and `sync cpu`. Use `--device cpu` for the CPU test. Run `./mjlab-env.sh run list-envs --keyword RPL` to list the registered control-validation tasks. Full RPL task rollouts use `RplEnv` with `make_loco_manip_cfg`. [Control tasks](src/rpl_mjlab/tasks/simplified_control.py) · [RPL task factory](src/rpl_mjlab/tasks/loco_manip.py) · [Phase 2 checks](docs/PHASE_2_VALIDATION.md)

## Training and playback

| Step | Where it runs | Checkpoint or export | Guide |
| --- | --- | --- | --- |
| Train PPO-MA teachers | MJLab | Teacher `.pt` for each terrain preset | [Train teachers](docs/TEACHER_TRAIN_AND_PLAY.md#train) |
| Play the trained teachers | MJLab viewer or headless | Teacher `.pt` | [Play teachers](docs/TEACHER_TRAIN_AND_PLAY.md#play) |
| Distill the DAgger-MA student | MJLab | Student `.pt` for resume and `.onnx` for playback | [Distill the student](docs/STUDENT_TRAIN_AND_SIM2SIM.md#distill-in-mjlab) |
| Test the trained student end to end | Original `RPL/rpl_sim2sim` | Student `.onnx` | [End-to-end test](docs/STUDENT_TRAIN_AND_SIM2SIM.md#end-to-end-test-in-the-original-rpl-application) |

Both trainers print the run directory at startup. Each run creates a `YYYYMMDD_HHMMSS-<run-name>-locomotion` directory in UTC under the `--output` parent. The run name defaults to the preset name. Runs that start in the same second get distinct directories.

Local and server smoke tests are complete, including headless MuJoCo checks with the released students. Full training and the end-to-end test with a newly trained student are pending. [Headless results](docs/PHASE_5_VALIDATION.md) · [Four-GPU results](docs/PHASE_5_SERVER_VALIDATION.md)

### Training overrides

The teacher and student trainers start from the released presets. Pass flags to override settings for one launch. Use `--help` on `rpl_mjlab.learning.train` or `rpl_mjlab.learning.distill` to see the options each trainer supports.

| Setting | Short flag | Original RPL syntax |
| --- | --- | --- |
| Total environments across ranks | `--num-envs N` | `--training.num-envs N` |
| Random seed | `--seed N` | `--training.seed N` |
| Run name | `--name NAME` | `--training.name NAME` |
| Local checkpoint to resume from | `--resume PATH` | `--training.checkpoint PATH` |
| Updates to run | `--iterations N` | `--algo.config.num-learning-iterations N` |
| Checkpoint interval | `--save-interval N` | `--algo.config.save-interval N` |

The checkpoint interval defaults to 100 iterations. Both trainers also save at the end of a run. On resume, the iteration count specifies additional updates. The checkpoint supplies the optimizer state by default. Pass `--algo.config.load-optimizer False` to initialize the optimizer from the current run's settings.

## Validation and references

| Document | Contents |
| --- | --- |
| [Migration plan](MIGRATION_PLAN.md) | Progress, pinned revisions, and post-training acceptance. |
| [Migration code review](docs/MIGRATION_CODE_REVIEW.md) | Source comparisons, training replay results, and follow-up fixes. |
| [Baseline validation](docs/BASELINE_VALIDATION.md) | UV smoke runs, IsaacGym references, and G1 model and controller checks. |
| [Phase 2 validation](docs/PHASE_2_VALIDATION.md) | Task parity results, reproducible checks, and the PPO-MA adapter contract. |
| [Phase 3 validation](docs/PHASE_3_VALIDATION.md) | PPO-MA parity, training smoke tests, checkpoints, and ONNX. |
| [Phase 4 validation](docs/PHASE_4_VALIDATION.md) | Depth and DAgger parity, teacher routing, and checkpoint resume behavior. |
| [Phase 5 validation](docs/PHASE_5_VALIDATION.md) | Released models, matched IsaacGym and MJLab rollouts, and headless MuJoCo results. |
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
