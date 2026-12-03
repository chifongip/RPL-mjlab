# RPL-MJLab

Train Unitree G1 PPO-MA teachers in MJLab on the **Simplified** stones, slopes, and stairs. Distill a DAgger-MA depth student, then run its ONNX export on the released MuJoCo course. The training and sim2sim workflows run from a single RPL-MJLab checkout. [Migration plan](MIGRATION_PLAN.md)

## Local setup

Run from `RPL-mjlab` with UV installed. The wrapper uses this repository's `uv.lock` and installs the pinned MJLab revision and the RPL task package into `.venv`. [Pinned revisions](MIGRATION_PLAN.md#pinned-references)

```bash
./mjlab-env.sh sync cu130
./mjlab-env.sh run python -B scripts/check_simplified_terrain.py --device cuda:0 --num-envs 22
```

The wrapper also supports `sync cu126` and `sync cpu`. Use `--device cpu` for the CPU test. Run `./mjlab-env.sh run list-envs --keyword RPL` to list the registered control-validation tasks. Full RPL task rollouts use `RplEnv` with `make_loco_manip_cfg`. [Control tasks](src/rpl_mjlab/tasks/simplified_control.py) · [RPL task factory](src/rpl_mjlab/tasks/loco_manip.py) · [Phase 2 checks](docs/PHASE_2_VALIDATION.md)

### Sim2sim quick start

On Linux x86-64, run `./sim2sim-env.sh setup` with UV installed. This creates `sim2sim/.venv` for playback alongside the training `.venv`. Start `./sim2sim-env.sh sim` in one terminal and `./sim2sim-env.sh policy` in another. The default policy uses the bundled Holosoma student ONNX export and the simulator reads an Xbox controller. [Keyboard controls, custom exports, and validation](docs/STUDENT_TRAIN_AND_SIM2SIM.md#run-sim2sim)

## Training and playback

| Step | Where it runs | Checkpoint or export | Guide |
| --- | --- | --- | --- |
| Train PPO-MA teachers | MJLab | Teacher `.pt` for each terrain preset | [Train teachers](docs/TEACHER_TRAIN_AND_PLAY.md#train) |
| Play the trained teachers | MJLab viewer or headless | Teacher `.pt` | [Play teachers](docs/TEACHER_TRAIN_AND_PLAY.md#play) |
| Distill the DAgger-MA student | MJLab | Student `.pt` for resume or playback, and `.onnx` for sim2sim | [Distill the student](docs/STUDENT_TRAIN_AND_SIM2SIM.md#distill-in-mjlab) |
| Play the trained student | MJLab viewer or headless | Student `.pt` | [Play the student](docs/STUDENT_TRAIN_AND_SIM2SIM.md#play-in-mjlab) |
| Test the trained student end to end | RPL-MJLab sim2sim | Student `.onnx` | [End-to-end test](docs/STUDENT_TRAIN_AND_SIM2SIM.md#run-sim2sim) |

Both trainers print the run directory at startup. Each run creates a `YYYYMMDD_HHMMSS-<run-name>-locomotion` directory in UTC under the `--output` parent. The run name defaults to the preset name. Runs that start in the same second get distinct directories.

Bundled MJLab-trained teacher (`model_49999.pt`) and student (`model_19999.pt` / `.onnx`) checkpoints live under [`src/rpl_mjlab/assets/checkpoints/mjlab`](src/rpl_mjlab/assets/README.md). The default distillation teacher root (`assets/models`) and default sim2sim policy (`assets/sim2sim/models/rpl_holosoma_model_19999.onnx`) remain on the pinned upstream release.

Local and server smoke tests cover training, headless MuJoCo playback, and loopback DDS with a smoke-trained student. Full training and an interactive traversal with the final student are pending. [Sim2sim results](MIGRATION_PLAN.md#standalone-setup-and-sim2sim-validation) · [Four-GPU results](docs/PHASE_5_SERVER_VALIDATION.md)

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
| [`src/rpl_mjlab/assets`](src/rpl_mjlab/assets/README.md) | Packaged G1 models, motions, upstream and MJLab-trained checkpoints, and sim2sim assets. |
| [`src/rpl_mjlab/robots/g1`](src/rpl_mjlab/robots/g1) | G1 model construction and released joint control. |
| [`src/rpl_mjlab/tasks`](src/rpl_mjlab/tasks) | Task configuration, environment lifecycle, observations, commands, and rewards. |
| [`src/rpl_mjlab/terrains`](src/rpl_mjlab/terrains) | Simplified terrain geometry, height sampling, and terrain rays. |
| [`src/rpl_mjlab/learning`](src/rpl_mjlab/learning) | Expert and distillation presets, PPO-MA and DAgger-MA trainers, task adapter, and artifacts. |
| [`src/rpl_mjlab/sim2sim`](src/rpl_mjlab/sim2sim) | MuJoCo playback, Unitree DDS bridge, dual-depth publishing, and ONNX policy. |
| [`src/rpl_mjlab/_vendor`](src/rpl_mjlab/_vendor) | Pinned sampling, rewards, policy, and camera components with provenance and licenses. |
| [`scripts`](scripts) and [`tests`](tests) | CPU and GPU checks, sim2sim tests, and the checked-in joint-control fixture. |
