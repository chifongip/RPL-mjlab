# Train the depth student and test it in RPL sim2sim

Train the student in `RPL-mjlab` and load its ONNX export in the bundled MuJoCo sim2sim application. The student uses PPO-MA teacher checkpoints as training targets. Use the MJLab teacher playback guide to check those `.pt` checkpoints before distillation. [Teacher train and play](TEACHER_TRAIN_AND_PLAY.md) · [Pinned references](../MIGRATION_PLAN.md#pinned-references)

## Distill in MJLab

Run from `RPL-mjlab` with the local UV environment. The smoke command uses the bundled teachers. Twenty worlds cover all four routes. `--output` selects the parent for UTC-prefixed run directories and defaults to `logs/dagger_ma`. [UV setup](../README.md#local-setup)

```bash
mkdir -p logs
smoke=$(mktemp -d logs/distill-smoke.XXXXXX)
./mjlab-env.sh run python -m rpl_mjlab.learning.distill \
  --device cuda:0 --num-envs 20 --iterations 2 --output "$smoke"
```

The full preset uses 8,192 total worlds and 20,000 iterations. The example uses the four-GPU server and the final `.pt` from each fresh teacher run. Both stair routes use the checkpoint from the directional stairs preset. Use `--nproc-per-node=8` on an eight-GPU host for the released allocation of 1,024 worlds per rank. [Server smoke results](PHASE_5_SERVER_VALIDATION.md)

```bash
stones_checkpoint=/absolute/path/to/stones-run-directory/model_49999.pt
slopes_checkpoint=/absolute/path/to/slopes-run-directory/model_49999.pt
stairs_checkpoint=/absolute/path/to/stairs-run-directory/model_49999.pt

./mjlab-env.sh run torchrun --standalone --nproc-per-node=4 \
  -m rpl_mjlab.learning.distill --device cuda --output logs/students/released \
  --teacher stepping_stones_columns="$stones_checkpoint" \
  --teacher slopes="$slopes_checkpoint" \
  --teacher stairs_up="$stairs_checkpoint" \
  --teacher stairs_down="$stairs_checkpoint"
```

Omit teacher overrides to use the bundled upstream checkpoints under `src/rpl_mjlab/assets/models`. Use `--teacher-root` with a release-layout checkpoint tree (such as `src/rpl_mjlab/assets/checkpoints/mjlab/teacher` for the bundled MJLab-trained teachers), or set individual `--teacher ROUTE=PATH` overrides. A route can also use `wandb://ENTITY/PROJECT/RUN/FILE.pt` with configured W&B credentials. The runner prints the run directory and saves matching student `.pt` and `.onnx` files there. Resume from the `.pt` file. A fresh full run writes `model_19999.onnx` for sim2sim. [Checkpoint and schedule behavior](PHASE_4_VALIDATION.md#source-contract)

TensorBoard records weighted episode rewards, terrain levels, and curriculum scales. Pass `--log-raw-episode` to include unweighted episode rewards.

```bash
./mjlab-env.sh run python -m rpl_mjlab.learning.distill \
  --device cuda:0 --num-envs 20 --iterations 1 \
  --resume "$smoke"/*/model_00001.pt --output logs/distill-resume
```

The original RPL flag `--algo.config.ckpt-teacher` is an alias for `--teacher-root`. Use `--algo.config.ckpt-teacher-wandb.slopes URI` for a per-route override in the same syntax. To run without linear warmup or cosine decay, pass `--algo.config.use-warmup False` or `--algo.config.use-scheduler False`, respectively. [Shared training flags](../README.md#training-overrides)

## Play in MJLab

Load a student `.pt` checkpoint on the mixed distillation task with its dual depth cameras (for example, the bundled MJLab-trained student at `src/rpl_mjlab/assets/checkpoints/mjlab/student/20261202_013853/model_19999.pt`). Use the default Viser viewer, `--viewer native` for the desktop MuJoCo viewer, or `--headless` for rollout metrics across all four terrain routes.

```bash
student_run=src/rpl_mjlab/assets/checkpoints/mjlab/student/20261202_013853

# Watch a distilled student walk on the stairs descent route.
./mjlab-env.sh run python -m rpl_mjlab.learning.play student \
  "$student_run/model_19999.pt" --device cuda:0 --route stairs_down --level 2 --forward-mps 0.5

# Exercise all four mixed-terrain routes headlessly (20 worlds by default).
./mjlab-env.sh run python -m rpl_mjlab.learning.play student \
  "$student_run/model_19999.pt" --device cuda:0 --headless --steps 500
```

Omit `--forward-mps` to sample locomotion commands as in distillation, or pass `0` for standing. `--route` accepts `stepping_stones_columns`, `slopes`, `stairs_up`, or `stairs_down`, and `--level` holds a fixed terrain difficulty row from `0` through `9`. [Teacher playback options](TEACHER_TRAIN_AND_PLAY.md#play)

## Run sim2sim

The viewer and policy run as two processes on the same host. The simulator publishes robot state and receives motor commands over loopback DDS. The front and rear cameras publish depth through shared memory.

From `RPL-mjlab` on Linux x86-64, use UV to sync `sim2sim/.venv` from its own lockfile. The playback environment uses Python 3.10 for the released Cyclone DDS wheel and MuJoCo 3.17.0. Training continues to use the root `.venv` and its MJLab lockfile. [Setup script](../sim2sim-env.sh) · [Playback dependencies](../sim2sim/pyproject.toml)

```bash
./sim2sim-env.sh setup
```

Start the simulator in the first terminal. Plug an Xbox controller into the simulator host, or add `--no-joystick` for keyboard control.

```bash
./sim2sim-env.sh sim
```

In a second terminal, launch the policy with the default bundled Holosoma export or pass `--task.model-path` for the bundled MJLab student export or a fresh distillation run.

```bash
./sim2sim-env.sh policy
./sim2sim-env.sh policy --task.model-path src/rpl_mjlab/assets/checkpoints/mjlab/student/20261202_013853/model_19999.onnx
```

For keyboard control, pair `sim --no-joystick` with `policy --task.velocity-input keyboard --task.state-input keyboard`. Press `9` in the MuJoCo window to release the elastic band. Start the policy, then switch to walking. The policy prints the control guide at startup.

| Action | Xbox controller | Policy terminal |
| --- | --- | --- |
| Initialize pose | `A` + `X` | `i` |
| Start policy | `Start` | `]` |
| Toggle standing and walking | `R2` | `=` |
| Drive | Left stick for forward speed, right stick for yaw | `w`/`s`/`a`/`d` and `q`/`e` |
| Zero velocity | `L2` | `z` |
| Stop policy | `B` + `Y` | `o` |

In the MuJoCo window, `7` and `8` adjust the band length, `3` through `6` move its anchor, and `R` toggles recording to `logs/sim2sim/simulation.mp4`. Use `sim --help` and `policy --help` for other launch options.

## Validate sim2sim

Run the packaged scene, depth processing, and inference tests from `RPL-mjlab`.

```bash
./sim2sim-env.sh run python -m pytest -q tests/sim2sim
./sim2sim-env.sh run python scripts/check_release_sim2sim.py \
  src/rpl_mjlab/assets/sim2sim/models/rpl_holosoma_model_19999.onnx \
  --output logs/sim2sim/headless.json
```

For acceptance of a fully trained student, confirm that the policy receives live views from both depth cameras, the robot responds to stand and walk commands, and it completes a recorded route. Record the student checkpoint and ONNX hash, both terminal logs, the route and commands, and any falls or transport errors.
