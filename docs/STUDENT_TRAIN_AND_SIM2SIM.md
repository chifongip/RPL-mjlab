# Train the depth student and test it in RPL sim2sim

Train the student in `RPL-mjlab` and load its ONNX export in the pinned `RPL/rpl_sim2sim` application. The student uses PPO-MA teacher checkpoints as training targets. Use the MJLab teacher playback guide to check those `.pt` checkpoints before distillation. [Teacher train and play](TEACHER_TRAIN_AND_PLAY.md) · [Pinned checkouts](../MIGRATION_PLAN.md#pinned-references)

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

Omit teacher overrides to use the bundled checkpoints. Use `--teacher-root` with a release-layout checkpoint tree, or set individual `--teacher ROUTE=PATH` overrides. A route can also use `wandb://ENTITY/PROJECT/RUN/FILE.pt` with configured W&B credentials. The runner prints the run directory and saves matching student `.pt` and `.onnx` files there. Resume from the `.pt` file. A fresh full run writes `model_19999.onnx` for sim2sim. [Checkpoint and schedule behavior](PHASE_4_VALIDATION.md#source-contract)

TensorBoard records weighted episode rewards, terrain levels, and curriculum scales. Pass `--log-raw-episode` to include unweighted episode rewards.

```bash
./mjlab-env.sh run python -m rpl_mjlab.learning.distill \
  --device cuda:0 --num-envs 20 --iterations 1 \
  --resume "$smoke"/*/model_00001.pt --output logs/distill-resume
```

The original RPL flag `--algo.config.ckpt-teacher` is an alias for `--teacher-root`. Use `--algo.config.ckpt-teacher-wandb.slopes URI` for a per-route override in the same syntax. To run without linear warmup or cosine decay, pass `--algo.config.use-warmup False` or `--algo.config.use-scheduler False`, respectively. [Shared training flags](../README.md#training-overrides)

## End-to-end test in the original RPL application

**Pending for a fully trained MJLab student.** Phase 5 passed the headless MuJoCo scene check with the shipped students and the re-exported Holosoma weights. The end-to-end test uses the released viewer and policy processes, Unitree SDK2 over DDS for robot state and motor commands, and shared memory for the front and rear depth cameras. [Headless results](PHASE_5_VALIDATION.md#inference-and-standalone-results)

Use the pinned `RPL` checkout on the host that will run both processes. If the release's `rplmujoco` and `rplinference` environments are missing, run `bash rpl_sim2sim/setup_env.sh` from `RPL` as described in the release. If the student was trained on the server, copy its `.onnx` to the playback host and use its absolute path. [Released setup and controls](../../RPL/README.md#sim2sim-mujoco)

Start the simulator from the `RPL` root in the first terminal.

```bash
bash rpl_sim2sim/run_sim.sh
```

From the `RPL` root in a second terminal, load the trained student.

```bash
bash rpl_sim2sim/run_policy.sh --task.model-path "/absolute/path/to/model_19999.onnx"
```

For keyboard control, pass `--no-joystick` to the simulator and `--task.velocity-input keyboard --task.state-input keyboard` to the policy. Press `9` in the MuJoCo window to release the band. Start the policy with `Start` on the gamepad or `]` on the keyboard, then switch to walking with `R2` or `=`. [Released start sequence and controls](../../RPL/README.md#3-walk)

For acceptance, confirm that the policy receives live views from both depth cameras, the robot responds to stand and walk commands, and it completes a recorded route on the released terrain course. Record the student checkpoint and ONNX hash, both terminal logs, the route and commands, and any falls or transport errors. The simulator can record video with `R` in the MuJoCo window.
