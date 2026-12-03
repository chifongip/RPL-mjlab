# Train and play RPL teachers in MJLab

The teacher uses the same MJLab task, 29-joint controller, and **Simplified** terrain for training and playback. The trained checkpoint supplies the actor weights and observation groups. Playback uses the lower- and upper-body Gaussian means in released motor order. [Phase 3 validation](PHASE_3_VALIDATION.md) · [Pinned PPO-MA evaluation](https://github.com/amazon-far/holosoma/blob/91647eed1ba82db3b242cd1057035ab76b63c5c0/src/holosoma/holosoma/agents/ppo/ppo_ma.py)

## Train

Run these commands from `RPL-mjlab` with UV installed. Select the CUDA profile supported by your server. The wrapper also accepts `cu126` and `cpu`.

```bash
./mjlab-env.sh sync cu130
```

Start with a two-iteration stones run to verify device access, training, and checkpoint creation on the server.

```bash
mkdir -p logs
smoke=$(mktemp -d logs/teacher-smoke.XXXXXX)
./mjlab-env.sh run python -m rpl_mjlab.learning.train stones \
  --device cuda:0 --num-envs 8 --iterations 2 --output "$smoke"
./mjlab-env.sh run python -m rpl_mjlab.learning.play stones \
  "$smoke"/*/model_00001.pt --device cuda:0 --headless --num-envs 2 --steps 64
```

Select the expert you want to train. The commands use the released world counts and 50,000 iterations. The stones and stairs examples use four visible GPUs with 4,096 worlds each. The slopes example uses one GPU with 4,096 worlds. `--num-envs` is the total across ranks. The server smoke tests used four ranks for each profile. [Released expert presets](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/config_values/experiment.py) · [Server results](PHASE_5_SERVER_VALIDATION.md)

```bash
./mjlab-env.sh run torchrun --standalone --nproc-per-node=4 \
  -m rpl_mjlab.learning.train stones --device cuda --output logs/teachers/stones

./mjlab-env.sh run torchrun --standalone --nproc-per-node=4 \
  -m rpl_mjlab.learning.train stairs --device cuda --output logs/teachers/stairs

./mjlab-env.sh run python -m rpl_mjlab.learning.train slopes \
  --device cuda:0 --output logs/teachers/slopes
```

The trainer prints its UTC-prefixed directory and writes the run config, TensorBoard events, and matching `.pt` and `.onnx` files there. `--output` selects the parent and defaults to `logs/ppo_ma/<profile>`. The first checkpoint has index 0. A fresh 50,000-iteration run ends at `model_49999.pt`. To resume, pass the checkpoint's full path to `--resume` and set `--iterations` to the number of additional updates. The resume job creates its own run directory under the selected parent. [Resume behavior](PHASE_3_VALIDATION.md#source-behavior)

TensorBoard records weighted episode rewards, terrain levels, and curriculum scales. Pass `--log-raw-episode` to include unweighted episode rewards.

For example, train with a fixed actor learning rate and a custom run name. [Shared training flags](../README.md#training-overrides)

```bash
./mjlab-env.sh run python -m rpl_mjlab.learning.train stones \
  --device cuda:0 --training.num-envs 4096 --training.seed 42 \
  --training.name stones-tuning --iterations 10000 \
  --save-interval 500 \
  --algo.config.schedule fixed --algo.config.actor-learning-rate 0.00002 \
  --algo.config.num-learning-epochs 4
```

## Play

Load the `.pt` file. The default MJLab Viser viewer prints its loopback URL, typically `http://127.0.0.1:8080`. Use `--viewer native` for the desktop MuJoCo viewer or `--headless` for a rollout with an exact step limit and metrics by terrain route.

```bash
stones_run=/absolute/path/to/stones-run-directory
stairs_run=/absolute/path/to/stairs-run-directory

# Watch a learned stones teacher stand.
./mjlab-env.sh run python -m rpl_mjlab.learning.play stones \
  "$stones_run/model_49999.pt" --level 0 --forward-mps 0

# Watch a learned stairs teacher walk on the descent route.
./mjlab-env.sh run python -m rpl_mjlab.learning.play stairs \
  "$stairs_run/model_49999.pt" --route stairs_down --level 2 --forward-mps 0.5

# Exercise both stair directions with sampled training commands.
./mjlab-env.sh run python -m rpl_mjlab.learning.play stairs \
  "$stairs_run/model_49999.pt" --device cuda:0 --headless --steps 1000 --seed 7
```

Omit `--forward-mps` to sample locomotion commands as in training. Set it to zero for standing or a speed in the preset range for a fixed sagittal walking command. The fixed command is a playback diagnostic with zero yaw and lateral commands. The task still uses its ACCAD arm targets and perturbations. Set `--route` to choose a terrain direction and `--level` to hold the row fixed across resets. A headless run without a route starts one world per terrain column by default and reports early terminations, timeouts, forward velocity error, and both mean step rewards. For checkpoint comparisons, hold the world count, seed, route, level, and playback options fixed.

Use the teacher `.pt` files as training targets for the student. The repository also bundles full-run MJLab-trained teacher checkpoints under [`src/rpl_mjlab/assets/checkpoints/mjlab/teacher`](../src/rpl_mjlab/assets/README.md) (for example `stepping_stones_columns/20261129_190715/model_49999.pt`, `stairs_down/20261128_160210/model_49999.pt`, and `slopes/20261130_214636/model_49999.pt`), while keeping distillation's default `--teacher-root` on the upstream `src/rpl_mjlab/assets/models`. The student guide covers passing each checkpoint to its terrain route and testing the resulting student ONNX in the bundled sim2sim application. [Distill and test the student](STUDENT_TRAIN_AND_SIM2SIM.md)

## Review and verification

- Compared the three preset configurations, environment counts, and seeds against the pinned release. Seven PPO methods matched the pinned source at the Python syntax-tree level, including the loss, GAE, KL, learning-rate, and gradient-reduction methods. The fixed-batch runtime comparison again measured a maximum absolute difference of 1.33e-6 after one optimizer update.
- The distributed trainer now skips a minibatch on every rank if any rank has a non-finite total loss. The released code checks the loss locally before the gradient collective. The synchronized guard preserves the finite update and prevents ranks from entering different collectives. [Regression script](../scripts/check_ppo_distributed.py)
- The release bundles fine-tuned checkpoint runs tagged `ft-lbdelay`. The from-scratch commands use the released public training presets and their starting settings. Playback applies the selected MJLab task's settings to the loaded weights. [Source experiment definitions](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/config_values/experiment.py) · [Packaged checkpoints](../src/rpl_mjlab/assets/models)
- Short CPU and CUDA runs checked checkpoint loading, both stair directions, and fixed standing and walking commands. Viser and the native viewer completed bounded runs. On the local host, the native viewer needed `LIBGL_ALWAYS_SOFTWARE=1` after the default OpenGL path exited with SIGILL.
- The CPU environment checks also matched the released observation layout, scaling, and history, checked sampled and fixed commands, and compared all 245 weighted reward terms.

Validation logs are saved in the workspace under `artifacts/reference/teacher-play/`.
