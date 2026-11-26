# Train and play RPL teachers in MJLab

The teacher uses the same MJLab task, 29-joint controller, and **Simplified** terrain for training and playback. The trained checkpoint supplies the actor weights and observation groups. Playback uses the lower- and upper-body Gaussian means in released motor order. [Phase 3 validation](PHASE_3_VALIDATION.md) · [Pinned PPO-MA evaluation](../../RPL/thirdparty/holosoma/src/holosoma/holosoma/agents/ppo/ppo_ma.py)

## Train

Run these commands from `RPL-mjlab` with the pinned `mjlab` checkout next to it. Select the CUDA profile supported by your server. The wrapper also accepts `cu126` and `cpu`.

```bash
./mjlab-env.sh sync cu130
./mjlab-env.sh install
```

Start with a two-iteration stones run to verify device access, training, and checkpoint creation on the server.

```bash
./mjlab-env.sh run python -m rpl_mjlab.learning.train stones \
  --device cuda:0 --num-envs 8 --iterations 2 --output logs/teacher-smoke-stones
./mjlab-env.sh run python -m rpl_mjlab.learning.play stones \
  logs/teacher-smoke-stones/model_00001.pt --device cuda:0 --headless --num-envs 2 --steps 64
```

Select the expert you want to train. The commands below use the released world counts and the released 50,000-iteration preset. Stones and stairs use four visible GPUs and 4,096 worlds per GPU. Slopes uses one GPU and 4,096 worlds. `--num-envs` is the total across ranks. The output directory must be new. Released-size memory use and multi-GPU NCCL remain server checks. [Released expert presets](../../RPL/rpl_training/config_values/experiment.py)

```bash
./mjlab-env.sh run torchrun --standalone --nproc-per-node=4 \
  -m rpl_mjlab.learning.train stones --device cuda --output logs/teachers/stones

./mjlab-env.sh run torchrun --standalone --nproc-per-node=4 \
  -m rpl_mjlab.learning.train stairs --device cuda --output logs/teachers/stairs

./mjlab-env.sh run python -m rpl_mjlab.learning.train slopes \
  --device cuda:0 --output logs/teachers/slopes
```

Each run writes a config, TensorBoard events, and matching `.pt` and `.onnx` files. The first checkpoint has index 0. The final checkpoint of a fresh 50,000-iteration run is `model_49999.pt`. To resume, pass `--resume path/to/model_NNNNN.pt`, choose a new output directory, and set `--iterations` to the number of additional updates. [Resume behavior](PHASE_3_VALIDATION.md#source-behavior)

## Play

Load the `.pt` file. The default MJLab Viser viewer prints its loopback URL, typically `http://127.0.0.1:8080`. Use `--viewer native` for the desktop MuJoCo viewer or `--headless` for a rollout with an exact step limit and metrics by terrain route.

```bash
# Watch a learned stones teacher stand.
./mjlab-env.sh run python -m rpl_mjlab.learning.play stones \
  logs/teachers/stones/model_49999.pt --level 0 --forward-mps 0

# Watch a learned stairs teacher walk on the descent route.
./mjlab-env.sh run python -m rpl_mjlab.learning.play stairs \
  logs/teachers/stairs/model_49999.pt --route stairs_down --level 2 --forward-mps 0.5

# Exercise both stair directions with sampled training commands.
./mjlab-env.sh run python -m rpl_mjlab.learning.play stairs \
  logs/teachers/stairs/model_49999.pt --device cuda:0 --headless --steps 1000 --seed 7
```

Omit `--forward-mps` to sample locomotion commands as in training. Set it to zero for standing or a speed in the preset range for a fixed sagittal walking command. The fixed command is a playback diagnostic with zero yaw and lateral commands. The task still uses its ACCAD arm targets and perturbations. Set `--route` to choose a terrain direction and `--level` to hold the row fixed across resets. A headless run without a route starts one world per terrain column by default and reports early terminations, timeouts, forward velocity error, and both mean step rewards. For checkpoint comparisons, hold the world count, seed, route, level, and playback options fixed.

## Review and verification

- Compared the three preset configurations, environment counts, and seeds against the pinned release. Seven PPO methods matched the pinned source at the Python syntax-tree level, including the loss, GAE, KL, learning-rate, and gradient-reduction methods. The fixed-batch runtime comparison again measured a maximum absolute difference of 1.33e-6 after one optimizer update.
- The distributed trainer now skips a minibatch on every rank if any rank has a non-finite total loss. The released code checks the loss locally before the gradient collective. The synchronized guard preserves the finite update and prevents ranks from entering different collectives. [Regression script](../scripts/check_ppo_distributed.py)
- The release bundles fine-tuned checkpoint runs tagged `ft-lbdelay`. The from-scratch commands use the released public training presets and their starting settings. Playback applies the selected MJLab task's settings to the loaded weights. [Source experiment definitions](../../RPL/rpl_training/config_values/experiment.py) · [Packaged checkpoints](../src/rpl_mjlab/assets/models)
- Short local training runs and headless playback exercised CPU and CUDA. Playback loaded a fresh MJLab checkpoint and a bundled original teacher, covered both stair directions, and exercised fixed standing and walking commands. Viser and the native viewer completed bounded runs. The local native graphics backend exited with SIGILL on its default OpenGL path. The native viewer worked with `LIBGL_ALWAYS_SOFTWARE=1`. Full training and learned-policy quality remain server work.
- The CPU environment checks also matched the released observation layout, scaling, and history, checked sampled and fixed commands, and compared all 245 weighted reward terms.

Validation logs are saved in the workspace under `artifacts/reference/teacher-play/`.
