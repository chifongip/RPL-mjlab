# Phase 4 · DAgger-MA depth student

The local MJLab task now distills the four released terrain teachers into a dual-depth student. It uses the approved **Simplified** terrain atlas. Both body policies train with the released supervised loss. The student supplies the actions used to advance the simulator, and the frozen terrain-routed teachers supply the target actions. [RPL experiment](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/config_values/experiment.py) · [Pinned DAgger-MA](https://github.com/amazon-far/holosoma/blob/91647eed1ba82db3b242cd1057035ab76b63c5c0/src/holosoma/holosoma/agents/dagger/dagger_ma_moe.py)

## Source contract

| Component | Behavior |
| --- | --- |
| Routing | Stones, slopes, stairs up, stairs down in released order. The 20 atlas columns split 7/3/5/5. Both stair keys remain distinct and their bundled checkpoints are byte-identical. |
| Teacher inputs | Both actors consume the 575-value teacher state. The lower-body CNN also consumes 160 height-map values. |
| Student inputs | The lower body consumes 575 state values, 5,184 depth values, and two velocity command values. The upper body consumes 575 state values. Both output actions in released joint order. |
| Depth | Front and rear torso cameras cast 240×135 rays with per-world randomized extrinsics and horizontal FOV. The source kernel computes optical depth through the bundled robot-link meshes. The static ray mesh comes from the compiled MJLab terrain atlas. |
| Temporal processing | Capture runs at 10 Hz. Depth noise, dropout, shared terrain-biased occlusion, clipping, bicubic antialiased resize to 48×27, and the two-frame delay follow the source. Camera delay clears for reset worlds. The two-frame observation history is retained and each world's five-step push counter restarts on reset. |
| Student update | The lower model uses separate camera CNNs, 32 channel tokens, velocity-conditioned camera masking, and the released vision transformer. The upper model is an MLP. Each policy uses MSE with Adam, 24 steps per rollout, five epochs, four minibatches, 100 iterations of linear warmup, and the released cosine schedule. |

The checkpoint stores both actor and optimizer states and the environment episode tracker. Resume reloads the teachers from the supplied routes. It uses the saved iteration label and the source's scheduler construction and optimizer-only restore, which can change the effective learning rate after resume during warmup. Output includes matching opset-14 ONNX student policies. [Source checkpoint and schedule](https://github.com/amazon-far/holosoma/blob/91647eed1ba82db3b242cd1057035ab76b63c5c0/src/holosoma/holosoma/agents/dagger/dagger_ma.py) · [MJLab learner](../src/rpl_mjlab/learning/dagger_ma.py)

## Validation

| Check | Result |
| --- | --- |
| Reference actor initialization | Exact equality across 88 tensors. |
| Fixed routed teacher and student actions, MSE, and warmup learning rates | Maximum absolute difference 2.86e-6. Both actors and all four routes exercised. |
| One optimizer update per student | Maximum parameter difference 3.35e-8 across 88 tensors. |
| Raw depth on flat ground, at a stair edge, and with a robot mesh in view | Maximum absolute difference 6.44e-6 m. Randomized camera poses also passed. |
| Processed depth and reset behavior | Maximum absolute differences 5.96e-7 m after resize and 4.17e-7 in normalized delayed observations. Selective resets retained the observation history and preserved the global capture clock. |
| Training | One CPU iteration at one world, two CUDA iterations at 20 worlds, and one resumed CUDA iteration. A two-process CPU run also passed. |
| Checkpoint and export | Both CUDA optimizers advanced from 40 to 60 steps on resume. The tested ONNX outputs matched PyTorch within 7.45e-8 for forward, zero, and backward velocity inputs. |
| Teacher lookup | The bundled checkpoint tree and a W&B file override with a mocked download passed. A separate 20-world CUDA update used a newly trained MJLab stones checkpoint alongside the three remaining bundled routes. |
| Regression | All 15 released depth tests passed in Holosoma. The Phase 3 fixed-batch PPO-MA parity check passed again after restoring the shared module definitions. |

The reference depth fixture compared the same geometry in both implementations. The full MJLab rollout uses the approved Simplified surfaces, whose contacts and rendered terrain differ from the original rough atlas. The CUDA tests used the local RTX 4090 Laptop GPU. Phase 5 tested the official students in the headless MuJoCo course and measured distillation at 8,192 worlds across four NCCL ranks. [Terrain and simulator differences](SIMULATOR_BACKEND_DIFFERENCES.md) · [Local Phase 5 results](PHASE_5_VALIDATION.md) · [GPU server results](PHASE_5_SERVER_VALIDATION.md)

## Run

Use the student guide for smoke tests, full distillation, teacher overrides, resume, and the post-training end-to-end sim2sim test. [Student training and sim2sim guide](STUDENT_TRAIN_AND_SIM2SIM.md)

## Reproduce parity fixtures

To regenerate the reference fixtures, activate the pinned Holosoma environment described in the baseline guide. From the port root, run the capture commands with its Python. Run the check commands with the MJLab UV wrapper. The local workspace stores the fixtures and named validation logs under `artifacts/reference/phase4/`. [Reference environment](BASELINE_VALIDATION.md#regenerate-reference-fixtures)

Use the same CPU or CUDA device type for depth capture and comparison. For CUDA, set `device=cuda:0` and use a separate fixture path. For an older untagged fixture, pass its original device type with `--fixture-device cpu` or `--fixture-device cuda` during the check.

```bash
dest=artifacts/reference/phase4
device=cpu
depth_fixture="$dest/depth-cpu.pt"
mkdir -p "$dest"
OMP_NUM_THREADS=2 python -B scripts/check_dagger_ma.py capture "$dest/dagger-fixture.pt"
OMP_NUM_THREADS=2 python -B scripts/check_distillation_depth.py capture "$depth_fixture" --device "$device"
OMP_NUM_THREADS=2 ./mjlab-env.sh run python -B scripts/check_dagger_ma.py check "$dest/dagger-fixture.pt"
OMP_NUM_THREADS=2 ./mjlab-env.sh run python -B scripts/check_distillation_depth.py check "$depth_fixture" --device "$device" --lifecycle
```
