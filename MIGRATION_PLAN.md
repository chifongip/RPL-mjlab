# RPL migration plan

Reproduce the released Unitree G1 29-DoF training workflow in MJLab. Train PPO-MA teachers, distill a dual-depth student with DAgger-MA, then test its ONNX export in the bundled RPL-MJLab sim2sim application. The pinned source governs presets and behavior. The paper supplies the method and evaluation context. [RPL release](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/README.md) · [Paper, revision 3](docs/2602.03002v3.pdf) · [Paper and source differences](docs/PAPER_SOURCE_DIFFERENCES.md)

## Progress

| Phase | Status | Evidence |
| --- | --- | --- |
| 0 · UV and IsaacGym baseline | Complete · `30f6a51`, `06049f3` | Editable MJLab in UV, CPU and CUDA native training smoke runs, CPU IsaacGym reference runs and fixtures. [Baseline](docs/BASELINE_VALIDATION.md) |
| 1 · Model and controller | Complete · `2c722d7`, `1e8707b` | Released 29 joints, 32 bodies, 200 Hz physics, 50 Hz control, and packaged robot, motions, teachers, and sim2sim assets. [Baseline](docs/BASELINE_VALIDATION.md) · [Asset inventory](src/rpl_mjlab/assets/README.md) |
| 2 · Environment and task terms | Complete · `6f49c05` | CPU and CUDA validated Simplified terrain, commands, ACCAD references, observations, resets, curricula, perturbations, and both reward streams. The pre-PPO review verified the curriculum cadence on steps without resets and the training reset path. [Validation and commands](docs/PHASE_2_VALIDATION.md) |
| 3 · PPO-MA experts | Complete · smoke-tested | Fixed-batch parity, CPU and CUDA expert training, two-rank CPU execution, checkpoint resume, ONNX output, and MJLab teacher playback. [Phase 3 validation](docs/PHASE_3_VALIDATION.md) · [Train and play](docs/TEACHER_TRAIN_AND_PLAY.md) |
| 4 · DAgger-MA student | Complete · smoke-tested | Four teacher routes, dual-depth parity and staggered resets, both student updates, CUDA resume, and ONNX output. [Validation and commands](docs/PHASE_4_VALIDATION.md) |
| 5 · Released-model acceptance | Complete · local and server smoke-tested | Official teachers and students evaluated in IsaacGym and MJLab. Both released student exports and the Holosoma re-export passed the headless MuJoCo course check. Four-rank NCCL tests covered released total batch sizes. [Local validation](docs/PHASE_5_VALIDATION.md) · [Server validation](docs/PHASE_5_SERVER_VALIDATION.md) |
| Standalone setup and sim2sim | Migrated | Use separate UV projects for training and sim2sim. Launch playback with the bundled simulator and policy. [Setup and validation](docs/STUDENT_TRAIN_AND_SIM2SIM.md#run-sim2sim) |
| Post-training · End-to-end student sim2sim | Pending · requires a fully trained MJLab student | Run the student's ONNX with the migrated viewer and policy processes, DDS bridge, and shared-memory depth feed. [End-to-end procedure](docs/STUDENT_TRAIN_AND_SIM2SIM.md#validate-sim2sim) |

The follow-up code review confirmed finite-input training parity. Its fixes restore the released non-finite reward behavior and training diagnostics and validate the device used for depth fixtures. [Source parity audit](docs/MIGRATION_CODE_REVIEW.md)

**Terrain decision.** The active implementation is **Simplified**. It uses flat-topped stones with gaps, planar slopes, and level stair treads with vertical risers. The mixed atlas uses the released distillation column split of 7 stones, 3 slopes, 5 stairs up, and 5 stairs down. The three single-family profiles correspond to the released stone, stair, and slope experts. The mixed expert rollout in Phase 2 is an environment validation fixture on the distillation atlas. [Terrain and simulator differences](docs/SIMULATOR_BACKEND_DIFFERENCES.md#simplified-terrain-implementation) · [Archived rough-terrain experiments](docs/ROUGH_TERRAIN_EXPERIMENTS.md)

## Pinned references

| Source | Commit | Use |
| --- | --- | --- |
| [RPL](https://github.com/amazon-far/RPL/tree/1ca0250ba3745381cfbfb2b72ebcf55e995076da) | `1ca0250ba3745381cfbfb2b72ebcf55e995076da` | Resolved presets, training assets, parity tests, and evaluation |
| [Holosoma](https://github.com/amazon-far/holosoma/tree/91647eed1ba82db3b242cd1057035ab76b63c5c0) | `91647eed1ba82db3b242cd1057035ab76b63c5c0` | Sim2sim inference package and PPO-MA, DAgger-MA, terrain, and depth reference |
| [MJLab](https://github.com/mujocolab/mjlab/tree/d872bfd2b048da657345c07669172fa284b38abf) | `d872bfd2b048da657345c07669172fa284b38abf` | Installed training simulator package and baseline UV resolutions |
| [Unitree SDK2 Python](https://github.com/unitreerobotics/unitree_sdk2_python/tree/432dd0655d0c88c301d53762c932ce88ebc35563) | `432dd0655d0c88c301d53762c932ce88ebc35563` | G1 sim2sim DDS messages and bridge transport |
| [InstinctMJ](https://github.com/project-instinct/InstinctMJ/tree/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb) | `6edbc19` | Terrain research used in the archived experiments |

The training and sim2sim setups install pinned dependencies into separate UV environments. Both resolve RPL assets from their installed package. An upstream checkout is used when regenerating the original IsaacGym fixtures. Record the provenance and licenses of any source copied into the port. Create one Conventional Commit after each completed stage. [Local setup](README.md#local-setup) · [Reference capture](docs/BASELINE_VALIDATION.md#regenerate-reference-fixtures) · [Vendored sampler](src/rpl_mjlab/_vendor/holosoma/README.md) · [RPL attribution](src/rpl_mjlab/_vendor/rpl/NOTICE)

## Standalone setup and sim2sim validation

The project lock installed the pinned MJLab package from the local UV cache. All five RPL validation tasks registered, and the 22-world Simplified terrain check passed on CPU. The lock resolves the CPU, CUDA 12.6, and CUDA 13.0 profiles to their respective PyTorch builds.

The sim2sim lock retains the released MuJoCo and Cyclone DDS versions. The packaged Unitree state checksum uses the SDK's packet layout and polynomial. Arm IK builds symbolic forward kinematics from the same reduced Pinocchio model and uses the same objective, limits, and IPOPT settings. [Unitree SDK license](src/rpl_mjlab/_vendor/unitree_sdk2/LICENSE) · [Parity tests](tests/sim2sim/test_compatibility.py)

A fresh sim2sim UV install passed 15 tests. Both bundled ONNX models completed 250 headless control steps with 50 dual-camera frames and no falls. In a headless loopback DDS run, one simulator served a smoke-trained MJLab export and then the bundled Holosoma policy. It published 110 dual-camera frames and received 76 distinct 29-joint motor targets. The depth buffer survived both policy exits and was released when the simulator stopped. A launcher smoke also recorded and closed an MP4. [Validation commands](docs/STUDENT_TRAIN_AND_SIM2SIM.md#validate-sim2sim)

## Phase 3 · PPO-MA experts

1. Port the pinned PPO-MA implementation and model definitions into `src/rpl_mjlab/learning/`. Preserve separate actors, critics, optimizers, and storage, the lower-body height-map CNN, the upper-body MLP, symmetry augmentation, and adaptive learning rate. [PPO-MA implementation](https://github.com/amazon-far/holosoma/blob/91647eed1ba82db3b242cd1057035ab76b63c5c0/src/holosoma/holosoma/agents/ppo/ppo_ma.py) · [RPL algorithm presets](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/config_values/algo.py)
2. Adapt `RplEnv` for named observations, lower-body then upper-body actions, separate reward streams, and timeouts. Preserve the zero-action `reset_all()` warm-up and the source's random initialization of episode lengths. Bootstrap timeouts from the final critic observation. Preserve curriculum checkpoint state and the source's rank synchronization. [MJLab task](src/rpl_mjlab/tasks/environment.py) · [Review and adapter contract](docs/PHASE_2_VALIDATION.md#pre-ppo-review)
3. Start with stones, then run directional stairs and slopes. The released presets use 16,384 total worlds for stones and stairs and 4,096 for slopes, with 50,000 iterations and 24 steps per rollout. Preserve both stair routing keys. The two shipped stair checkpoints have the same SHA-256. Record the effective batch size and rank count for every run. [Expert presets](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/config_values/experiment.py) · [Bundled teachers](src/rpl_mjlab/assets/models)

**Exit criteria.** Compare fixed-batch actor and critic outputs, losses, timeout returns, and one optimizer update. Run and resume short jobs on the local CPU and GPU and verify the distributed update on two CPU ranks. Phase 5 covers matched released-policy evaluation and production-size server smoke tests with NCCL. [Phase 3 validation](docs/PHASE_3_VALIDATION.md) · [Speed-limit evidence](docs/SIMULATOR_BACKEND_DIFFERENCES.md#joint-speed-limits)

## Phase 4 · DAgger-MA student

1. Load both teacher networks for each route from the bundled checkpoints. Preserve route order and terrain proportions. Validate local lookup, per-terrain W&B overrides, and replacement with newly trained teachers. [Distillation experiment](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/config_values/experiment.py) · [MoE routing and trainer](https://github.com/amazon-far/holosoma/blob/91647eed1ba82db3b242cd1057035ab76b63c5c0/src/holosoma/holosoma/agents/dagger/dagger_ma_moe.py)
2. Match the released front and rear torso cameras, ray projection, self-occlusion, and FOV randomization. Preserve 240×135 input rays, 48×27 output, 10 Hz capture, a two-frame delay, and a two-frame stack updated every five policy steps. Match the noise, dropout, shared terrain-dependent occlusion, clipping before resize, and bicubic antialiasing. Verify retention across staggered resets. [Camera preset](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/config_values/camera.py) · [Depth tests](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/tests/test_warp_depth_falcon.py)
3. Keep the five-frame, 575-value actor state, the lower-body vision transformer, the upper-body MLP, and the released scheduling and regression for both policies. Preserve the 32 channel tokens and independent camera-CNN initialization. The released run uses 8,192 total worlds and 20,000 iterations. [Student architecture](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/config_values/algo.py) · [Paper and source differences](docs/PAPER_SOURCE_DIFFERENCES.md)

**Exit criteria.** Compare raw and processed depth on flat ground, a stair edge, and robot-link occlusion. Compare fixed teacher and student actions and one update. Run and resume distillation with finite updates for both body policies and all routes.

## Phase 5 · ONNX and training acceptance

1. Export `actor_obs_lower_body` and `actor_obs_upper_body` with the 29-value `action` output in released motor order. Compare ONNX with PyTorch on captured observations, then exercise the bundled release course with the headless harness. [Sim2sim contract](src/rpl_mjlab/sim2sim/policy.py) · [Headless harness](scripts/check_release_sim2sim.py)
2. Compare matched seeds, obstacle directions, difficulty levels, walking and standing commands, and hand perturbations. Report traversal, falls and timeouts, tracking errors, per-body returns, throughput, and device memory. Use the source seed ranges to contextualize the results on different terrain and physics. [RPL evaluation](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/training_runs/eval_teacher.py) · [Paper benchmarks](docs/2602.03002v3.pdf)

**Local exit criteria.** Pass the numerical ONNX and standalone scene checks. Run the matched comparison with the released teachers and students and resolve source-code mismatches. Save resolved smoke configurations, commands, checkpoints, ONNX files, logs, and measured changes in closed-loop behavior. [Local acceptance results](docs/PHASE_5_VALIDATION.md)

**Server exit criteria.** Run one update at each released total world count, verify NCCL on the four available GPUs, and measure throughput and device memory. Resume the stones expert and student for one update each. Verify the saved checkpoints and exports. [Server results](docs/PHASE_5_SERVER_VALIDATION.md)

## Post-training end-to-end acceptance

Play the trained teacher `.pt` checkpoints in MJLab. Distill them into a student and load its `.onnx` in the bundled sim2sim application. Confirm live depth and motor commands across the two processes, and record standing, walking, and a terrain traversal on the released course. [Teacher playback](docs/TEACHER_TRAIN_AND_PLAY.md#play) · [Student training and end-to-end procedure](docs/STUDENT_TRAIN_AND_SIM2SIM.md)
