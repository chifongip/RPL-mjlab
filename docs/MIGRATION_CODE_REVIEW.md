# RPL migration code review

Reviewed RPL-MJLab `bf242f9` against the pinned RPL, Holosoma, and local MJLab checkouts. The executable presets and trainers govern the port. Fresh CPU and CUDA checks support parity for finite-input PPO-MA and DAgger-MA training. The follow-up fixes cover reward handling, training diagnostics, and depth fixture validation. [Pinned revisions](../MIGRATION_PLAN.md#pinned-references) · [Approved simulator and terrain differences](SIMULATOR_BACKEND_DIFFERENCES.md)

## Findings

1. **Non-finite rewards.** The reviewed port inherited MJLab's zero substitution for `NaN`, `+Inf`, and `−Inf`, which changed PPO returns and advantages. The RPL reward manager now preserves those values when it assembles the rewards used by PPO. With an injected shared term, both implementations return `[0.04, NaN, +Inf, −Inf]` and non-finite normalized advantages. Tests also cover a term assigned to one body and PPO's synchronized skip on two ranks. [RPL reward manager](../src/rpl_mjlab/tasks/reward_manager.py) · [Holosoma reward manager](https://github.com/amazon-far/holosoma/blob/91647eed1ba82db3b242cd1057035ab76b63c5c0/src/holosoma/holosoma/managers/reward/manager.py#L354) · [Source probe](../artifacts/reference/migration-review/nonfinite-reward-source.json) · [Corrected port probe](../artifacts/reference/review-fixes/nonfinite-reward-port.json)
2. **Training telemetry.** Both trainers now log weighted rewards by term over completed episodes, terrain levels and maximum levels by route, and curriculum scales. Weighted and raw episode sums use the released normalization by maximum episode duration. The released presets disable raw reward logging by default. Pass `--log-raw-episode` to record it. [Port logger](../src/rpl_mjlab/learning/logging.py) · [Holosoma logger](https://github.com/amazon-far/holosoma/blob/91647eed1ba82db3b242cd1057035ab76b63c5c0/src/holosoma/holosoma/agents/modules/logging_utils.py#L125) · [Before the fix](../artifacts/reference/migration-review/checkpoints-and-telemetry.json)
3. **Depth fixture device.** The fixture uses device-local Torch RNG for camera poses and FOV. Captures now record the device, and the check rejects a CPU/CUDA mismatch before running the camera. Existing untagged fixtures accept an explicit `--fixture-device`. The matching CUDA comparison reproduced the audit's maximum raw-depth difference of `5.36e-6 m` and processed difference of `7.15e-7 m`. [Fixture commands](PHASE_4_VALIDATION.md#reproduce-parity-fixtures) · [Tagged CUDA comparison](../artifacts/reference/review-fixes/depth-tagged-cuda.log)

## Checks in order

| Step | Result |
| --- | --- |
| 1. Pin the inputs | Verified all 303 bundled asset hashes. Regenerated the source presets and compared all three expert algorithms and the student algorithm, including model definitions, seeds, optimizer settings, rollout and minibatch sizes, and schedules. Checked observation term order, scale, noise and history, reward weights and body routing, joint limits, armatures, and the camera preset. The bundled teacher and camera asset paths use the port's package layout. |
| 2. Check control and environment state | Reran CPU checks for commands, height queries, observation history, hand Jacobians, ACCAD timing, and 245 weighted reward cases. The CPU and CUDA live fixtures covered the Simplified atlas, staggered resets, timeout observations, force initialization, and curriculum cadence. The CUDA flat control comparison reproduced a joint RMS difference of `0.00474 rad` against IsaacGym. |
| 3. Trace PPO-MA | Replayed lower- and upper-body actions, rewards, episode boundaries, timeout bootstrap, GAE, symmetry, KL scheduling, and separate optimizers. A fresh CUDA stairs run produced finite weights and 20 optimizer steps per actor and critic. The two-rank test confirmed that a non-finite PPO loss on one rank skips the minibatch on both ranks. |
| 4. Trace DAgger-MA | Checked student actions sent to the environment, target actions from all four frozen teacher routes, per-body and per-terrain MSE, minibatch updates, and checkpoint state. A fresh CUDA run produced finite weights and 20 optimizer steps per actor. A scheduler-only replay matched both learning rates across all 20,000 iteration indices and after optimizer restore at five indices spanning warm-up, cosine decay, and stop. |
| 5. Check checkpoint, export, and playback contracts | Verified the fresh smoke checkpoints and ONNX files. The server-resumed student's ONNX matched PyTorch within `9.31e-8` on captured observations. The pinned suites passed 70 RPL training tests and eight simulator and policy tests. Both official students completed the 250-step headless MuJoCo course without falling. |

The fixed-stream replay used each learner's own rollout and update functions on the same observations and reward sequence. It exercised 24 rollout steps and all 20 minibatch updates per optimizer. The deterministic replay isolates the algorithms from simulator dynamics.

| Learner | Max absolute rollout difference | Max absolute parameter difference after the update |
| --- | ---: | ---: |
| PPO-MA | `1.91e-6` | `5.49e-7` |
| DAgger-MA | `1.43e-6` | `4.11e-8` |

The workspace stores the original review's fixtures, probe scripts, and logs under `artifacts/reference/migration-review/`. The earlier four-rank NCCL runs covered the runtime at the original review revision. The original two-process sim2sim test with a fully trained MJLab student remains pending. [Full update replay](../artifacts/reference/migration-review/full-update-port.log) · [Preset comparison](../artifacts/reference/migration-review/presets.json) · [Four-GPU results](PHASE_5_SERVER_VALIDATION.md) · [Post-training test](STUDENT_TRAIN_AND_SIM2SIM.md#validate-sim2sim)

## Follow-up verification

- CPU and CUDA rollout tests confirmed the per-body rewards, episode reward diagnostics, and curriculum readings. The full fixed-stream learner replay passed again. Two Gloo ranks skipped each injected invalid reward and then made identical finite updates. [Full replay](../artifacts/reference/review-fixes/full-update.log) · [Two-rank PPO test](../artifacts/reference/review-fixes/ppo-distributed.log)
- The CUDA stairs checkpoint resumed from the audit smoke run. DAgger trained and resumed for one update each. TensorBoard held 46 weighted reward terms and the curriculum diagnostics in each run. Enabling `--log-raw-episode` added 46 raw terms. The resumed DAgger export matched PyTorch within `9.69e-8` on 160 captured observations. [TensorBoard and checkpoint checks](../artifacts/reference/review-fixes/verified-telemetry.json) · [ONNX comparison](../artifacts/reference/review-fixes/student-onnx.json)
- Tagged CPU and CUDA captures passed their same-device checks. The validator rejected a CPU capture paired with CUDA and accepted the archived CPU fixture with `--fixture-device cpu`. [CPU comparison](../artifacts/reference/review-fixes/depth-tagged-cpu.log) · [Cross-device rejection](../artifacts/reference/review-fixes/depth-cross-device.log)

### Training-loop synchronization

PPO-MA batches the existing post-clipping gradient checks on the device and transfers detached minibatch metrics together at the end of each update. Both learners defer completed-episode reporting to the rollout boundary and retain the same last-100-episode window. The loss equations, gradient reduction and clipping, learning-rate schedules, and optimizer steps follow the prior implementation. [PPO update](../src/rpl_mjlab/learning/ppo_ma.py) · [Episode logger](../src/rpl_mjlab/learning/logging.py)

The fixed CPU rollout and all 20 minibatch steps per network reproduced the prior port's PPO parameters and metrics bit for bit. PPO-MA and DAgger-MA still matched the pinned Holosoma full-update fixture within the original tolerance. Two Gloo ranks skipped non-finite losses and a finite loss with a non-finite gradient, then performed an identical healthy update. The before-and-after TensorBoard replay matched exactly, and the one-update CPU runs produced finite checkpoints and valid ONNX exports. [Distributed check](../scripts/check_ppo_distributed.py)

The RTX 6000 Ada server ran paired fresh benchmarks using `9a132b3` and the two runtime files from `be12c06`. Both modes used `NXN`, seed 1, and matching world counts. Each run completed 14 updates. The table measures the mean time between TensorBoard events for updates 4–13, including the logging work between updates. [Benchmark configuration, logs, and summary](../artifacts/reference/training-ab-be12c06/summary.json)

| Workload | Total worlds | Baseline seconds/update | Batched seconds/update | Throughput change |
| --- | ---: | ---: | ---: | ---: |
| Slopes PPO, one GPU | 4,096 | 2.478 | 2.376 | +4.3% |
| Stones PPO, four GPUs | 16,384 | 3.946 | 3.872 | +1.9% |
| Mixed DAgger, four GPUs | 8,192 | 5.711 | 5.704 | +0.1% |

The DAgger difference was smaller than the variation between individual timed updates. The benchmark exercised the shared episode logger and the PPO-specific changes.

### Learner forward passes

PPO-MA reuses the differentiable actor mean for the symmetry loss with the released deterministic actors. The original policy-sampling call still advances the RNG, and configurations with stochastic activations or dropout retain the second forward. The DAgger-MA vision encoder uses only the last query in the final self-attention block during gradient-enabled training with zero dropout and last-token aggregation. All input tokens still contribute as keys and values. The full sequence path serves rollout, evaluation, export, and other aggregation modes. [PPO update](../src/rpl_mjlab/learning/ppo_ma.py) · [Vision encoder](../src/rpl_mjlab/_vendor/holosoma/ppo/vision_transformer.py)

The pinned Holosoma replay passed all 20 minibatch updates per network. Maximum absolute parameter differences were `9.89e-7` for PPO and `3.63e-8` for DAgger. Direct checks compared loss values, gradients, PPO RNG state and learning rates, and the dropout and inference paths. The two-rank PPO non-finite-loss and gradient checks also passed. Both CUDA trainers ran from scratch and resumed older checkpoints, advancing those optimizer counters from 100 to 120. The resumed DAgger ONNX passed the headless original RPL sim2sim test with both depth cameras and loopback motor commands.

The four RTX 6000 Ada GPUs ran six updates per trial with seed 1 and matched world counts. The baseline was `bf8f11e`. The server ran the two changed source files in an isolated copy. The timings average updates 2–5. Every run finished on four NCCL ranks, recorded 120 optimizer steps per network, and produced finite checkpoints and valid ONNX exports. [Benchmark summary](../artifacts/reference/server-learner-fastpaths.cBAHHQ/summary.json)

| Workload | Total worlds | Rank-0 learner seconds before → after | Aggregate transitions/s before → after |
| --- | ---: | ---: | ---: |
| Stones PPO | 16,384 | 1.490 → 1.103 | 168,863 → 202,290 |
| Mixed DAgger | 8,192 | 3.423 → 3.035 | 40,357 → 43,915 |
