# Phase 5 · GPU server acceptance

The server smoke tests ran on four NVIDIA RTX 6000 Ada GPUs with 49,140 MiB each and driver 590.48.01. They used RPL-MJLab `f5cb7d3`, local editable MJLab `d872bfd`, MuJoCo and MuJoCo Warp 4.0.1, Warp 1.18.0, PyTorch 2.14.0+cu130, and NCCL 2.30.7. All 303 bundled asset checksums passed. [Pinned versions and released-model acceptance](PHASE_5_VALIDATION.md)

The smoke runs verified learner updates and exports. The later collision audit found a sweep-and-prune overflow at these world counts for stones, stairs, and distillation. Use the per-world CUDA contact check for the corrected broadphase before interpreting training curves or throughput at full size. [Broadphase correction and CUDA checks](SIMULATOR_BACKEND_DIFFERENCES.md#broadphase-at-training-scale)

## Full-size broadphase validation

On 2026-11-28, the same four-GPU server tested RPL-MJLab `1d8e0d3` with MuJoCo Warp 4.0.1. Stones and stairs passed the contact check at 4,096 worlds each, and mixed passed at 2,048, all with `NXN`. The slopes contact check at that revision used the then-default sweep-and-prune broadphase at 4,096 worlds. Both feet registered upward contact in every world. The checks recorded zero terminations, timeouts, and physics overflow flags.

The slopes comparison used the same GPU and 4,096 worlds across levels 0, 2, 4, and 9. Fixed-action throughput is the median of three 24-step rollouts after warm-up. PPO throughput is the median of updates 1 and 2 in each fresh three-update run. Memory is the peak device usage sampled every 500 ms during the separate PPO runs.

| Slopes broadphase | Fixed-action world-steps/s | PPO transitions/s | PPO device memory (MiB) |
| --- | ---: | ---: | ---: |
| Sweep-and-prune | 71,926 | 27,846 | 17,183 |
| NXN | 275,889 | 41,642 | 11,117 |

Both broadphases registered upward contact on all 8,192 feet. The maximum differences over a captured rollout were 3.8 µm in root position, 1.5 µrad in joint position, and 0.029 N in foot contact force. Both had zero terminations, timeouts, and overflow flags. These results support the current `NXN` default for every profile.

The four-rank smoke runs completed one update each at 16,384 total worlds for stones and stairs and 8,192 for mixed distillation. Aggregate throughput was 88,678, 89,946, and 30,395 transitions/s, respectively. All five training runs recorded finite metrics and weights, the expected optimizer step counts, and valid ONNX exports. [Verification summary and logs](../artifacts/reference/full-size-cuda-broadphase-1d8e0d3/summary.json)

## Rollout profiling

The [rollout profiler](../scripts/profile_rollout.py) runs the learner’s 24-step collection loop on one device without updating weights. It measures wall time after warm-up and synchronizes CUDA at rollout boundaries. Pass `--checkpoint` to profile a trained policy. The probe measures per-rank work. Use a trace of the distributed trainer to include cross-rank waits.

### Reproduce on CUDA

Run the commands from the repository root in a shell with CUDA access. Use 4,096 worlds for one expert rank or 2,048 for one mixed distillation rank in the four-GPU configuration.

```bash
./mjlab-env.sh run python scripts/check_simplified_terrain.py \
  --profile stones --device cuda:0 --num-envs 20

nsys profile --trace=cuda,nvtx --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  --sample=none --cpuctxsw=none --output=/tmp/rpl-stones-nxn \
  ./mjlab-env.sh run python scripts/profile_rollout.py stones \
  --device cuda:0 --num-envs 4096 --warmup 4 --rollouts 2 --nsys \
  --output /tmp/rpl-stones-nxn.json
```

The JSON `stages` report host elapsed times, which can include waits for earlier GPU work. Use the Nsight GPU timeline to attribute CUDA kernel time. Run the Python command without Nsight and `--nsys` for a wall-time baseline.

### Local results

The following traces used Warp's unmodified `NXN` search. Use `--baseline-broadphase` in the current probe to select that search. The 20-world stones contact regression passed on the 16 GiB RTX 4090 Laptop GPU. Without Nsight, stones rollouts took a median of 1.612 s at 1,024 worlds and 5.705 s at 4,096 worlds. The CUDA traces used fresh policies and seed 1. Stones used two measured rollouts. Stairs, slopes, and mixed each used one. Percentages divide GPU kernel duration by synchronized rollout wall time under Nsight. [Local CUDA logs and traces](../artifacts/reference/rollout-profile-local-gpu)

| Profile | Worlds | Seconds per rollout | NXN broadphase | Collision narrowphase kernels | Depth rays |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stones PPO | 4,096 | 5.780 | 77% | 1% | — |
| Stairs PPO | 4,096 | 5.621 | 76% | 1% | — |
| Slopes PPO | 4,096 | 1.844 | 37% | 6% | — |
| Mixed DAgger | 2,048 | 5.014 | 36% | 2% | 30% |

In the stones trace, the broadphase ran four times per policy step during integration, once in the post-integration forward pass, and once in the post-reset forward pass on every traced step. The two forward passes accounted for 2.855 s of the 8.869 s spent in broadphase across the two rollouts. [Stones kernel timing](../artifacts/reference/rollout-profile-local-gpu/rpl-local-stones-4096-kernels.json)

Local CPU graph-replay measurements at 20 worlds spent 88% of slopes PPO rollout time and 96% of stones and stairs PPO rollout time in physics substeps and forward passes. In mixed distillation, depth ray casting took 50% and physics took 47%. A separate CPU stones run with `--cpu-eager` attributed 278 of 334 ms per policy step to collision broadphase, 9.8 ms to narrowphase, and 16.9 ms to the constraint solver. The model contained 249,264 filtered `NXN` candidates per world. [Local timing summaries](../artifacts/reference/rollout-profile-cpu)

### Accelerated rollout validation

On the local RTX 4090 Laptop GPU, the median of three warmed 24-step rollouts at 4,096 stones worlds went from 5.851 s to 0.934 s with the same saved teacher checkpoint. At 2,048 mixed worlds, the accelerated fresh-policy rollout took 2.601 s. The spatial search and depth ray changes use the same collision pairs and camera settings as the baseline. [Collision implementation](SIMULATOR_BACKEND_DIFFERENCES.md#broadphase-at-training-scale) · [Depth implementation](../src/rpl_mjlab/tasks/depth_camera.py)

Each end-to-end trial ran five updates with seed 1 and the same configuration on the laptop GPU. The table uses mean wall time between TensorBoard events for updates 2–4. The baseline was `9d63e34`. Both learners saved PyTorch and ONNX models.

| Workload | Worlds | Baseline transitions/s | Accelerated transitions/s | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Stones PPO | 4,096 | 12,260 | 23,321 | 1.90× |
| Mixed DAgger | 1,024 | 3,707 | 4,421 | 1.19× |

The pinned Holosoma fixed-stream replay passed for both learners, including PPO timeout bootstrapping, GAE, the DAgger teacher labels and per-route losses, and 20 minibatch updates per network. The saved depth fixtures passed on CPU and CUDA. Maximum raw depth differences were 6.44 µm on CPU and 5.01 µm on CUDA. The maximum CUDA difference after camera post-processing was 7.15e-7 m. [Learner replay procedure](MIGRATION_CODE_REVIEW.md#follow-up-verification) · [Depth check](../scripts/check_distillation_depth.py)

All four profiles matched the exact stock `NXN` candidate sets, including after staggered resets, in the 20-world parity check. At 4,096 worlds for each expert profile and 2,048 for mixed, the contact check recorded zero overflows and upward contact on both feet in every world. The original RPL sim2sim code loaded the five-update student export in a two-process headless smoke. The simulator published 88 dual-camera frames and received 31 distinct motor targets over loopback DDS. [Contact check](../scripts/check_simplified_terrain.py) · [Full student acceptance procedure](STUDENT_TRAIN_AND_SIM2SIM.md#end-to-end-test-in-the-original-rpl-application)

```bash
./mjlab-env.sh run python scripts/check_rollout_broadphase.py stones --num-envs 20
./mjlab-env.sh run python scripts/check_simplified_terrain.py \
  --profile stones --device cuda:0 --num-envs 4096 --spatial-broadphase
```

### Four-GPU rollout benchmark

On 2026-11-28, four RTX 6000 Ada GPUs compared `9d63e34` and `bf8f11e` with seed 1 and identical per-profile world counts. Both revisions used MJLab `d872bfd2b`, MuJoCo and MuJoCo Warp 4.0.1, Warp 1.18.0, PyTorch 2.14.0+cu130, and NCCL 2.30.7. Each trial completed eight updates. Aggregate throughput uses the mean of the TensorBoard wall-clock intervals for updates 3–7. Peak device memory is the highest 500 ms sample across all four GPUs, including baseline allocations. [Driver and results](../artifacts/reference/server-rollout-bf8f11e.3QGBCY/summary.json)

| Workload | Total worlds | Baseline transitions/s | Accelerated transitions/s | Speedup | Peak memory before → after (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stones PPO | 16,384 | 102,500 | 169,477 | 1.65× | 12.1 → 12.2 |
| Stairs PPO | 16,384 | 103,075 | 168,191 | 1.63× | 12.6 → 18.4 |
| Slopes PPO | 4,096 | 77,437 | 80,863 | 1.04× | 4.3 → 4.4 |
| Mixed DAgger | 8,192 | 34,642 | 40,439 | 1.17× | 20.0 → 22.3 |

The rank-0 stones collection time fell from 2.362 s to 0.833 s per update. Mixed collection fell from 2.168 s to 1.417 s, while learning still took 3.439 s per update. The larger accelerated stairs and mixed memory peaks occurred in a single sample on the affected GPUs. [Stairs memory samples](../artifacts/reference/server-rollout-bf8f11e.3QGBCY/train-accelerated-stairs.gpu.csv) · [Mixed memory samples](../artifacts/reference/server-rollout-bf8f11e.3QGBCY/train-accelerated-mixed.gpu.csv)

The standalone median of three warmed 24-step rollouts fell from 2.395 s to 0.763 s for stones at 4,096 worlds and from 2.126 s to 1.409 s for mixed at 2,048 worlds. All four terrain profiles passed the exact candidate and reset reuse checks and the full-size foot-contact checks. All eight training runs had finite metrics and checkpoint state, recorded 160 optimizer steps per network, and passed the ONNX checker and joint-order and gain checks. Time to convergence remains unmeasured. [Run log](../artifacts/reference/server-rollout-bf8f11e.3QGBCY/driver.log)

## Results

Two pilots each ran 80 worlds across four CUDA ranks. The production-size smoke tests kept the released total world counts and used four NCCL ranks. The released eight-rank distillation run uses 1,024 worlds per rank. The server smoke test used 2,048 per rank. Each invocation ran one update over a 24-step rollout. The stones and distillation checkpoints each ran one additional update through the resume entry point.

| Smoke run | Total worlds | Worlds per GPU | Transitions/s | Peak GPU memory (GiB) |
| --- | ---: | ---: | ---: | ---: |
| PPO-MA stones | 16,384 | 4,096 | 109,130 | 15.27 |
| PPO-MA stairs | 16,384 | 4,096 | 49,391 | 13.12 |
| PPO-MA slopes | 4,096 | 1,024 | 47,549 | 5.11 |
| DAgger-MA distillation | 8,192 | 2,048 | 30,697 | 18.71 |
| PPO-MA stones resume | 16,384 | 4,096 | 108,351 | 12.40 |
| DAgger-MA distillation resume | 8,192 | 2,048 | 30,769 | 21.90 |

The verifier checked all four ranks in the NCCL logs, finite metrics, finite checkpoint and optimizer state, and the motor order and gains in each ONNX export. On resume, all applicable actor and critic optimizer counters advanced from 20 to 40, and each network's parameters changed. DAgger reported finite losses for both bodies on all four released terrain routes. Every export matched its PyTorch checkpoint to within 7.1e-8 on the fixed-input check. [Per-GPU measurements and checkpoint checks](../artifacts/reference/phase5-server/verification.json)

The released teachers completed 36 control steps in 40 worlds across the four routes with zero early terminations. The resumed student matched its ONNX export within 1.12e-7 on 80 observations captured during that rollout. Headless playback loaded the two-update stones checkpoint and ran for 50 steps in 20 worlds, recording eight early terminations. Full training and the original RPL application test with a trained student are pending. [Released teacher rollout](../artifacts/reference/phase5-server/release-teacher.json) · [Student export check](../artifacts/reference/phase5-server/student-export-check.json) · [Teacher playback log](../artifacts/reference/phase5-server/teacher-play.log) · [End-to-end procedure](STUDENT_TRAIN_AND_SIM2SIM.md#end-to-end-test-in-the-original-rpl-application)

The local evidence is under `artifacts/reference/phase5-server/`. It includes the exact driver, checkpoint verifier, logs, 500 ms device-memory samples, resolved configurations, checkpoints, and exports. The table gives the highest sampled memory across the four GPUs, including baseline allocations. Throughput is the trainer's aggregate transitions per second for the collection and learning window in a single update. [Run log](../artifacts/reference/phase5-server/driver.log)

## Reproduce the training smoke tests

Run from the repository root in the installed CUDA UV environment. Select the four available GPUs. Each smoke launch creates a timestamped child under its `--output` parent.

```bash
export PATH="$HOME/.local/bin:$PATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3
export OMP_NUM_THREADS=2 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV
mkdir -p artifacts/reference
out=$(mktemp -d artifacts/reference/phase5-server-rerun.XXXXXX)

./mjlab-env.sh run torchrun --standalone --nproc-per-node=4 \
  -m rpl_mjlab.learning.train stones --device cuda --num-envs 80 --iterations 1 --output "$out/pilot-stones"
./mjlab-env.sh run torchrun --standalone --nproc-per-node=4 \
  -m rpl_mjlab.learning.distill --device cuda --num-envs 80 --iterations 1 --output "$out/pilot-distill"

for profile in stones stairs slopes; do
  worlds=16384
  [[ "$profile" == slopes ]] && worlds=4096
  ./mjlab-env.sh run torchrun --standalone --nproc-per-node=4 \
    -m rpl_mjlab.learning.train "$profile" --device cuda --num-envs "$worlds" --iterations 1 \
    --output "$out/$profile"
done

./mjlab-env.sh run torchrun --standalone --nproc-per-node=4 \
  -m rpl_mjlab.learning.distill --device cuda --num-envs 8192 --iterations 1 --output "$out/distill"
./mjlab-env.sh run torchrun --standalone --nproc-per-node=4 \
  -m rpl_mjlab.learning.train stones --device cuda --num-envs 16384 --iterations 1 \
  --resume "$out/stones"/*/model_00000.pt --output "$out/stones-resume"
./mjlab-env.sh run torchrun --standalone --nproc-per-node=4 \
  -m rpl_mjlab.learning.distill --device cuda --num-envs 8192 --iterations 1 \
  --resume "$out/distill"/*/model_00000.pt --output "$out/distill-resume"
```
