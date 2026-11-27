# Phase 5 · Released-model acceptance

The validation uses the pinned official weights. It exercises all four bundled teacher routes and both released student ONNX files, `rpl_holosoma_model_19999.onnx` and `rpl_original_model_19999.onnx`. All 303 bundled asset checksums passed. The original IsaacGym and standalone MuJoCo checks use the local pinned RPL checkout. [Asset provenance](../src/rpl_mjlab/assets/README.md) · [Pinned sources](../MIGRATION_PLAN.md#pinned-references)

## Inference and standalone results

Both ONNX files accept 5,761 lower-body and 575 upper-body inputs, and their joint names and PD gains match the bundled G1. The Holosoma export has batch size one. The original FALCON export supports dynamic batches. The test recovered all 86 inference parameter tensors from the Holosoma ONNX graph and loaded them into the port's PyTorch actors. The two Gaussian standard deviations are training-only parameters.

| Check | Result |
| --- | --- |
| Official Holosoma ONNX versus PyTorch port | Maximum action error 2.03e-6 on 160 captured MJLab observations. At the released action scale this is 5.07e-7 rad. |
| Holosoma weights re-exported through the port's ONNX exporter | Identical actions to the official Holosoma ONNX on all 160 inputs. |
| Official FALCON ONNX inference | Finite actions on all 160 inputs. ONNX Runtime and the ONNX reference interpreter agreed within 1.08e-6 on four checked frames. |
| Fresh MJLab student checkpoint versus its ONNX on the same inputs | Maximum action error 9.69e-8. |
| Headless MuJoCo course, Holosoma export | 250 control steps, 50 dual-camera captures, 1.94 m forward travel after standing, no fall. |
| Headless MuJoCo course, FALCON export | 250 control steps, 50 dual-camera captures, 1.75 m forward travel after standing, no fall. |
| Headless MuJoCo course, port re-export of the Holosoma weights | Identical base trajectory and forward travel to the released Holosoma ONNX in this run. |

The headless harness exercised the bundled physics scene, release depth renderer and post-processing, observation packing, and PD control with scripted commands. A local pipe connected the harness to ONNX Runtime. The four teacher actors were also checked against Holosoma on fixed inputs in Phase 4. [ONNX check](../scripts/check_release_exports.py) · [Headless scene check](../scripts/check_release_sim2sim.py) · [Teacher parity](PHASE_4_VALIDATION.md#validation)

The end-to-end test of a fully trained MJLab student remains pending. It uses the original viewer and policy launchers, Unitree DDS, and shared-memory depth. [End-to-end procedure](STUDENT_TRAIN_AND_SIM2SIM.md#end-to-end-test-in-the-original-rpl-application)

## Matched closed-loop comparison

The protocol uses 40 worlds and 550 control steps per run. Each seed exercises the four named terrain routes in both backends. The six per-route cases combine standing and forward or backward commands with fixed terrain rows 0, 2, and 4. The row-4 cases prescribe a hand-force scale of 0.35. The other cases use scale zero, with the released residual force noise still enabled. The command cases and terrain rows stay fixed across resets. Motion timings start at the beginning of each clip. The source uses its original rough terrain and PhysX. MJLab uses the approved Simplified terrain and native MuJoCo Warp.

The evaluator samples joint speeds at control boundaries and records early terminations, timeouts, signed progress and 2.5 m traversal crossings, forward velocity error, cumulative per-body rewards, throughput, and process PyTorch allocation. The runs use one RTX 4090 Laptop GPU. Throughput includes inference and observation transfers. The reported allocation excludes other simulator and ONNX allocations. [Evaluator](../scripts/evaluate_release.py) · [Terrain and solver differences](SIMULATOR_BACKEND_DIFFERENCES.md)

Each policy contributed 44,000 world-steps per backend across seeds 1 and 7. Each metric cell lists IsaacGym → MJLab.

| Released policy | Early terminations | Timeouts | Traversal crossings | Walking speed MAE (m/s) | Peak joint speed / limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Routed teachers | 1 → 7 | 80 → 73 | 47 → 48 | 0.104 → 0.114 | 1.57× → 2.58× |
| Holosoma student | 2 → 4 | 80 → 76 | 48 → 46 | 0.106 → 0.121 | 1.57× → 1.80× |
| FALCON student | 1 → 2 | 80 → 78 | 48 → 48 | 0.110 → 0.113 | 1.57× → 1.31× |

| Released policy | Lower body return | Upper body return | World-steps/s | Peak PyTorch allocation (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Routed teachers | 141.38 → 139.35 | 70.74 → 71.58 | 1334 → 1039 | 115.4 → 113.1 |
| Holosoma student | 138.88 → 137.88 | 70.70 → 71.77 | 955 → 784 | 97.7 → 94.9 |
| FALCON student | 139.39 → 141.83 | 70.66 → 72.03 | 1055 → 847 | 97.7 → 94.9 |

Five of the seven MJLab teacher early terminations occurred on loaded row-4 stones. The other two occurred when moving backward on row-2 ascending stairs. That stairs case also produced the peak joint speed in MJLab. The two seeds give local measurements for the approved Simplified terrain and different physics solvers. [Per-case comparison](../artifacts/reference/phase5/rollout-by-case.csv) · [Raw summary and source seed ranges](../artifacts/reference/phase5/rollout-summary.json)

The release's loco-manipulation episode ceiling is 501 steps. IsaacGym stores its physics timestep as float32, so the reported control period is 0.019999999552965164 s. The port now uses the same ceiling while keeping its configured 0.02 s control period. CPU expert and distillation motion/reset checks passed with this change. [Timing implementation](../src/rpl_mjlab/tasks/loco_manip.py) · [Motion regression](../scripts/check_accad_motion.py)

## Warm-up wrench correction

The first GPU comparison exposed 35 teacher early terminations in MJLab and 1 in IsaacGym. The before-fix Warp probe reached a speed ratio of 1.98e7 with 16 early terminations over 80 control steps. Its first recorded extreme was a wrist at 4,883 rad/s with 26 active constraints and hand forces of approximately −19 and −14 N. A larger constraint workspace and the CG diagnostic reproduced extreme speeds. Removing the applied hand forces brought the same probe's peak ratio to 1.11 and early terminations to zero. [Diagnostic probe](../scripts/probe_release_instability.py)

The port cleared its application points to zero on a full reset. It then converted those points to world-space moments after spawning the robot, which made the first lever arm depend on where the tile sat in the atlas. The released force manager passes environment-space positions to IsaacGym. The Warp implementation now refreshes its world-space points from the spawned hand poses before the warm-up. The corrected probe retained the default Newton solver and 256-constraint capacity. Its maximum warm-up lever arm was 8.4 cm, peak speed ratio was 1.13, and it recorded zero early terminations. CPU expert and distillation regressions inspect the application points before the first force calculation. [Reset implementation](../src/rpl_mjlab/tasks/environment.py) · [Released force manager](../../RPL/rpl_training/envs/loco_manip_force_manager.py)

## Terrain-progress reward correction

The live reward audit found that the distillation progress reward contributed 0.100 per control step in MJLab and 0.010 in IsaacGym under the fixed terrain levels. The port's adapter supplied the active levels and omitted the atlas row count, so the pinned equation fell back to a divisor of one. The adapter now supplies the ten-row atlas size. A rerun measured 0.010 in MJLab. The expert and distillation CPU regressions check the respective released global and per-world formulas at nonzero terrain levels through the live reward manager. [Reward adapter](../src/rpl_mjlab/tasks/rewards.py) · [Released equation](../../RPL/rpl_training/terms/reward.py) · [Pre-fix audit](../artifacts/reference/phase5/before-terrain-reward-fix) · [Corrected audit](../artifacts/reference/phase5/mjlab-reward-audit.json)

## Training smoke tests

The source passed 70 training tests and eight standalone policy and simulation tests. The current port passed the CPU task regressions and 245 fixed-state reward comparisons. It completed one CUDA iteration each of PPO-MA and DAgger-MA through the local UV installation of MJLab. The CUDA smoke runs used 20 worlds each, produced finite updates for both bodies, and saved resolved configurations, checkpoints, and ONNX policies. The server validation covers released-size memory, throughput, and four-rank NCCL. [PPO-MA commands](PHASE_3_VALIDATION.md#reproduce) · [DAgger-MA commands](STUDENT_TRAIN_AND_SIM2SIM.md#distill-in-mjlab) · [GPU server validation](PHASE_5_SERVER_VALIDATION.md)

## Reproduce

The workspace stores raw traces, summaries, and logs in `artifacts/reference/phase5/`. Run from `RPL-mjlab` with the local UV environment and the pinned reference environments. `isaac_prefix`, `mujoco_prefix`, and `inference_python` denote the installed `hsgym` and `rplmujoco` environment directories and the `rplinference/bin/python` executable.

```bash
mkdir -p artifacts/reference
out=$(mktemp -d artifacts/reference/phase5-rerun.XXXXXX)
for seed in 1 7; do
  for policy in teacher holosoma original; do
    name="$policy-seed$seed"
    OMP_NUM_THREADS=2 ./mjlab-env.sh run python -B scripts/evaluate_release.py \
      --policy "$policy" --seed "$seed" --onnx-python "$inference_python" \
      --capture "$out/mjlab-$name-observations.npz" --output "$out/mjlab-$name.json"
    OMP_NUM_THREADS=2 LD_LIBRARY_PATH="$isaac_prefix/lib" \
      PYTHONPATH="../RPL:../RPL/thirdparty/holosoma/src/holosoma" \
      "$isaac_prefix/bin/python" -B scripts/evaluate_release.py --backend isaacgym \
      --policy "$policy" --seed "$seed" --output "$out/isaacgym-$name.json"
  done
done

python3 scripts/summarize_release.py "$out"

./mjlab-env.sh run python -B scripts/probe_release_instability.py \
  --steps 80 --output "$out/probe-warm-reset.json"

OMP_NUM_THREADS=2 ./mjlab-env.sh run python -m rpl_mjlab.learning.train stones \
  --device cuda:0 --num-envs 20 --iterations 1 --output "$out/expert-smoke"
OMP_NUM_THREADS=2 ./mjlab-env.sh run python -m rpl_mjlab.learning.distill \
  --device cuda:0 --num-envs 20 --iterations 1 --output "$out/student-smoke"

./mjlab-env.sh run python -B scripts/check_release_exports.py \
  "$out/mjlab-teacher-seed1-observations.npz" --onnx-python "$inference_python" \
  --reexport "$out/holosoma-port-reexport.onnx" \
  --checkpoint "$out/student-smoke"/*/model_00000.pt \
  --output "$out/exports.json"

for policy in holosoma original; do
  MUJOCO_GL=egl LD_LIBRARY_PATH="$mujoco_prefix/lib" PYTHONPATH=../RPL \
    "$mujoco_prefix/bin/python" -B scripts/check_release_sim2sim.py \
    "src/rpl_mjlab/assets/sim2sim/models/rpl_${policy}_model_19999.onnx" \
    --onnx-python "$inference_python" --output "$out/sim2sim-$policy.json"
done

MUJOCO_GL=egl LD_LIBRARY_PATH="$mujoco_prefix/lib" PYTHONPATH=../RPL \
  "$mujoco_prefix/bin/python" -B scripts/check_release_sim2sim.py \
  "$out/holosoma-port-reexport.onnx" --onnx-python "$inference_python" \
  --output "$out/sim2sim-port-reexport.json"
```
