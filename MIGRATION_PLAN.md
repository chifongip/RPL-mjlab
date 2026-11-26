# RPL training migration from IsaacGym to MJLab

Port the released Unitree G1 29-DoF training workflow in two stages. First reproduce the terrain-specific PPO-MA experts with privileged height maps. Then reproduce DAgger-MA distillation into the front and rear depth student and validate its ONNX export with RPL sim2sim. Use the released RPL code and checkpoints as the executable baseline and the paper for the training and evaluation methodology. [RPL release](../RPL/README.md) · [RPL paper, revision 3](./docs/2602.03002v3.pdf)

| Local reference | Revision | Role |
| --- | --- | --- |
| [RPL](../RPL) | `1ca0250ba3745381cfbfb2b72ebcf55e995076da` | Source for resolved presets, parity fixtures, bundled assets, and sim2sim comparison |
| [Holosoma submodule](../RPL/thirdparty/holosoma) | `91647eed1ba82db3b242cd1057035ab76b63c5c0` | PPO-MA, DAgger-MA MoE, terrain generation, and Warp depth |
| [MJLab](../mjlab) | `d872bfd2b048da657345c07669172fa284b38abf` | Target simulator API, task registry, and UV dependency lock |

When the paper or FAR-FALCON differs from the pinned RPL release, follow the released RPL code and record the difference. For example, RPL distillation inserts 1 m of spacing between terrain tiles, while the original FAR-FALCON DAgger setting used 0 m. [Paper and source differences](docs/PAPER_SOURCE_DIFFERENCES.md) · [RPL terrain presets](../RPL/rpl_training/config_values/terrain.py)

## Repository structure and runtime dependencies

| Path under `src/rpl_mjlab/` | Responsibility |
| --- | --- |
| `assets/` | Packaged robot models, visual and collision meshes, motion clips, teacher checkpoints, and sim2sim assets with recorded provenance and SHA-256 checksums |
| `robots/g1/` | Released G1 configuration, MuJoCo model construction, and joint control shared by the training tasks |
| `tasks/` | MJLab task registration and the task-specific environment configuration, commands, observations, rewards, terminations, and randomization |
| `_vendor/` | Minimal pinned upstream source used at runtime, with licenses and a record of local changes |
| `terrains/` (Phase 2) | Terrain generation, spawn layout, collision geometry, and privileged height sampling |
| `learning/` (Phases 3–4) | Released PPO-MA and DAgger-MA model and update logic, with MJLab rollout and checkpoint adapters |
| `sim2sim/` (Phase 5) | ONNX export checks and sim2sim validation |

Keep the local MJLab checkout as the simulator dependency and use its locked UV environment. Resolve RPL runtime data from the installed package's `ASSET_ROOT`. Keep both upstream source checkouts available for audits and reference runs. When a later stage needs upstream logic, bring the relevant pinned implementation into the port, record the source and local changes, and compare behavior with fixtures from the original run. Create modules as their stages land. [Bundled asset inventory](src/rpl_mjlab/assets/README.md) · [Vendored sampler](src/rpl_mjlab/_vendor/holosoma/README.md)

## Phase 0 — UV environment and IsaacGym baseline

Run these commands from `RPL-Migration`. The script installs the sibling MJLab checkout in editable mode using its existing `uv.lock` and Python 3.13 pin. It places the environment in `RPL-mjlab/.venv` and runs commands from `RPL-mjlab`.

```bash
RPL-mjlab/mjlab-env.sh sync cu130
RPL-mjlab/mjlab-env.sh run python - <<'PY'
from pathlib import Path

import mjlab
import mujoco
import mujoco_warp
import torch
import warp

assert Path(mjlab.__file__).resolve().is_relative_to(Path("../mjlab/src").resolve())
assert torch.cuda.is_available()
print(mjlab.__file__, mujoco.__version__, torch.cuda.get_device_name(0))
PY
RPL-mjlab/mjlab-env.sh run list-envs
RPL-mjlab/mjlab-env.sh run train Mjlab-Velocity-Flat-Unitree-G1 \
  --env.scene.num-envs 32 --agent.max-iterations 1 --agent.logger tensorboard
```

Use `sync cu126` when the host requires the CUDA 12.6 build. For CPU-only checks, use `sync cpu`, skip the CUDA assertion and device name lookup, and pass `--gpu-ids None` to the training command. The one-iteration G1 run exercises MJLab's installation and training entry point before any RPL task is registered. [MJLab installation](../mjlab/docs/source/installation.rst) · [Training CLI](../mjlab/docs/source/training/rsl_rl.rst)

**MJLab setup verified.** The CUDA 13.0 UV sync completed in the host terminal. The shared Python 3.13.1 environment imports the local MJLab checkout with MuJoCo 4.0.1 and PyTorch 2.14.0+cu130. The native flat G1 task completed one training iteration with 32 environments and 768 steps on both CPU and the RTX 4090 Laptop GPU. Each run saved a checkpoint. GPU execution used an approved host command. [Local CPU smoke artifacts](logs/rsl_rl/g1_velocity/2026-11-26_11-33-16) · [Local GPU smoke artifacts](logs/rsl_rl/g1_velocity/2026-11-26_11-35-25)

**CPU reference results.** All 70 RPL training parity tests passed. IsaacGym CPU completed one iteration for each expert preset with eight environments and one distillation iteration with 20 environments. The distillation run loaded all four teachers for both bodies and recorded losses for all four routes. Each run produced a checkpoint and ONNX export. [RPL parity tests](../RPL/rpl_training/tests) · [Local CPU run artifacts](artifacts/reference/isaacgym_cpu)

With the reference `hsgym` environment active, run `python -B RPL-mjlab/scripts/capture_reference.py` from `RPL-Migration`. It writes the five resolved release presets, asset hashes, and a CPU fixture for nominal G1 joint control to `RPL-mjlab/artifacts/reference`. The fixture captures the torques returned by Holosoma at each physics substep and covers action clipping, upper-body delay, and a partial reset. [Baseline capture script](scripts/capture_reference.py)

**Exit criteria.** Verify the local MJLab import, CUDA access, and the one-iteration G1 run on the training host. On the IsaacGym host, capture resolved configs, asset and checkpoint hashes, fixed inputs and outputs for the parity checks, and short reference rollouts. Record seed, world size, environment count, control timing, and evaluation settings with each capture.

## Phase 1 — G1 model, actuation, and episode lifecycle

- Put the port in an external `RPL-mjlab` task package. Register tasks through the local MJLab `mjlab.tasks` entry point. Set up a dedicated project lock with an editable `../mjlab` dependency when the port needs extra packages. Carry over the local checkout's UV index and source choices, including the Linux Warp index and selected Torch profile. [MJLab plugin loader](../mjlab/src/mjlab/__init__.py) · [UV settings](../mjlab/pyproject.toml)
- Use the RPL G1 URDF as the reference for geometry and inertias. Compare the corresponding Holosoma MJCF asset before adapting it for MJLab. Preserve the standing pose, joint gains, armature, effective effort limits, and 200 Hz physics with four physics steps per 50 Hz control step. Map by joint name between the policy and MJLab. The policy's lower body owns legs and waist (15 actions), and the upper body owns the arms (14 actions). Validate force and observation body names, including the ankle-roll links. [RPL G1 config](../RPL/rpl_training/config_values/robot.py) · [Holosoma G1 assets](../RPL/thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1)
- Match action offset, scaling and clipping, torque limiting, and the units, joint mask, sampling, and reset behavior of the control delay. Compare all step and reset hooks, including the timing of commands, contact sampling, and timeout handling. Record MuJoCo solver and contact settings alongside the original PhysX settings. Calibrate contact behavior with the same pose, action traces, and terrain. [MJLab environment step](../mjlab/src/mjlab/envs/manager_based_rl_env.py) · [RPL simulator preset](../RPL/rpl_training/config_values/simulator.py)

**Exit criteria.** Pass joint-order and frame-convention fixtures, one-step PD and delay comparisons, independent partial resets, and a fixed-action flat-ground rollout with finite states. Compare joint error, root motion, and contact timing with the IsaacGym traces before moving to rough terrain.

**Phase 1 verified.** The flat-ground control task loads through the local MJLab task registry. It uses the released URDF, retains the model's 29 joints and 32 bodies in IsaacGym order, and combines the fixed links into their parent inertias where IsaacGym collapses them. The reference and target body masses agreed within a relative tolerance of 1e-6. The port uses direct torque motors with the released armature and effort limits. The controller clips commands, delays only the arms by zero or one 20 ms control step, and recomputes the standing-offset PD torque every 5 ms. The fixtures passed on CPU and CUDA for clipping, delayed actions, keyed delay draws, partial resets, and per-substep motor inputs. They also checked pose conventions, tilt and low-height thresholds, and the 500-step timeout separately from falls. [G1 model](src/rpl_mjlab/robots/g1/model.py) · [Controller](src/rpl_mjlab/robots/g1/joint_control.py) · [Verification script](scripts/check_g1_control.py)

The 32-step rollout stayed finite on both devices. Both feet registered contact on step 3 in both simulators. Joint-angle RMS differences were 0.00375 rad on CPU and 0.00475 rad on CUDA. Maximum root-position differences were 8.8 mm and 12.4 mm, respectively. The backend log records solver and contact settings, measured ground-force differences, and the decision to keep native MuJoCo Warp integration with the released speed thresholds for the later reward terms. [CPU trace](artifacts/reference/g1_flat_mjlab_cpu.json) · [CUDA trace](artifacts/reference/g1_flat_mjlab_cuda.json) · [Simulator backend differences](docs/SIMULATOR_BACKEND_DIFFERENCES.md)

**Phase 1 follow-up verified.** The robot model and controller live in `robots/g1/` and the flat-task registration lives in `tasks/`. All 303 manifest checks passed from the built wheel. The bundled sim2sim scene compiled with matching geometry, body inertias, and actuator ranges. The controller and 32-step rollout checks passed on CPU and CUDA with the packaged assets and sampler. The checked-in fixture lets the target checks run from the local MJLab environment alone. [Asset inventory](src/rpl_mjlab/assets/README.md) · [Controller fixture](tests/fixtures/g1_joint_control.json)

From RPL-Migration, install the port after the Phase 0 UV sync. This runs the flat task through the released controller at the nominal standing reset. Phase 2 adds RPL commands, motion-end handling, full reset randomization, observations, and rewards.

~~~bash
RPL-mjlab/mjlab-env.sh install
RPL-mjlab/mjlab-env.sh run list-envs --keyword RPL
RPL-mjlab/mjlab-env.sh run python -B scripts/check_g1_control.py mjlab --device cpu \
  --output /tmp/rpl-mjlab-g1-flat-cpu.json
~~~

To regenerate the fixture or compare against IsaacGym, activate the reference `hsgym` environment and run the capture commands from RPL-Migration. The checked-in controller fixture comes from `artifacts/reference/joint_control.json` in the port directory.

~~~bash
python -B RPL-mjlab/scripts/capture_reference.py
PYTHONPATH="$PWD/RPL:$PWD/RPL/thirdparty/holosoma/src/holosoma${PYTHONPATH:+:$PYTHONPATH}" \
  python -B RPL-mjlab/scripts/check_g1_control.py isaacgym --device cpu \
    --output RPL-mjlab/artifacts/reference/g1_flat_isaacgym_cpu.json

RPL-mjlab/mjlab-env.sh run python -B scripts/check_g1_control.py mjlab --device cpu \
  --output artifacts/reference/g1_flat_mjlab_cpu.json \
  --compare artifacts/reference/g1_flat_isaacgym_cpu.json
~~~

Repeat the trace commands with `--device cuda:0` and distinct output filenames on the GPU host. The installed `list-envs` command returns the number of matches as its exit status in the pinned version. [MJLab CLI source](../mjlab/src/mjlab/scripts/list_envs.py)

## Phase 2 — Terrains, task terms, and observations

- Reuse or port the reference terrain generation and raw heightfield lookup. Preserve tile geometry, spacing, spawn offsets, terrain IDs, and difficulty progression. Use the same generated terrain for collision, privileged terrain heights, and camera visibility. Compare the raw-height lookup at stair edges and stone gaps, where height and ray intersections can diverge. [RPL terrain presets](../RPL/rpl_training/config_values/terrain.py) · [Terrain parity tests](../RPL/rpl_training/tests/test_terrain_falcon_parity.py)
- Port terrain-conditioned heading, walk, stand, and tapping commands, domain randomization, and curricula. Load the ACCAD reference poses from the bundled G1 clips. Use per-physics-step world-frame wrenches for hand forces. Derive the torque from the force application point relative to the body's center of mass and clear the wrench when the perturbation ends or an environment resets. Preserve the cached base-frame force observation. [Bundled motion clips](src/rpl_mjlab/assets/motions/g1/falcon_accad_all) · [RPL command and curriculum terms](../RPL/rpl_training/terms) · [RPL force manager](../RPL/rpl_training/envs/loco_manip_force_manager.py) · [MJLab wrench API](../mjlab/src/mjlab/entity/entity.py)
- Preserve observation group names, field order, frame conversions, noise order, scaling, and history. Compare the 16×10 privileged height grid and time-major state history against fixed tensors. Implement the RPL history retention and interval-counter reset behavior explicitly where MJLab's per-term buffer differs. Preserve lower- and upper-body reward streams, apply step-duration scaling exactly once, and keep true terminations and timeouts distinct for value bootstrapping. [RPL observations](../RPL/rpl_training/config_values/observation.py) · [RPL rewards](../RPL/rpl_training/config_values/reward.py) · [MJLab observation manager](../mjlab/src/mjlab/managers/observation_manager.py)

**Exit criteria.** Run the RPL parity cases against the port with fixed inputs and sampled events. Compare terrain IDs and masks exactly and check each command, observation, reward, and wrench output against the reference fixture. Verify state and history across staggered resets.

**Contact friction.** A CPU IsaacGym probe assigned robot shape friction from −0.6 to 1.0 on a plane with friction 1.0. The assigned values survived the property write and changed how quickly a sliding box slowed, including for negative samples. With the same coefficients, MuJoCo 4.0.1 default geom mixing produced contact friction 1.0 for every sample. Explicit MuJoCo contact pairs reproduced the arithmetic mean at the contact coefficient level. Verify that mapping against GPU IsaacGym on the G1 terrain contacts before using it in training. [RPL friction randomization](../RPL/thirdparty/holosoma/src/holosoma/holosoma/managers/randomization/terms/locomotion.py) · [MJLab pair friction](../mjlab/docs/source/randomization.rst#pair-friction-and-isotropic-friction)

## Phase 3 — Terrain experts with PPO-MA

Keep the pinned PPO-MA algorithm and model definitions where they can be reused independently of IsaacGym. Add a thin adapter for named observations, concatenated actions, per-body rewards and timeouts, configuration, and checkpoints. Preserve the separate actors, critics and optimizers, lower-body height-map CNN, upper-body MLP, symmetry augmentation, and adaptive learning rate. Use the native MJLab PPO smoke run to verify the simulator and retain Holosoma PPO-MA semantics for RPL training. [PPO-MA implementation](../RPL/thirdparty/holosoma/src/holosoma/holosoma/agents/ppo/ppo_ma.py) · [RPL algorithm presets](../RPL/rpl_training/config_values/algo.py)

Start with stepping stones, then cover directional stairs and slopes. The release presets use 16,384 total environments for stones and stairs and 4,096 for slopes, with 50,000 iterations and 24 steps per rollout. The stairs preset trains on both ascent and descent. Keep both routing names when publishing the checkpoint layout. The shipped `stairs_up` and `stairs_down` files are identical by SHA-256. [Expert presets](../RPL/rpl_training/config_values/experiment.py) · [Shipped teachers](../RPL/rpl_training/data/models)

**Exit criteria.** Compare fixed-batch actor and critic outputs, losses, timeout returns, and one optimizer update. Run a short expert job, resume from its checkpoint, and verify rollout size and updates on single and multiple GPUs. Evaluate all terrain presets over the same direction, difficulty, and command cases as the IsaacGym baseline before accepting full expert runs.

## Phase 4 — Dual-depth student with DAgger-MA

Use the release values for friction and horizontal camera FOV randomization. [Paper and source differences](docs/PAPER_SOURCE_DIFFERENCES.md)

- Start with the bundled teachers so student bring-up can proceed independently of full expert training. Load both body networks strictly for each route. Keep the route order and terrain mix fixed at stepping stones 35%, slopes 15%, stairs up 25%, and stairs down 25%. Verify routing, local checkpoint lookup, per-terrain W&B overrides, and the optional replacement with newly trained teachers. [Bundled teacher checkpoints](src/rpl_mjlab/assets/models) · [Distillation preset](../RPL/rpl_training/config_values/experiment.py) · [MoE routing and checkpoint loader](../RPL/thirdparty/holosoma/src/holosoma/holosoma/agents/dagger/dagger_ma_moe.py)
- Port the reference Warp depth pipeline to MJLab body transforms and terrain geometry, or use MJLab ray casting after matching the fixture outputs. Preserve torso-mounted front and rear poses, projection and self-occlusion, camera randomization, noise, dropout, terrain-dependent occlusion shared across cameras, clip-before-resize, and bicubic antialiasing. Match 240×135 rays, 48×27 output, 10 Hz capture, a two-frame delay, and a two-frame observation stack updated every five policy steps. Preserve front/rear order and check staggered reset behavior. [RPL camera preset](../RPL/rpl_training/config_values/camera.py) · [Depth parity tests](../RPL/rpl_training/tests/test_warp_depth_falcon.py)
- Keep the five-frame 575-element actor state, the lower-body vision transformer with command-gated depth features, the upper-body MLP, and the released DAgger scheduling and losses. Preserve the 32 channel tokens and independently initialized per-camera CNNs. Keep environment counts explicit across ranks. The release uses 8,192 total environments and 20,000 iterations. [RPL student configuration](../RPL/rpl_training/config_values/algo.py) · [Distillation experiment](../RPL/rpl_training/config_values/experiment.py)

**Exit criteria.** Check raw and processed depth for a flat plane, a stair edge, and a robot link occlusion. Compare deterministic teacher and student actions and one learning update with fixed tensors. Run short distillation with the shipped teachers, resume it, and verify finite losses and updates for both action groups and all routes.

## Phase 5 — ONNX, sim2sim, and training acceptance

- Export ONNX with `actor_obs_lower_body` and `actor_obs_upper_body` inputs and the `action` output of 29 values in motor order. Compare PyTorch and ONNX actions on captured RPL observations. Validate playback with the bundled sim2sim scene and compare the export with the released policy contract and student exports. [Sim2sim policy contract](../RPL/rpl_sim2sim/policy.py) · [Bundled sim2sim assets and exports](src/rpl_mjlab/assets/sim2sim)
- Compare IsaacGym and MJLab on matched seeds and evaluation cases for ascending and descending stairs and slopes, stepping stones, forward and backward commands, stance transitions, and payload perturbations. Report traversal success, falls and timeouts, tracking errors, per-body returns, training throughput, and GPU memory. Set physical rollout tolerances from baseline traces and seed variability before running the final comparison. [RPL evaluation workflow](../RPL/rpl_training/training_runs/eval_teacher.py) · [Paper benchmarks](./docs/2602.03002v3.pdf)

**Exit criteria.** Pass ONNX contract and numerical checks, sim2sim playback, and seeded comparisons within the agreed tolerances. Save resolved configs, simulator differences, logs, checkpoints, ONNX exports, and exact local run commands for reproducing both training stages.
