# IsaacGym and MuJoCo Warp differences

## Joint speed limits

A one-substep test used the released G1 URDF, standing pose, and armatures with torque, gravity, and contact disabled. At 19 rad/s, the tested knee agreed across backends. Starting at 45 rad/s on CUDA, IsaacGym reduced it to 19.6874 rad/s and advanced the joint by 0.09844 rad. MuJoCo Warp returned 43.4175 rad/s and advanced it by 0.21709 rad. CPU showed the same difference. PhysX enforces a joint-speed limit during the solve and the pinned MuJoCo Warp provides no corresponding constraint. [Probe script](../scripts/probe_g1_velocity_limit.py) · [IsaacGym CUDA result](../artifacts/reference/isaacgym_velocity_cuda.json) · [MuJoCo Warp CUDA result](../artifacts/reference/mujoco_warp_velocity_cuda.json)

On IsaacGym CUDA, the released teachers ran for 512 control steps in 80 environments across all four terrain routes with seed 1. Of 4,751,360 joint velocities sampled immediately after a physics substep, 832 (0.0175%) reached at least 95% of the released limit and 54 (0.00114%) exceeded 100.1%. Most near-limit samples came from the ankle-roll joints. The largest observed ratio was 1.267. [Teacher rollout measurements](../artifacts/reference/teacher_speed_limits_cuda.json)

The first four stepping-stones PPO iterations used 64 environments and seed 1. Of 712,704 joint samples, 1,541 (0.216%) reached at least 95% of their limit and 205 (0.0288%) exceeded 100.1%. At least one joint was near its limit in 6.00% of environment substeps. The largest ratio was 1.454. [Early PPO measurements](../artifacts/reference/stones_speed_limits_cuda.json) · [Measurement script](../artifacts/reference/measure_reference_speed_limits.py)

The port uses native MuJoCo Warp integration and carries the released per-joint speed thresholds forward to the velocity rewards. When expert training is available, compare the frequency, magnitude, and duration of overspeed in early PPO and trained-policy rollouts alongside falls, tracking errors, and terrain progression. Revisit backend enforcement if overspeed is sustained, increases materially, or coincides with degraded training or traversal. [RPL velocity rewards](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/terms/reward.py) · [Released reward weights](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/config_values/reward.py)

The released-model trials sampled joint velocities at the control boundary. The teacher peak was 2.58× the released limit in MJLab on backward travel on ascending stairs, compared with 1.57× in IsaacGym. At least one joint reached 95% of its limit on 0.214% of sampled MJLab teacher world-steps and 0.841% of IsaacGym teacher world-steps. With the warm-up wrench correction, the extreme startup speeds disappeared. The port retains native integration. [Matched rollout results](PHASE_5_VALIDATION.md#matched-closed-loop-comparison)

## Solver and ground contact

| Setting | IsaacGym reference | MJLab flat fixture |
| --- | --- | --- |
| Timing | 5 ms physics, 20 ms control | 5 ms physics, 20 ms control |
| Solver | PhysX TGS, four position iterations and zero velocity iterations | MuJoCo Warp Newton, up to 100 iterations and 50 line-search iterations, implicit-fast integration |
| Contact | 0.01 m contact offset, 0 m rest offset, 0.5 m/s bounce threshold, and 1 m/s maximum depenetration velocity | Native URDF geom contact parameters and pyramidal friction cone |
| Flat ground | Plane with static and dynamic friction 1.0, restitution 0.0 | Plane geom with sliding friction 1.0 and native geom friction mixing |

[RPL PhysX preset](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/config_values/simulator.py) · [MJLab simulation defaults](https://github.com/mujocolab/mjlab/blob/d872bfd2b048da657345c07669172fa284b38abf/src/mjlab/sim/sim.py) · [Flat task](../src/rpl_mjlab/tasks/flat_control.py)

The fixed-action check used seed 1 and 32 policy steps (0.64 s) at the nominal standing reset, with action delay and domain randomization disabled. Both backends registered both feet in contact on step 3 using a 1 N threshold on the world-Z reaction. CUDA samples at the end of step 3 were about 24 N per foot in IsaacGym and 527 N per foot in MJLab. At the end of step 4 they were 423–429 N and about 249 N respectively. The sources use different contact solvers and sample at different stages. IsaacGym exposes the net reaction from the last simulated substep. The MJLab comparison samples its world-frame contact sensor after the policy-step forward pass and reverses the sensor sign to express the reaction on the foot.

| Device | Joint RMS difference | Maximum joint difference | Maximum root position difference |
| --- | ---: | ---: | ---: |
| CPU | 0.00375 rad | 0.02153 rad | 8.8 mm |
| RTX 4090 Laptop GPU | 0.00475 rad | 0.02121 rad | 12.4 mm |

[CPU IsaacGym trace](../artifacts/reference/g1_flat_isaacgym_cpu.json) · [CPU MJLab trace](../artifacts/reference/g1_flat_mjlab_cpu.json) · [CUDA IsaacGym trace](../artifacts/reference/g1_flat_isaacgym_cuda.json) · [CUDA MJLab trace](../artifacts/reference/g1_flat_mjlab_cuda.json)

The released IsaacGym task steps commands, curricula, and randomization before termination and reward. It saves terminal observations before resetting the affected worlds. Native MJLab advances commands after scoring and reset. The port's high-level `RplEnv` forwards the integrated state before advancing commands and step events, then captures terminal observations before respawn. A second forward pass refreshes the respawned state when worlds reset. The staggered motion-timeout check exercises this order and confirms that only reset worlds restart their episode counters. [Holosoma step order](https://github.com/amazon-far/holosoma/blob/91647eed1ba82db3b242cd1057035ab76b63c5c0/src/holosoma/holosoma/envs/base_task/base_task.py) · [Native MJLab step order](https://github.com/mujocolab/mjlab/blob/d872bfd2b048da657345c07669172fa284b38abf/src/mjlab/envs/manager_based_rl_env.py) · [RPL step implementation](../src/rpl_mjlab/tasks/environment.py)

## Simplified terrain implementation

The selected migration profile uses user-approved terrain simplifications. The layout retains 10 difficulty rows, 8 m × 8 m tiles, 1 m flat connectors, and the released route column proportions. The MJLab grid is centered in world XY and generated with its seeded random-number generator. [Simplified generator](../src/rpl_mjlab/terrains/simplified.py) · [Released presets](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/config_values/terrain.py)

RPL's released distillation preset specifies 1 m connectors. The FAR-FALCON DAgger setting referenced in the source used 0 m. [Released terrain configuration](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/config_values/terrain.py)

| Route | Simplification |
| --- | --- |
| Stepping stones | Place every stone top at zero elevation and merge adjacent coplanar areas into boxes. Keep the released two-row and two-column pattern, difficulty-scaled gaps, center platform, and sampled pit depths. |
| Slopes in both directions | Replace the rough, sampled pyramid with four smooth inclined faces and a level center platform. Use the released sign and nominal unroughened platform elevation. |
| Stairs in both directions | Use boxes with level treads, vertical risers, and a level center platform. Use the released nominal difficulty-based rise and tread-width range. Per-riser height offsets and folded mesh corners are removed in this mode. |

At difficulty 0.9, the checked tiles use 36 geoms for stones, 51 for ascending stairs, 15 for descending stairs, and 7 for slopes, including the two connector geoms in each. The same native geometry supplies collision, visibility, and the signed 5 cm by 5 mm RPL height grid. Box footprints write half-open cell ranges, as in the source heightfield. Slope faces are evaluated on the grid and quantized toward zero. The height queries retain the source's lower-cell scan, optional four-neighbor offsets, minimum base clearance samples, maximum foot clearance samples, and world-Z override on stones. [Heightfield implementation](../src/rpl_mjlab/terrains/heights.py) · [CPU and CUDA validation](PHASE_2_VALIDATION.md)

### Broadphase at training scale

MuJoCo Warp 4.0.1 sums sweep-and-prune work across all worlds in a signed 32-bit accumulator. With the previous MJLab box layout and 4,096 worlds per GPU, the terrain alone generates about 2.93 billion sweep work items for stones and 13.85 billion for stairs. The resulting overflow drops ground contacts. The mixed atlas also exceeds the limit at 2,048 worlds per GPU.

RPL-MJLab uses Warp's filtered-pair `NXN` broadphase for all Simplified terrain profiles. Each descending stair uses one stacked box per height layer. The boxes fill the same volume as the previous rings, including vertical risers and level treads. The decomposition can affect the contact manifold at box boundaries. The full atlas retains all 200 tiles, route proportions, spawn origins, and world counts. CPU comparisons for seeds 1–4 found identical origins and signed height samples across the full stairs and mixed atlases. [Terrain geometry](../src/rpl_mjlab/terrains/simplified.py) · [Broadphase selection](../src/rpl_mjlab/tasks/simplified_control.py)

The 20-world CPU contact check passed for each profile. It verifies the selected broadphase, upward foot contact in every world, height observations, and individual terrain resets. A paired CPU rollout with the bundled RPL teachers used one world per mixed-atlas route, level 2, seed 1, and 24 steps at a 0.6 m/s command. Both revisions had zero falls and timeouts. Mean forward-velocity error changed by less than 0.001 m/s on each route. One-update stairs PPO and mixed DAgger smoke runs produced finite checkpoints and valid ONNX exports.

The CUDA server checks registered both feet in every world at production counts with `NXN`. In the slopes A/B test, `NXN` delivered 1.5× the PPO throughput of sweep-and-prune. [Full-size CUDA results](PHASE_5_SERVER_VALIDATION.md#full-size-broadphase-validation)

For the fixed RPL training atlas on CUDA, a bounding-volume hierarchy limits each moving geom's `NXN` search to nearby static geoms. The port then applies Warp's original pair filters and narrowphase. It keeps implicit and explicit pair IDs and the original filters for plane and sensor pairs. The post-reset forward reuses broadphase candidates for worlds whose generalized positions still match the post-integration forward. It recomputes constraints, contact forces, and sensors in every world. CPU and unsupported models use the original Warp path. CUDA candidate and contact emission can occur in a different order, with corresponding floating-point differences in the solver. [Implementation](../src/rpl_mjlab/terrains/broadphase.py) · [Parity check](../scripts/check_rollout_broadphase.py)

```bash
./mjlab-env.sh run python scripts/check_simplified_terrain.py --device cuda:0 --profile stones --num-envs 4096
./mjlab-env.sh run python scripts/check_simplified_terrain.py --device cuda:0 --profile stairs --num-envs 4096
./mjlab-env.sh run python scripts/check_simplified_terrain.py --device cuda:0 --profile mixed --num-envs 2048
./mjlab-env.sh run python scripts/check_simplified_terrain.py --device cuda:0 --profile slopes --num-envs 4096
```

The exact rough-terrain prototypes and capacity measurements are preserved for comparison. [Experiment archive](ROUGH_TERRAIN_EXPERIMENTS.md)

## Loco-manipulation velocity and friction

The IsaacGym root state reports the pelvis center-of-mass linear velocity alongside the pelvis link pose. With a 0.1 m body-frame COM offset and 15 rad/s yaw, the CPU and GPU probes reported a 0.2 m/s forward velocity while the link origin moved sideways at about −1.50 m/s over the first 5 ms. The port writes the spawn velocity using MJLab's COM API and reads COM linear velocity in the critic. [IsaacGym probe](../scripts/probe_isaacgym_contact_semantics.py) · [Spawn event](../src/rpl_mjlab/tasks/simplified_control.py) · [Critic observation](../src/rpl_mjlab/tasks/observations.py)

IsaacGym combines the two friction coefficients by arithmetic mean. A wide sliding block on the reference triangle-mesh material confirmed this on CPU and CUDA, including negative robot inputs. MuJoCo's default equal-priority geom rule uses the larger coefficient. The Simplified loco-manipulation configuration gives G1 collision geoms higher priority and stores `(sample + 1) / 2` as their tangential friction. The keyed startup sample remains the released signed value. The Warp check reads both tangential contact coefficients directly on G1. [Friction event](../src/rpl_mjlab/tasks/randomization.py) · [Contact fixture](../scripts/check_accad_motion.py)

## Hand perturbations and reset behavior

The IsaacGym translational hand Jacobian matched Warp's COM Jacobian within 4.4e-6 in the fixed G1 pose. Evaluating at the hand link origin changed the Jacobian by up to 0.054. The port computes the torque budget from the COM Jacobian, applies the force at the released wrist-to-hand extension point, and writes the equivalent moment about the current COM at each physics substep. The base-frame observation uses the force computed at the start of the control step. Both presets gate out the X and Y components. The source samples a duration and random-force flag but keeps applying the force between command resamples. [Source force manager](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/envs/loco_manip_force_manager.py) · [Jacobian check](../scripts/check_hand_jacobians.py) · [Warp wrench implementation](../src/rpl_mjlab/tasks/hand_forces.py)

The released loco-manipulation reset keeps the keyed randomization episode counter at zero. The episode-length tracker consumes and clears the saved length before the upper-body command reads it. The physical arm reset therefore evaluates at the new clip start, while the reference command uses the one-step lookahead or frozen phase. The port follows both runtime behaviors. [Released reset order](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/envs/loco_manip_manager.py) · [Episode tracker](https://github.com/amazon-far/holosoma/blob/91647eed1ba82db3b242cd1057035ab76b63c5c0/src/holosoma/holosoma/managers/curriculum/terms/locomotion.py) · [Motion fixture](../scripts/check_accad_motion.py)

The released-model check identified a startup error in the Warp wrench adapter. A full reset cleared the application points to the world origin while spawning robots across the terrain atlas. The adapter now builds the first COM moments from the spawned hand poses. The measured load probe went from 16 early terminations to zero with the same forces, Newton solver, and constraint capacity. The loco-manipulation timeout also uses the released 501-step ceiling calculated with IsaacGym's float32 timestep. [Release-model validation](PHASE_5_VALIDATION.md#warm-up-wrench-correction)
