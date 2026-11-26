# IsaacGym and MuJoCo Warp differences

## Joint speed limits

A one-substep test used the released G1 URDF, standing pose, and armatures with torque, gravity, and contact disabled. At 19 rad/s, the tested knee agreed across backends. Starting at 45 rad/s on CUDA, IsaacGym reduced it to 19.6874 rad/s and advanced the joint by 0.09844 rad. MuJoCo Warp returned 43.4175 rad/s and advanced it by 0.21709 rad. CPU showed the same difference. PhysX enforces a joint-speed limit during the solve and the pinned MuJoCo Warp provides no corresponding constraint. [Probe script](../scripts/probe_g1_velocity_limit.py) · [IsaacGym CUDA result](../artifacts/reference/isaacgym_velocity_cuda.json) · [MuJoCo Warp CUDA result](../artifacts/reference/mujoco_warp_velocity_cuda.json)

On IsaacGym CUDA, the released teachers ran for 512 control steps in 80 environments across all four terrain routes with seed 1. Of 4,751,360 joint velocities sampled immediately after a physics substep, 832 (0.0175%) reached at least 95% of the released limit and 54 (0.00114%) exceeded 100.1%. Most near-limit samples came from the ankle-roll joints. The largest observed ratio was 1.267. [Teacher rollout measurements](../artifacts/reference/teacher_speed_limits_cuda.json)

The first four stepping-stones PPO iterations used 64 environments and seed 1. Of 712,704 joint samples, 1,541 (0.216%) reached at least 95% of their limit and 205 (0.0288%) exceeded 100.1%. At least one joint was near its limit in 6.00% of environment substeps. The largest ratio was 1.454. [Early PPO measurements](../artifacts/reference/stones_speed_limits_cuda.json) · [Measurement script](../artifacts/reference/measure_reference_speed_limits.py)

The port uses native MuJoCo Warp integration and carries the released per-joint speed thresholds forward to the velocity rewards. When expert training is available, compare the frequency, magnitude, and duration of overspeed in early PPO and trained-policy rollouts alongside falls, tracking errors, and terrain progression. Revisit backend enforcement if overspeed is sustained, increases materially, or coincides with degraded training or traversal. [RPL velocity rewards](../../RPL/rpl_training/terms/reward.py) · [Released reward weights](../../RPL/rpl_training/config_values/reward.py)

## Solver and ground contact

| Setting | IsaacGym reference | MJLab flat fixture |
| --- | --- | --- |
| Timing | 5 ms physics, 20 ms control | 5 ms physics, 20 ms control |
| Solver | PhysX TGS, four position iterations and zero velocity iterations | MuJoCo Warp Newton, up to 100 iterations and 50 line-search iterations, implicit-fast integration |
| Contact | 0.01 m contact offset, 0 m rest offset, 0.5 m/s bounce threshold, and 1 m/s maximum depenetration velocity | Native URDF geom contact parameters and pyramidal friction cone |
| Flat ground | Plane with static and dynamic friction 1.0, restitution 0.0 | Plane geom with sliding friction 1.0 and native geom friction mixing |

[RPL PhysX preset](../../RPL/rpl_training/config_values/simulator.py) · [MJLab simulation defaults](../../mjlab/src/mjlab/sim/sim.py) · [Flat task](../src/rpl_mjlab/tasks/flat_control.py)

The fixed-action check used seed 1 and 32 policy steps (0.64 s) at the nominal standing reset, with action delay and domain randomization disabled. Both backends registered both feet in contact on step 3 using a 1 N threshold on the world-Z reaction. CUDA samples at the end of step 3 were about 24 N per foot in IsaacGym and 527 N per foot in MJLab. At the end of step 4 they were 423–429 N and about 249 N respectively. The sources use different contact solvers and sample at different stages. IsaacGym exposes the net reaction from the last simulated substep. The MJLab comparison samples its world-frame contact sensor after the policy-step forward pass and reverses the sensor sign to express the reaction on the foot.

| Device | Joint RMS difference | Maximum joint difference | Maximum root position difference |
| --- | ---: | ---: | ---: |
| CPU | 0.00375 rad | 0.02153 rad | 8.8 mm |
| RTX 4090 Laptop GPU | 0.00475 rad | 0.02121 rad | 12.4 mm |

[CPU IsaacGym trace](../artifacts/reference/g1_flat_isaacgym_cpu.json) · [CPU MJLab trace](../artifacts/reference/g1_flat_mjlab_cpu.json) · [CUDA IsaacGym trace](../artifacts/reference/g1_flat_isaacgym_cuda.json) · [CUDA MJLab trace](../artifacts/reference/g1_flat_mjlab_cuda.json)

The released IsaacGym task steps commands, curricula, and randomization before termination and reward. It saves terminal observations before resetting the affected worlds. Native MJLab advances commands after scoring and reset. The port's high-level `RplEnv` forwards the integrated state before advancing commands and step events, then captures terminal observations before respawn. A second forward pass refreshes the respawned state when worlds reset. The staggered motion-timeout check exercises this order and confirms that only reset worlds restart their episode counters. [Holosoma step order](../../RPL/thirdparty/holosoma/src/holosoma/holosoma/envs/base_task/base_task.py) · [Native MJLab step order](../../mjlab/src/mjlab/envs/manager_based_rl_env.py) · [RPL step implementation](../src/rpl_mjlab/tasks/environment.py)

## Rough-terrain collision geometry

The released RPL terrain generator moves vertices horizontally before creating the PhysX triangle mesh. At steep edges this creates vertical walls and keeps the raw height grid available separately for privileged observations. A native MuJoCo heightfield keeps vertex XY positions on a regular grid, replacing some walls with ramps. A single MuJoCo mesh geom uses the convex hull for collision. At one sampled stone gap the hull top was 0.01 m and the released triangle surface was −0.70 m. A world-attached rigid flex preserves the input triangle topology, but MuJoCo Warp 4.0.1 rejected the model on CPU and CUDA with `Rigid flexes are not implemented.` [Released conversion code](../../RPL/thirdparty/holosoma/src/holosoma/holosoma/utils/terrain_utils.py#L231) · [MuJoCo collision geometry](https://mujoco.readthedocs.io/en/3.3.3/computation/#checking)

The probe used seed 1 and row 9 of the first column of the released stepping-stones and ascending-stairs generators. It compared downward rays against the released triangles and a Warp heightfield constructed from the same raw samples. Rays placed inside flat cells agreed with the raw heights within 0.002 mm, which checked axis order and scale. The steep-edge probes measured surface geometry at fixed XY coordinates.

| Terrain | Steep-edge probes | Difference over 1 cm on both devices | Maximum difference on CPU and CUDA |
| --- | ---: | ---: | ---: |
| Stepping stones | 736 | 660 | 35.5 cm |
| Ascending stairs | 4,560 | 4,560 | 18.4 cm |

A separate CUDA check at exact height-grid vertices returned the heightfield minimum for six of 256 sampled stair nodes, with a maximum difference of 2.47 m. The CPU check agreed at those nodes. The steep-edge table uses rays away from exact grid vertices. Keep the released raw lookup for RPL privileged heights when the terrain work resumes. [Terrain probe](../scripts/probe_rpl_terrain.py) · [CPU report](../artifacts/reference/rpl_terrain_geometry_cpu.json) · [CUDA report](../artifacts/reference/rpl_terrain_geometry_cuda.json)

### Native collider prototype

The prototype merges flat rectangular regions into native MuJoCo boxes and uses closed convex prisms for irregular facets. The ascending stair fixture includes 24 folded triangles with downward-facing normals. The converter uses those faces as local undersides so it retains the open strips beneath the folds. The two initial tiles used 331 geoms for stones and 73 for stairs. [Collider implementation](../src/rpl_mjlab/terrains/collision.py)

On CPU and CUDA, all 14,892 rays tested away from exact edge ties matched the released stone and stair surface within 5.5 µm. They also matched its hit classification and the sampled surface normals within 2°. Exact edge ties still produced three missed rays and three distance discrepancies on the stone tile. Use the released triangle mesh for RPL depth rays and the released raw grid for privileged height queries. [CPU geometry report](../artifacts/reference/rpl_convex_tiles_cpu.json) · [CUDA geometry report](../artifacts/reference/rpl_convex_tiles_cuda.json)

| G1 placement | IsaacGym first upward reaction (left, right) | MJLab first upward reaction (left, right) |
| --- | --- | --- |
| Stone top | 3, 3 | 3, 3 |
| Stone gap | 19, 19 | 19, 19 |
| Stair center | 3, 3 | 3, 3 |
| Stair edge | None, 3 | 13, 3 |

Both devices produced the same first-step indices for a vertical reaction above 1 N. At the stair edge the MJLab left foot contacted the riser on steps 12–13. Its contact normal was horizontal, with an upward friction component on step 13. Reference rays placed the riser at the same Y coordinate of 1.95 m. Across the 32 control steps, maximum root-position separation was 7.6 cm on CPU and 8.6 cm on CUDA in the stone gap, where both feet dropped to the pit floor at step 19. [CPU contact report](../artifacts/reference/rpl_terrain_contacts_mjlab_cpu.json) · [CUDA contact report](../artifacts/reference/rpl_terrain_contacts_mjlab_cuda.json) · [Riser contact normals](../artifacts/reference/rpl_stair_riser_contact.log)

Single-tile CUDA tests at 32, 256, and 1,024 parallel worlds reported zero overflow flags. At 1,024 worlds the fixed-action benchmark measured about 235,000 physics steps per second on stones and 466,000 on stairs, summed across worlds. These tests use one isolated tile for each scene. [32 worlds](../artifacts/reference/rpl_terrain_scaling_32.json) · [256 worlds](../artifacts/reference/rpl_terrain_scaling_256.json) · [1,024 worlds](../artifacts/reference/rpl_terrain_scaling_1024.json)

### Rough slopes and atlas capacity

The hard ascending, descending, and mixed-preset slope samples each needed roughly 47,000 native geoms with boxes and prisms alone. Using native heightfields on unshifted, triangulation-matched patches reduced those counts to 15,733, 16,848, and 12,668. On CPU, every off-tie ray on those patches hit within 1.5 µm. The ascending slope had one sampled wall normal outside 2°. Exact edge ties produced additional ray disagreements, as in the stone comparison. [Slope geometry report](../artifacts/reference/rpl_hybrid_slopes_cpu.json)

An isolated 32-world ascending-slope test on CUDA completed with zero overflow flags. Its scene took 67 seconds to initialize, reduced free device memory by about 2.2 GiB, and ran at about 103 physics steps per second across all worlds. These measurements apply to the full single-tile collider set. [Single-tile slope report](../artifacts/reference/rpl_slope_scaling_32.json)

Converting the 20 hard tiles in the actual seeded slopes atlas produced 318,448 colliders with this implementation. With the row loaded in every world, the Warp arrays for each geom's three position values and nine rotation values would require 14.58 GiB at 1,024 worlds or 58.31 GiB at the released 4,096-world batch size. These estimates cover just the collider transforms for that row. The model loader also enumerates all unfiltered geom pairs before applying the configured broadphase. The two 64-bit index arrays for those pairs alone would require about 756 GiB of host memory. [Actual atlas row capacity report](../artifacts/reference/rpl_slope_atlas_capacity.json) · [Pinned Warp pair-table construction](../.venv/lib/python3.13/site-packages/mujoco_warp/_src/io.py#L897)

### Fixed collision window

The prototype limits each test scene to colliders that intersect a 2 m × 2 m XY window around the spawn. It retains whole colliders at the boundary. Across the three slope traces on CPU, the window retained 61–94 colliders, and all sampled robot geom bounds stayed within 0.50 m of the window center. On the ascending-slope sample, the 93-collider CUDA scene ran at 31,143 physics steps per second at 32 worlds and 355,666 at 1,024 worlds. The 32-, 256-, and 1,024-world runs all reported zero overflow flags. [CPU window report](../artifacts/reference/rpl_slope_local_cpu.json) · [32 worlds](../artifacts/reference/rpl_slope_local_32.json) · [256 worlds](../artifacts/reference/rpl_slope_local_256.json) · [1,024 worlds](../artifacts/reference/rpl_slope_local_1024.json)

At 32 worlds, the fixed-window and full-tile ascending-slope CUDA runs both recorded the first upward foot reaction on step 4. Over 32 control steps the maximum root-position separation was 0.13 mm and the maximum joint-angle difference was 0.0019 rad. Individual upward foot-force samples differed by up to 68.7 N. The window stayed fixed throughout these checks. Window refreshes, cross-tile traversal, and curriculum resets require separate validation before the terrain can be used for training.

## Simplified terrain implementation

The selected migration profile uses user-approved terrain simplifications. The layout retains 10 difficulty rows, 8 m × 8 m tiles, 1 m flat connectors, and the released route column proportions. The MJLab grid is centered in world XY and generated with its seeded random-number generator. [Simplified generator](../src/rpl_mjlab/terrains/simplified.py) · [Released presets](../../RPL/rpl_training/config_values/terrain.py)

| Route | Simplification |
| --- | --- |
| Stepping stones | Place every stone top at zero elevation and merge adjacent coplanar areas into boxes. Keep the released two-row and two-column pattern, difficulty-scaled gaps, center platform, and sampled pit depths. |
| Slopes in both directions | Replace the rough, sampled pyramid with four smooth inclined faces and a level center platform. Use the released sign and nominal unroughened platform elevation. |
| Stairs in both directions | Use rectangular rings with level treads, vertical risers, and a level center platform. Use the released nominal difficulty-based rise and tread-width range. Per-riser height offsets and folded mesh corners are removed in this mode. |

At difficulty 0.9, the checked tiles used 36 geoms for stones, 51 for a stair tile, and 7 for a slope tile, including the two connector geoms in each. The same native geometry supplies collision, visibility, and the signed 5 cm by 5 mm RPL height grid. Box footprints write half-open cell ranges, as in the source heightfield. Slope faces are evaluated on the grid and quantized toward zero. The height queries retain the source's lower-cell scan, optional four-neighbor offsets, minimum base clearance samples, maximum foot clearance samples, and world-Z override on stones. [Heightfield implementation](../src/rpl_mjlab/terrains/heights.py) · [CPU and CUDA validation](../MIGRATION_PLAN.md#simplified-terrain-implementation)

## Loco-manipulation velocity and friction

The IsaacGym root state reports the pelvis center-of-mass linear velocity alongside the pelvis link pose. With a 0.1 m body-frame COM offset and 15 rad/s yaw, the CPU and GPU probes reported a 0.2 m/s forward velocity while the link origin moved sideways at about −1.50 m/s over the first 5 ms. The port writes the spawn velocity using MJLab's COM API and reads COM linear velocity in the critic. [IsaacGym probe](../scripts/probe_isaacgym_contact_semantics.py) · [Spawn event](../src/rpl_mjlab/tasks/simplified_control.py) · [Critic observation](../src/rpl_mjlab/tasks/observations.py)

IsaacGym combines the two friction coefficients by arithmetic mean. A wide sliding block on the reference triangle-mesh material confirmed this on CPU and CUDA, including negative robot inputs. MuJoCo's default equal-priority geom rule uses the larger coefficient. The Simplified loco-manipulation configuration gives G1 collision geoms higher priority and stores `(sample + 1) / 2` as their tangential friction. The keyed startup sample remains the released signed value. The Warp check reads both tangential contact coefficients directly on G1. [Friction event](../src/rpl_mjlab/tasks/randomization.py) · [Contact fixture](../scripts/check_accad_motion.py)

## Hand perturbations and reset behavior

The IsaacGym translational hand Jacobian matched Warp's COM Jacobian within 4.4e-6 in the fixed G1 pose. Evaluating at the hand link origin changed the Jacobian by up to 0.054. The port computes the torque budget from the COM Jacobian, applies the force at the released wrist-to-hand extension point, and writes the equivalent moment about the current COM at each physics substep. The base-frame observation uses the force computed at the start of the control step. Both presets gate out the X and Y components. The source samples a duration and random-force flag but keeps applying the force between command resamples. [Source force manager](../../RPL/rpl_training/envs/loco_manip_force_manager.py) · [Jacobian check](../scripts/check_hand_jacobians.py) · [Warp wrench implementation](../src/rpl_mjlab/tasks/hand_forces.py)

The released loco-manipulation reset keeps the keyed randomization episode counter at zero. The episode-length tracker consumes and clears the saved length before the upper-body command reads it. The physical arm reset therefore evaluates at the new clip start, while the reference command uses the one-step lookahead or frozen phase. The port follows both runtime behaviors. [Released reset order](../../RPL/rpl_training/envs/loco_manip_manager.py) · [Episode tracker](../../RPL/thirdparty/holosoma/src/holosoma/holosoma/managers/curriculum/terms/locomotion.py) · [Motion fixture](../scripts/check_accad_motion.py)
