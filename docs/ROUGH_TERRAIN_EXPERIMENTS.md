# Archived rough-terrain experiments

These prototypes compared native MuJoCo collision geometry with the released rough IsaacGym meshes. The migration uses the approved Simplified atlas for training. Exact reconstruction of a single hard slope row was estimated to require 58.31 GiB of device memory for collider transforms at the released 4,096-world count. The original scripts and measurements remain available for comparison. [Active terrain decision](SIMULATOR_BACKEND_DIFFERENCES.md#simplified-terrain-implementation) · [InstinctMJ box generator](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/src/instinct_mj/terrains/trimesh/mesh_terrains.py#L1727) · [Reference terrain probe](../scripts/probe_rpl_terrain.py)

## Collision geometry

The released RPL terrain generator moves vertices horizontally before creating the PhysX triangle mesh. At steep edges this creates vertical walls and keeps the raw height grid available separately for privileged observations. A native MuJoCo heightfield keeps vertex XY positions on a regular grid, replacing some walls with ramps. A single MuJoCo mesh geom uses the convex hull for collision. At one sampled stone gap the hull top was 0.01 m and the released triangle surface was −0.70 m. A world-attached rigid flex preserves the input triangle topology, but MuJoCo Warp 4.0.1 rejected the model on CPU and CUDA with `Rigid flexes are not implemented.` [Released conversion code](https://github.com/amazon-far/holosoma/blob/91647eed1ba82db3b242cd1057035ab76b63c5c0/src/holosoma/holosoma/utils/terrain_utils.py#L231) · [MuJoCo collision geometry](https://mujoco.readthedocs.io/en/3.3.3/computation/#checking)

The probe used seed 1 and row 9 of the first column of the released stepping-stones and ascending-stairs generators. It compared downward rays against the released triangles and a Warp heightfield constructed from the same raw samples. Rays placed inside flat cells agreed with the raw heights within 0.002 mm, which checked axis order and scale. The steep-edge probes measured surface geometry at fixed XY coordinates.

| Terrain | Steep-edge probes | Difference over 1 cm on both devices | Maximum difference on CPU and CUDA |
| --- | ---: | ---: | ---: |
| Stepping stones | 736 | 660 | 35.5 cm |
| Ascending stairs | 4,560 | 4,560 | 18.4 cm |

A separate CUDA check at exact height-grid vertices returned the heightfield minimum for six of 256 sampled stair nodes, with a maximum difference of 2.47 m. The CPU check agreed at those nodes. The steep-edge table uses rays away from exact grid vertices. [Terrain probe](../scripts/probe_rpl_terrain.py) · [CPU report](../artifacts/reference/rpl_terrain_geometry_cpu.json) · [CUDA report](../artifacts/reference/rpl_terrain_geometry_cuda.json)

## Native collider prototype

The prototype merges flat rectangular regions into native MuJoCo boxes and uses closed convex prisms for irregular facets. The ascending stair fixture includes 24 folded triangles with downward-facing normals. The converter uses those faces as local undersides so it retains the open strips beneath the folds. The two initial tiles used 331 geoms for stones and 73 for stairs. [Collider implementation](../src/rpl_mjlab/terrains/collision.py)

On CPU and CUDA, all 14,892 rays tested away from exact edge ties matched the released stone and stair surface within 5.5 µm. They also matched its hit classification and the sampled surface normals within 2°. Exact edge ties still produced three missed rays and three distance discrepancies on the stone tile. These tests compared against the released raw grid and triangle mesh. [CPU geometry report](../artifacts/reference/rpl_convex_tiles_cpu.json) · [CUDA geometry report](../artifacts/reference/rpl_convex_tiles_cuda.json)

| G1 placement | IsaacGym first upward reaction (left, right) | MJLab first upward reaction (left, right) |
| --- | --- | --- |
| Stone top | 3, 3 | 3, 3 |
| Stone gap | 19, 19 | 19, 19 |
| Stair center | 3, 3 | 3, 3 |
| Stair edge | None, 3 | 13, 3 |

Both devices produced the same first-step indices for a vertical reaction above 1 N. At the stair edge the MJLab left foot contacted the riser on steps 12–13. Its contact normal was horizontal, with an upward friction component on step 13. Reference rays placed the riser at the same Y coordinate of 1.95 m. Across the 32 control steps, maximum root-position separation was 7.6 cm on CPU and 8.6 cm on CUDA in the stone gap, where both feet dropped to the pit floor at step 19. [CPU contact report](../artifacts/reference/rpl_terrain_contacts_mjlab_cpu.json) · [CUDA contact report](../artifacts/reference/rpl_terrain_contacts_mjlab_cuda.json) · [Riser contact normals](../artifacts/reference/rpl_stair_riser_contact.log)

Single-tile CUDA tests at 32, 256, and 1,024 parallel worlds reported zero overflow flags. At 1,024 worlds the fixed-action benchmark measured about 235,000 physics steps per second on stones and 466,000 on stairs, summed across worlds. These tests use one isolated tile for each scene. [32 worlds](../artifacts/reference/rpl_terrain_scaling_32.json) · [256 worlds](../artifacts/reference/rpl_terrain_scaling_256.json) · [1,024 worlds](../artifacts/reference/rpl_terrain_scaling_1024.json)

## Rough slopes and atlas capacity

The hard ascending, descending, and mixed-preset slope samples each needed roughly 47,000 native geoms with boxes and prisms alone. Using native heightfields on unshifted, triangulation-matched patches reduced those counts to 15,733, 16,848, and 12,668. On CPU, every off-tie ray on those patches hit within 1.5 µm. The ascending slope had one sampled wall normal outside 2°. Exact edge ties produced additional ray disagreements, as in the stone comparison. [Slope geometry report](../artifacts/reference/rpl_hybrid_slopes_cpu.json)

An isolated 32-world ascending-slope test on CUDA completed with zero overflow flags. Its scene took 67 seconds to initialize, reduced free device memory by about 2.2 GiB, and ran at about 103 physics steps per second across all worlds. These measurements apply to the full single-tile collider set. [Single-tile slope report](../artifacts/reference/rpl_slope_scaling_32.json)

Converting the 20 hard tiles in the actual seeded slopes atlas produced 318,448 colliders with this implementation. With the row loaded in every world, the Warp arrays for each geom's three position values and nine rotation values would require 14.58 GiB at 1,024 worlds or 58.31 GiB at the released 4,096-world batch size. These estimates cover just the collider transforms for that row. The model loader also enumerates all unfiltered geom pairs before applying the configured broadphase. The two 64-bit index arrays for those pairs alone would require about 756 GiB of host memory. [Actual atlas row capacity report](../artifacts/reference/rpl_slope_atlas_capacity.json) · [Pinned Warp pair-table construction](../.venv/lib/python3.13/site-packages/mujoco_warp/_src/io.py#L897)

## Fixed collision window

This prototype limited each test scene to colliders that intersect a 2 m × 2 m XY window around the spawn. It retains whole colliders at the boundary. Across the three slope traces on CPU, the window retained 61–94 colliders, and all sampled robot geom bounds stayed within 0.50 m of the window center. On the ascending-slope sample, the 93-collider CUDA scene ran at 31,143 physics steps per second at 32 worlds and 355,666 at 1,024 worlds. The 32-, 256-, and 1,024-world runs all reported zero overflow flags. [CPU window report](../artifacts/reference/rpl_slope_local_cpu.json) · [32 worlds](../artifacts/reference/rpl_slope_local_32.json) · [256 worlds](../artifacts/reference/rpl_slope_local_256.json) · [1,024 worlds](../artifacts/reference/rpl_slope_local_1024.json)

At 32 worlds, the fixed-window and full-tile ascending-slope CUDA runs both recorded the first upward foot reaction on step 4. Over 32 control steps the maximum root-position separation was 0.13 mm and the maximum joint-angle difference was 0.0019 rad. Individual upward foot-force samples differed by up to 68.7 N. The window stayed fixed throughout these checks. Moving windows and cross-tile transitions were outside this experiment.
