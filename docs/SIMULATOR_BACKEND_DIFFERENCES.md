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

The released IsaacGym task steps its command, curriculum, and randomization managers before terminations and rewards. Native MJLab computes terminations and rewards after decimation and advances commands after the reset and forward pass. Derived MuJoCo body state at termination can still reflect the last substep's input. Phase 1 reads integrated root position and quaternion directly for height and tilt. Phase 2 needs to preserve the reference task order when adding commands and rewards and verify contact history and friction randomization on rough terrain. [Holosoma step order](../../RPL/thirdparty/holosoma/src/holosoma/holosoma/envs/base_task/base_task.py) · [MJLab step order](../../mjlab/src/mjlab/envs/manager_based_rl_env.py)
