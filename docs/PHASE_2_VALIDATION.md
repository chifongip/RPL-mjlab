# Phase 2 validation

The reference was the pinned RPL and Holosoma checkout. The target was the local MJLab checkout through the UV environment. CUDA runs used the RTX 4090 Laptop GPU. The terrain profile was the approved **Simplified** implementation. [Pinned revisions and terrain decision](../MIGRATION_PLAN.md#phase-2--terrains-task-terms-and-observations)

| Check | Result |
| --- | --- |
| Released RPL test suite | 70 passed on CPU. |
| Simplified terrain | CPU and CUDA ran the complete 200-tile atlas with 22 worlds and 7,795 geoms. Both feet registered contacts. No overflowing worlds were observed in the control check. Height termination and single-world terrain reset passed. |
| Shared height grid | All five outputs matched the released source on CPU and CUDA, covering yaw-aligned scans, cell offsets, relative depth, base clearance, and foot clearance. |
| Command and observation fixtures | Seeded CPU commands matched across 600 worlds for each profile. CUDA checked the command masks. Noisy expert observations matched on CPU. The same fixed inputs with noise disabled matched on CPU and CUDA. Both devices checked terminal previews and retained history. |
| ACCAD and motion termination | CPU and CUDA matched position and velocity interpolation, including clip wrap and end times. The integrated runs verified staggered timeouts, terminal observations, and row progression. |
| Hand wrenches and friction | The hand COM Jacobian matched the IsaacGym fixture within 4.4e-6 on CPU and CUDA. The rollout verified the vertical force, its moment about the hand COM, wrench clearing on reset, and both tangential G1 contact coefficients. |
| Reward equations | CPU and CUDA matched 245 weighted terms across four expert presets and distillation. The integrated runs verified the two body streams and step-duration scaling. Distillation checked terrain-only rays against the platform heights. |

The fixed-input fixtures test the released numerical rules. The short rollouts exercise their integration with MJLab. PPO-MA updates, continuation from checkpoints, training at the released world counts, and policy quality are Phase 3 checks.

## Reproduce with saved fixtures

Run from the RPL-mjlab repository. The workspace keeps the captured fixtures under artifacts/reference/phase2/. The Python checks also accept --reference in the pinned IsaacGym/Holosoma environment to regenerate the fixture named on the command line. The hand Jacobian capture uses the exported expert preset in artifacts/reference/.

~~~bash
fixture_dir=artifacts/reference/phase2
for device in cpu cuda:0; do
    ./mjlab-env.sh run python -B scripts/check_simplified_terrain.py --num-envs 22 --device "$device"
    ./mjlab-env.sh run python -B scripts/check_terrain_heights.py "$fixture_dir/rpl-height-reference.pt" --device "$device"
    ./mjlab-env.sh run python -B scripts/check_locomotion_commands.py "$fixture_dir/rpl-commands-reference.pt" --device "$device"
    ./mjlab-env.sh run python -B scripts/check_rpl_observations.py "$fixture_dir/rpl-observation-reference.pt" --device "$device"
    ./mjlab-env.sh run python -B scripts/check_hand_jacobians.py "$fixture_dir/rpl-hand-reference.pt" --device "$device"
    ./mjlab-env.sh run python -B scripts/check_rpl_rewards.py "$fixture_dir/rpl-reward-reference.pt" --device "$device"
    ./mjlab-env.sh run python -B scripts/check_accad_motion.py "$fixture_dir/rpl-accad-reference.pt" --device "$device"
    ./mjlab-env.sh run python -B scripts/check_accad_motion.py "$fixture_dir/rpl-accad-reference.pt" --device "$device" --distill
done
~~~
