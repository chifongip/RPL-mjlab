# Phase 2 validation

The reference was the pinned RPL and Holosoma checkout. The target was the local MJLab checkout through the UV environment. CUDA runs used the RTX 4090 Laptop GPU. The terrain profile was the approved **Simplified** implementation. [Pinned revisions](../MIGRATION_PLAN.md#pinned-references) · [Terrain decision](SIMULATOR_BACKEND_DIFFERENCES.md#simplified-terrain-implementation)

| Check | Result |
| --- | --- |
| Released RPL test suite | 70 passed on CPU. |
| Simplified terrain | CPU and CUDA ran the complete 200-tile atlas with 22 worlds and 7,795 geoms. Both feet registered contacts. No overflowing worlds were observed in the control check. Height termination and single-world terrain reset passed. |
| Shared height grid | All five outputs matched the released source on CPU and CUDA, covering yaw-aligned scans, cell offsets, relative depth, base clearance, and foot clearance. |
| Command and observation fixtures | Seeded CPU commands matched across 600 worlds for each profile. CUDA checked the command masks. Noisy expert observations matched on CPU. The same fixed inputs with noise disabled matched on CPU and CUDA. Both devices checked terminal previews and retained history. |
| ACCAD and motion termination | CPU and CUDA matched position and velocity interpolation, including clip wrap and end times. The integrated runs verified staggered timeouts, terminal observations, and row progression. |
| Hand wrenches and friction | The hand COM Jacobian matched the IsaacGym fixture within 4.4e-6 on CPU and CUDA. The rollout verified the vertical force, its moment about the hand COM, wrench clearing on reset, and both tangential G1 contact coefficients. |
| Reward equations | CPU and CUDA matched 245 weighted terms across four expert presets and distillation. The integrated runs verified the two body streams and step-duration scaling. Distillation checked terrain-only rays against the platform heights. |

The fixed-input fixtures test the released numerical rules and per-family settings. The expert-mode integration test uses the mixed atlas to exercise every route in one rollout. The GPU server smoke tests cover training at the released total world counts. [GPU server validation](PHASE_5_SERVER_VALIDATION.md)

## Pre-PPO review

The source invokes its reset curricula on every control step, including steps without a completed episode. Expert penalty and domain-randomization scales therefore update each step. The episode average, per-world command scales, and terrain levels update on resets. The rollout check exercises both cases. [Source step](https://github.com/amazon-far/holosoma/blob/91647eed1ba82db3b242cd1057035ab76b63c5c0/src/holosoma/holosoma/envs/base_task/base_task.py#L475) · [Port curriculum](../src/rpl_mjlab/tasks/loco_manip.py)

PPO-MA replaces the episode-length tensor when it randomizes initial lengths. Rewards now read the live tensor. A full training reset clears previous episode lengths, timeout flags, and rollout extras before priming with a zero-action step. It redraws the hand-force application ratios and axis weights while preserving the force curriculum scale. The rollout check covers buffer replacement, full-reset state, and retention of the force settings during an individual episode reset. [PPO-MA startup](https://github.com/amazon-far/holosoma/blob/91647eed1ba82db3b242cd1057035ab76b63c5c0/src/holosoma/holosoma/agents/ppo/ppo_ma.py#L240) · [Source force initialization](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/envs/loco_manip_force_manager.py#L95) · [Rollout check](../scripts/check_accad_motion.py)

The expert and distillation rollout regressions passed on CPU and CUDA. The 70 released reference tests passed again.

Phase 3 verified the effective episode-tracker horizon by instantiating the released curriculum manager. Its term uses a base horizon of 1,000 at 4,096 worlds. [Phase 3 source behavior](PHASE_3_VALIDATION.md#source-behavior)

### PPO-MA adapter contract

| Interface | Required behavior |
| --- | --- |
| Startup | Use the zero-action `RplEnv.reset_all()` warm-up and preserve the released initial-episode randomization. |
| Actions | Pass 29 values in released order, 15 legs and waist followed by 14 arms. |
| Expert actor observations | Both bodies receive the 575-value `actor_state_obs`. The lower body also consumes the 160-value `perception_obs`. |
| Expert critic observations | Both bodies receive the 620-value `critic_state_obs`. The lower body also consumes the 160-value `perception_obs_wo_noise`. |
| Episode ends | Combine terminated and truncated flags for episode boundaries. Bootstrap the source timeout mask using the matching rows in `extras["final_observations"]`. |
| Rewards | Use `extras["rewards_ma"]` for the lower and upper body. The returned rewards already include the 20 ms control period. |
| Checkpoints | Port the released episode tracker and penalty state, including suppression of the next tracker update after restore. Verify curriculum synchronization across ranks. |

[Released input groups](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/config_values/algo.py) · [Released checkpoint behavior](https://github.com/amazon-far/holosoma/blob/91647eed1ba82db3b242cd1057035ab76b63c5c0/src/holosoma/holosoma/envs/locomotion/locomotion_manager.py#L319) · [MJLab task environment](../src/rpl_mjlab/tasks/environment.py)

## Reproduce with saved fixtures

Run from `RPL-mjlab`. The workspace keeps the captured fixtures under `artifacts/reference/phase2/`. The checks accept `--reference` in the pinned IsaacGym and Holosoma environment to regenerate the named fixture. The hand Jacobian capture uses the exported expert preset in `artifacts/reference/`. [Reference environment and baseline capture](BASELINE_VALIDATION.md#regenerate-reference-fixtures)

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
