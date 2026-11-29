# Phase 3 · PPO-MA expert training

The trainer runs the released stones, directional stairs, and slopes presets over the port's **Simplified** terrain. The upper and lower bodies have separate Gaussian actors, critics, AdamW optimizers, and rollout buffers. The lower body sees the height map through the released CNN. The upper body receives only state history. Both policies use the released symmetry augmentation and adaptive KL schedule. [Algorithm preset](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/config_values/algo.py) · [Terrain differences](SIMULATOR_BACKEND_DIFFERENCES.md#simplified-terrain-implementation)

| Input | Lower body | Upper body |
| --- | ---: | ---: |
| Actor | 735 = 575 state + 160 height map | 575 state |
| Critic | 780 = 620 state + 160 height map | 620 state |
| Actions | 15 legs and waist | 14 arms |

## Source behavior

- PPO uses 24 control steps per rollout, five epochs, and four minibatches per epoch. Each successful iteration takes 20 steps in each of the four optimizers. The per-body rewards already include the 20 ms control period. The learner adds the discounted final value only to timeout rows and stops GAE at all episode boundaries. [Pinned trainer](https://github.com/amazon-far/holosoma/blob/91647eed1ba82db3b242cd1057035ab76b63c5c0/src/holosoma/holosoma/agents/ppo/ppo_ma.py) · [MJLab trainer](../src/rpl_mjlab/learning/ppo_ma.py)
- The preset specifies an episode-average horizon of 10,000 in the manager parameters. Holosoma constructs the tracker using the term's empty parameter dictionary, which yields an effective horizon of `max(1, int(1000 × worlds_per_rank / 4096))`. The port uses that effective value. The resume path restores the moving average and suppresses the next tracker update. As in Holosoma, checkpoint restore and rank synchronization write the published penalty scale. The reward curriculum keeps its own internal scale. [RPL preset](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/config_values/curriculum.py) · [Manager construction](https://github.com/amazon-far/holosoma/blob/91647eed1ba82db3b242cd1057035ab76b63c5c0/src/holosoma/holosoma/managers/curriculum/manager.py) · [Tracker and penalty term](https://github.com/amazon-far/holosoma/blob/91647eed1ba82db3b242cd1057035ab76b63c5c0/src/holosoma/holosoma/managers/curriculum/terms/locomotion.py)
- Rank zero broadcasts the episode average and published penalty scale. All ranks share initial weights and use global advantage moments, mean KL, and mean gradients. The base seed keys domain-randomization draws, and the base seed plus global rank seeds the rollout and MJLab's terrain generator. [Source rank setup](https://github.com/amazon-far/holosoma/blob/91647eed1ba82db3b242cd1057035ab76b63c5c0/src/holosoma/holosoma/train_agent.py) · [Source curriculum synchronization](https://github.com/amazon-far/holosoma/blob/91647eed1ba82db3b242cd1057035ab76b63c5c0/src/holosoma/holosoma/envs/locomotion/locomotion_manager.py)
- Checkpoints use the source actor, critic, optimizer, iteration, and curriculum keys. Resume starts at the saved iteration label and performs the requested number of updates, so resuming iteration 1 for one update produces another iteration 1 checkpoint in the new run directory. The source resets the environment before collecting the resumed rollout. Default preset runs specify 50,000 updates. The supplied stones teacher checkpoint records iteration 74,998. [Pinned load and save](https://github.com/amazon-far/holosoma/blob/91647eed1ba82db3b242cd1057035ab76b63c5c0/src/holosoma/holosoma/agents/ppo/ppo_ma.py) · [Expert settings](../src/rpl_mjlab/learning/expert_presets.json)
- The MJLab runner records TensorBoard events and its own resolved run configuration. ONNX uses opset 13 and the released fixed batch size of one, input names `actor_obs_lower_body` and `actor_obs_upper_body`, and a 29-value `action` output in released motor order. The export embeds the bundled URDF and its package-relative path. [MJLab export](../src/rpl_mjlab/learning/artifacts.py)

## Results

The deterministic CPU fixture used the pinned Holosoma trainer and passed a fixed rollout to both implementations. The fixture includes regular, timeout, and fall transitions. The comparison tolerance was `atol=3e-6, rtol=3e-5`. [Parity script](../scripts/check_ppo_ma.py)

| Comparison | Maximum absolute difference |
| --- | ---: |
| Initial model parameters | 0 |
| Rollout, timeout bootstrap, returns, symmetry, model outputs, losses, learning rates, and episode tracker | 1.91e-6 |
| Model parameters after one optimizer step per body | 1.33e-6 |

Training smoke tests ran with local MJLab via UV and PyTorch 2.14.0+cu130. CUDA used one RTX 4090 Laptop GPU. CPU used two Torch threads per rank.

| Device | Profile | Worlds per rank × ranks | Iterations in job | Optimizer steps added per network |
| --- | --- | ---: | ---: | ---: |
| CPU | Stones | 4 × 1 | 1 | 20 |
| CUDA | Stones | 8 × 1 | 2 | 40 |
| CUDA | Stairs, both directions | 20 × 1 | 2 | 40 |
| CUDA | Slopes, both directions | 20 × 1 | 2 | 40 |
| CUDA | Stones, resumed MJLab checkpoint | 8 × 1 | 1 | 20 |
| CUDA | Stones, resumed bundled Holosoma checkpoint | 8 × 1 | 1 | 20 |
| CPU with Gloo | Stairs | 2 × 2 | 1 | 20 |

The 20-world CUDA runs represent every column of the directional atlases. The smoke artifacts contain finite metrics and parameters. The checkpoint comparisons verify model updates on both bodies and carryover of all four optimizer counters on resume. The exported ONNX policies were evaluated on fixed-size test inputs against the corresponding PyTorch models with a maximum absolute difference of 2.86e-6. The CPU expert and distillation task regressions also passed after the episode-average correction. Phase 5 completed matched released-policy evaluation and measured memory and throughput at released total world counts across four NCCL ranks. Full training remains a separate GPU-server job. [Local Phase 5 results](PHASE_5_VALIDATION.md) · [GPU server results](PHASE_5_SERVER_VALIDATION.md)

The workspace stores smoke logs and the reference fixture under `artifacts/reference/phase3/`.

## Reproduce

Run from `RPL-mjlab` after syncing the local UV environment. Each `--output` path is a parent directory. This example starts with a fresh parent for the smoke matrix so the checkpoint glob selects a single run.

```bash
mkdir -p logs
out=$(mktemp -d logs/phase3-smoke.XXXXXX)
./mjlab-env.sh run python -m rpl_mjlab.learning.train stones \
  --device cuda --num-envs 8 --iterations 2 --output "$out/stones"
for profile in stairs slopes; do
  ./mjlab-env.sh run python -m rpl_mjlab.learning.train "$profile" \
    --device cuda --num-envs 20 --iterations 2 --output "$out/$profile"
done
./mjlab-env.sh run python -m rpl_mjlab.learning.train stones \
  --device cuda --num-envs 8 --iterations 1 \
  --resume "$out/stones"/*/model_00001.pt --output "$out/stones-resume"
./mjlab-env.sh run python -m rpl_mjlab.learning.train stones \
  --device cuda --num-envs 8 --iterations 1 --output "$out/release-resume" \
  --resume src/rpl_mjlab/assets/models/stepping_stones_columns/20261016_223716/model_74998.pt
OMP_NUM_THREADS=2 ./mjlab-env.sh run python -m rpl_mjlab.learning.train stones \
  --device cpu --num-envs 4 --iterations 1 --output "$out/cpu"
GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=2 ./mjlab-env.sh run torchrun --standalone --nproc-per-node=2 \
  -m rpl_mjlab.learning.train stairs --device cpu --num-envs 4 --iterations 1 --output "$out/two-rank"
```

Use the Holosoma reference environment from Phase 0 to capture the fixed-batch fixture. The resolved expert config comes from `scripts/capture_reference.py`. The target comparison uses the local UV environment. [Reference capture setup](BASELINE_VALIDATION.md#regenerate-reference-fixtures)

```bash
preset=artifacts/reference/g1_29dof_rpl_expert_stones.json
fixture=artifacts/reference/phase3/ppo-ma-fixture.pt
mkdir -p artifacts/reference/phase3
OMP_NUM_THREADS=2 python -B scripts/check_ppo_ma.py capture "$preset" "$fixture"
OMP_NUM_THREADS=2 ./mjlab-env.sh run python scripts/check_ppo_ma.py check "$preset" "$fixture"
```
