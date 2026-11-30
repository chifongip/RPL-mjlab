# Mid-terrain stopping (`--mid-terrain-stop`)

The released RPL training presets do not include mid-terrain stopping:
- `resampling_time_range` is `(10.0, 10.0)` s ([locomotion_command.py](../src/rpl_mjlab/tasks/locomotion_command.py)) and `episode_length_s` is `10.0` s ([g1_model.json](../src/rpl_mjlab/robots/g1/g1_model.json)), while `motion_end` terminates episodes at `10.0 - motion.start` (mean `5.0 s`, [motion.py](../src/rpl_mjlab/tasks/motion.py)). Commands therefore never resample before an episode ends.
- Every reset spawns on the flat `2.0 m × 2.0 m` center platform ([simplified_control.py](../src/rpl_mjlab/tasks/simplified_control.py)), so stance commands (`command_stand = 0`) only occur on flat ground.

## Opt-in training mode

Passing `--mid-terrain-stop` to `rpl_mjlab.learning.train` or `rpl_mjlab.learning.distill` enables a minimal, opt-in departure from the released preset while leaving default runs bit-for-bit unchanged:

| Setting | Released default | `--mid-terrain-stop` |
| --- | --- | --- |
| `episode_length_s` | `10.0` s (`501` steps) | `10.0` s (`501` steps, unchanged) |
| Upper-body ACCAD clip | Ends episode at `10.0 - start` (`motion_end`) | Continuous triangle-wave loop (`loop_motion=True`), no early `motion_end` truncation |
| Command resampling | Synchronized every `10.0` s | Per-env uniform `(4.0, 6.0)` s (`200–300` steps) |
| Plain upright stance (`cmd[:, 5:9] == 0`) | ~0% (always negative height delta) | `50%` of stance commands (`plain_stance_prob = 0.5`), matching `R2`/`=` in `sim2sim` |
| Terrain curriculum | Fixed `2.5 m` / final-command check | Uses accumulated `expected_walk_distance` and `mid_terrain_stop_steps` |
| `HandForces` resample cadence | Every `10.0` s | Preserved at `10.0` s (`500` steps) |
| Rewards & spawn region | Released defaults | Unchanged in v1 |

At typical walking speeds (`0.6 m/s`), the first resample at `4–6 s` occurs `2.4–3.6 m` from tile center — right inside the robot's own `8 m` tile obstacle (`[1.0, 4.0] m`) — followed by a `4–6 s` stop-and-hold (and ~50% of episodes hit a second resample at `8–10 s` to practice resuming).

## Training commands

Train the three PPO-MA teachers from scratch with `--mid-terrain-stop` (using the released world counts and 50,000 iterations):

```bash
./mjlab-env.sh run torchrun --standalone --nproc-per-node=4 \
  -m rpl_mjlab.learning.train stones --device cuda --mid-terrain-stop \
  --output logs/teachers/stones_stop

./mjlab-env.sh run torchrun --standalone --nproc-per-node=4 \
  -m rpl_mjlab.learning.train stairs --device cuda --mid-terrain-stop \
  --output logs/teachers/stairs_stop

./mjlab-env.sh run python -m rpl_mjlab.learning.train slopes --device cuda:0 --mid-terrain-stop \
  --output logs/teachers/slopes_stop
```

Then distill the dual-depth student from scratch with `--mid-terrain-stop` using the trained teachers:

```bash
./mjlab-env.sh run torchrun --standalone --nproc-per-node=4 \
  -m rpl_mjlab.learning.distill --device cuda --mid-terrain-stop \
  --teacher stepping_stones_columns=<stones_stop_ckpt.pt> \
  --teacher slopes=<slopes_stop_ckpt.pt> \
  --teacher stairs_up=<stairs_stop_ckpt.pt> \
  --teacher stairs_down=<stairs_stop_ckpt.pt> \
  --output logs/students/distill_stop
```

## Playback and evaluation

Play any teacher with a scripted `walk -> mid-terrain stop -> resume` schedule:

```bash
./mjlab-env.sh run python -m rpl_mjlab.learning.play stairs <ckpt.pt> \
  --route stairs_up --level 2 --forward-mps 0.6 --stop-schedule 4.0,3.0,3.0
```

Run the self-test and multi-terrain benchmark:

```bash
./mjlab-env.sh run python -B scripts/check_mid_terrain_stop.py --self-test --device cpu
./mjlab-env.sh run python -B scripts/check_mid_terrain_stop.py --policy teacher --device cuda:0 --worlds 40
./mjlab-env.sh run python -B scripts/check_mid_terrain_stop.py --policy holosoma --device cuda:0 --worlds 40
```

## Baseline benchmark and validation

Scripted `4.0 s walk (0.6 m/s) -> 3.0 s stop -> 3.0 s resume` benchmark on the bundled released teachers (`--worlds 40 --levels 2 4`, `cuda:0`):

| Route | Worlds | Reached obstacle | Falls (walk / stop / resume) | Stop hold success | 2-feet contact | Mean settle | Mean hold drift |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `stepping_stones_columns` | 14 | 14 | `0 / 3 / 3` | 78.6% | 53.8% | 0.97 s | 0.277 m |
| `slopes` | 6 | 6 | `0 / 0 / 0` | 100.0% | 100.0% | 0.49 s | 0.036 m |
| `stairs_up` | 10 | 10 | `0 / 0 / 0` | 100.0% | 75.0% | 0.68 s | 0.393 m |
| `stairs_down` | 10 | 10 | `0 / 0 / 0` | 100.0% | 90.8% | 1.00 s | 0.060 m |

Validation checks passed:
- Release parity (default mode untouched): `scripts/check_locomotion_commands.py`, `scripts/check_accad_motion.py`, `scripts/check_rpl_rewards.py`, `scripts/check_simplified_terrain.py` (CUDA), and `pytest tests/sim2sim` (15/15).
- Mid-terrain stop self-test (`scripts/check_mid_terrain_stop.py --self-test`): passed on both `cpu` and `cuda:0`.
- Bounded 2-iteration CUDA smoke runs with `--mid-terrain-stop`: `stones` (fresh and `--resume` from bundled teacher with `--algo.config.load-optimizer False`), `stairs`, `slopes`, and `distill` (finite updates, `"mid_terrain_stop": true` in `config.json`, valid `.pt` and `.onnx` exports).
- Headless playback smoke with `rpl_mjlab.learning.play --stop-schedule 1.0,1.0,1.0`: passed with 0 early terminations.
