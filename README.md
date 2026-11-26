# RPL-MJLab

This repository ports the released Unitree G1 RPL training workflow from IsaacGym to local MJLab. Phases 0–2 are complete. The port has a UV environment, bundled release assets, and a validated RPL environment with the **Simplified** terrain profile. Phase 3 adds PPO-MA training and checkpoint parity. [Progress and remaining stages](MIGRATION_PLAN.md)

## Local setup

Place the pinned `mjlab` checkout beside `RPL-mjlab`. The wrapper uses the local MJLab lockfile and creates `RPL-mjlab/.venv`. The pinned `RPL` checkout and its Holosoma submodule are used for reference runs. [Pinned revisions](MIGRATION_PLAN.md#pinned-references)

Run from `RPL-mjlab`.

```bash
./mjlab-env.sh sync cu130
./mjlab-env.sh install
./mjlab-env.sh run python -B scripts/check_simplified_terrain.py --device cuda:0 --num-envs 22
```

The wrapper also supports `sync cu126` and `sync cpu`. Use `--device cpu` for the CPU test. Run `./mjlab-env.sh run list-envs --keyword RPL` to list the registered control-validation tasks. Full RPL task rollouts use `RplEnv` with `make_loco_manip_cfg`. [Control tasks](src/rpl_mjlab/tasks/simplified_control.py) · [RPL task factory](src/rpl_mjlab/tasks/loco_manip.py) · [Phase 2 checks](docs/PHASE_2_VALIDATION.md)

## Documentation

| Document | Contents |
| --- | --- |
| [Migration plan](MIGRATION_PLAN.md) | Completed stages, pinned revisions, and acceptance criteria for Phases 3–5. |
| [Baseline validation](docs/BASELINE_VALIDATION.md) | UV smoke runs, IsaacGym references, and G1 model and controller checks. |
| [Phase 2 validation](docs/PHASE_2_VALIDATION.md) | Task parity results, reproducible checks, and the PPO-MA adapter contract. |
| [Simulator differences](docs/SIMULATOR_BACKEND_DIFFERENCES.md) | Active terrain, velocity limits, contact, friction, and force mapping. |
| [Paper and source differences](docs/PAPER_SOURCE_DIFFERENCES.md) | Released behaviors that govern the port. |
| [Archived rough-terrain experiments](docs/ROUGH_TERRAIN_EXPERIMENTS.md) | Earlier collider prototypes and capacity measurements. |

## Package layout

| Path | Responsibility |
| --- | --- |
| [`src/rpl_mjlab/assets`](src/rpl_mjlab/assets/README.md) | Packaged G1 models, motions, teacher checkpoints, and sim2sim assets. |
| [`src/rpl_mjlab/robots/g1`](src/rpl_mjlab/robots/g1) | G1 model construction and released joint control. |
| [`src/rpl_mjlab/tasks`](src/rpl_mjlab/tasks) | Task configuration, environment lifecycle, observations, commands, and rewards. |
| [`src/rpl_mjlab/terrains`](src/rpl_mjlab/terrains) | Simplified terrain geometry, height sampling, and terrain rays. |
| [`src/rpl_mjlab/_vendor`](src/rpl_mjlab/_vendor) | Pinned sampling and reward code with provenance and licenses. |
| [`scripts`](scripts) and [`tests/fixtures`](tests/fixtures) | CPU and GPU checks and the checked-in joint-control fixture. |
