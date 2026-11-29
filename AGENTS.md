# RPL-MJLab

This repository ports Unitree G1 RPL training from IsaacGym to MJLab. Start with the [README](README.md) for setup and workflows and the [migration plan](MIGRATION_PLAN.md) for scope, status, and pinned revisions.

## Migration rules

- Follow the pinned RPL and Holosoma code and presets when they differ from the paper. Compare changes in training behavior with the release and record [paper discrepancies](docs/PAPER_SOURCE_DIFFERENCES.md).
- Preserve the approved Simplified terrain and [documented simulator differences](docs/SIMULATOR_BACKEND_DIFFERENCES.md). If a new departure from the release is unavoidable, document it and pause for approval.
- Keep port changes and runtime assets in this repository. Use the separate UV environments managed by `./mjlab-env.sh` for training and `./sim2sim-env.sh` for playback. [Local setup](README.md#local-setup)

## Validation and commits

- Use the relevant checks in `scripts/` and run bounded smoke tests for training changes. Run full training only on explicit request. [Validation index](README.md#validation-and-references)
- Test a trained student's ONNX end to end with the migrated sim2sim simulator and policy. [Procedure](docs/STUDENT_TRAIN_AND_SIM2SIM.md#run-sim2sim)
- Record completed stages and validation in the migration docs. Make one Conventional Commit per completed stage.
