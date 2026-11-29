# Baseline and G1 validation

## Phase 0 · UV and IsaacGym reference

The local UV environment resolved Python 3.13.1, MuJoCo 4.0.1, and PyTorch 2.14.0+cu130. It imported the editable MJLab checkout. MJLab's native flat G1 trainer ran for one iteration with 32 worlds on CPU and on the RTX 4090 Laptop GPU. Each run collected 768 steps and saved a checkpoint. [Setup](../README.md#local-setup) · [CPU run](../logs/rsl_rl/g1_velocity/2026-11-26_11-33-16) · [CUDA run](../logs/rsl_rl/g1_velocity/2026-11-26_11-35-25)

IsaacGym CPU passed all 70 released RPL parity tests. It also completed one iteration for each expert preset at eight worlds and one distillation iteration at 20 worlds. The distillation run loaded both policy bodies for all four teacher routes and reported losses for each route. The runs saved checkpoints and ONNX exports. [Released tests](https://github.com/amazon-far/RPL/tree/1ca0250ba3745381cfbfb2b72ebcf55e995076da/rpl_training/tests) · [Local reference runs](../artifacts/reference/isaacgym_cpu)

To check the native MJLab trainer from the port repository, run the following after setting up UV. For the CPU variant, append `--gpu-ids None`.

```bash
./mjlab-env.sh run train Mjlab-Velocity-Flat-Unitree-G1 \
  --env.scene.num-envs 32 --agent.max-iterations 1 --agent.logger tensorboard
```

## Phase 1 · G1 model and controller

The port retained 29 joints and 32 bodies in the released order. Matched body masses agreed within a relative tolerance of 1e-6. CPU and CUDA checks covered the nominal standing pose, joint gains, effort limits, armatures, action clipping, the released upper-body delay, and selective resets. The flat control fixture uses 200 Hz physics, 50 Hz control, and a 500-step timeout. Both simulators registered both feet in contact on step 3. The loco-manipulation training task uses the release's 501-step ceiling. [G1 model](../src/rpl_mjlab/robots/g1/model.py) · [Controller](../src/rpl_mjlab/robots/g1/joint_control.py) · [Flat trajectory comparison](SIMULATOR_BACKEND_DIFFERENCES.md#solver-and-ground-contact) · [Training timing](PHASE_5_VALIDATION.md#matched-closed-loop-comparison)

The built wheel passed all 303 asset manifest checks. The bundled sim2sim scene compiled with matching geometry, inertias, and actuator ranges. The flat control trace passed with the bundled assets on CPU and CUDA. [Asset inventory](../src/rpl_mjlab/assets/README.md) · [Checked-in controller fixture](../tests/fixtures/g1_joint_control.json)

Run these commands from `RPL-mjlab` for the target check. Replace `cpu` with `cuda:0` and use a different output name for CUDA.

```bash
./mjlab-env.sh run python -B scripts/check_g1_control.py mjlab --device cpu \
  --output artifacts/reference/g1_flat_mjlab_cpu.json
```

## Regenerate reference fixtures

Activate the pinned IsaacGym and Holosoma `hsgym` environment and run from `RPL-mjlab`. The capture writes the five release presets, asset and checkpoint hashes, and the joint-control fixture under `artifacts/reference/`. The trace captures the original G1 response for the same test actions. [Capture script](../scripts/capture_reference.py) · [Trace script](../scripts/check_g1_control.py)

```bash
rpl_ref=/absolute/path/to/pinned/RPL
export PYTHONPATH="$rpl_ref:$rpl_ref/thirdparty/holosoma/src/holosoma${PYTHONPATH:+:$PYTHONPATH}"
python -B scripts/capture_reference.py --rpl "$rpl_ref"
python -B scripts/check_g1_control.py isaacgym --device cpu \
  --output artifacts/reference/g1_flat_isaacgym_cpu.json
```

Use `--compare artifacts/reference/g1_flat_isaacgym_cpu.json` with the MJLab control check to report trajectory differences. The `artifacts/` and `logs/` directories hold local results from the documented runs.
