# Bundled RPL assets

The RPL-MJLab package ships these files. Resolve paths from `rpl_mjlab.assets.ASSET_ROOT` so editable and wheel installs use the same data.

| Local path | Pinned release source | Contents |
| --- | --- | --- |
| `robots/g1/` | Holosoma `91647eed1ba82db3b242cd1057035ab76b63c5c0` and RPL `1ca0250ba3745381cfbfb2b72ebcf55e995076da` | The training URDF and reference MJCF, the sim2sim arm IK URDF, and the meshes referenced by those models, the sim2sim scene, and the released depth configuration |
| `motions/g1/falcon_accad_all/` | RPL `rpl_training/data/motions/` | All 252 retargeted G1 motion clips from the release |
| `models/` | RPL `rpl_training/data/models/` | Four upstream teacher checkpoints with the released route and run directories (default distillation targets) |
| `checkpoints/mjlab/` | Trained in RPL-MJLab | Four full-run MJLab teacher checkpoints (`teacher/<route>/<run>/model_49999.pt`) and the distilled MJLab student (`student/<run>/model_19999.pt` and `.onnx`) |
| `sim2sim/` | RPL `rpl_sim2sim/assets/`, `rpl_sim2sim/config/`, and `rpl_sim2sim/models/` | The terrain scene, its included free-base MJCF, the camera and DDS configuration, and both upstream student ONNX exports (Holosoma export is the default sim2sim policy) |

The free-base sim2sim MJCF points at the bundled `../robots/g1/meshes` directory. Its upstream SHA-256 is `11cf3a25be76cd31c099fd667137a6e753dc8c98dace52c1c6eada45a8749a7f`. The YAML resolves the scene relative to its own directory. The other copied models, meshes, clips, and checkpoints retain their original bytes. From this directory, run `sha256sum -c --quiet SHA256SUMS` to verify the bundle. [Pinned RPL release](https://github.com/amazon-far/RPL/tree/1ca0250ba3745381cfbfb2b72ebcf55e995076da) · [Pinned Holosoma release](https://github.com/amazon-far/holosoma/tree/91647eed1ba82db3b242cd1057035ab76b63c5c0)

The Unitree G1 files carry the upstream BSD-3-Clause notice. The RPL release carries Apache-2.0 and the Amazon copyright notice. The motion files are FALCON's robot retargets distributed by RPL. Credit the Open Motion Project at ACCAD, The Ohio State University, for the underlying motion capture, and FALCON and RPL for the retargeted and converted clips. [Unitree notice](robots/g1/LICENSE.Unitree) · [Apache-2.0](../_vendor/holosoma/LICENSE) · [Amazon notice](../_vendor/holosoma/NOTICE) · [ACCAD motion data and attribution](https://accad.osu.edu/research/motion-lab/mocap-system-and-data) · [FALCON release](https://github.com/LeCAR-Lab/FALCON) · [Pinned RPL motion conversion](https://github.com/amazon-far/RPL/blob/1ca0250ba3745381cfbfb2b72ebcf55e995076da/scripts/convert_falcon_motion_pkl.py)
