"""Validate both official student exports and compare port inference on captured observations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
from onnx import numpy_helper
import torch

from release_onnx import StudentOnnx
from rpl_mjlab.assets import ASSET_ROOT
from rpl_mjlab.learning.artifacts import DecoupledActorOnnx, export_policy
from rpl_mjlab.learning.distill_config import distillation_settings
from rpl_mjlab.learning.teachers import make_dagger_actor
from rpl_mjlab.robots.g1.config import G1, JOINT_NAMES

KEYS = ("lower_body", "upper_body")


def make_actors(settings):
    env = SimpleNamespace(
        observation_dims={"actor_state_obs": 575, "perception_obs": 5184, "command_lin_vel_obs": 2},
        history_length={"actor_state_obs": 5, "perception_obs": 2, "command_lin_vel_obs": 1},
        device="cpu",
    )
    return {
        key: make_dagger_actor(
            env, settings["module_dict"][f"actor_{key}"], width, settings[f"init_noise_std_{key}"]
        ).eval()
        for key, width in zip(KEYS, (15, 14), strict=True)
    }


def restore_official_actors(graph, settings):
    """Recover the released Holosoma inference tensors from its legacy export."""
    actors = make_actors(settings)
    tensors = {value.name: numpy_helper.to_array(value) for value in graph.initializer}
    decoder = {
        "/encoder/vision_proj/MatMul": "vision_proj.weight",
        "/encoder/obs_proj/MatMul": "obs_proj.weight",
    }
    for index in range(settings["module_dict"]["actor_lower_body"]["layer_config"]["num_blocks"]):
        block = f"transformer_blocks.{index}"
        decoder[f"/encoder/{block}/self_attention/MatMul"] = f"{block}.self_attention.in_proj_weight"
        for layer in (0, 3):
            decoder[f"/encoder/{block}/ffn/ffn.{layer}/MatMul"] = f"{block}.ffn.{layer}.weight"
    for node in graph.node:
        if node.name in decoder:
            key = f"actors.lower_body.actor_module.encoder.{decoder.pop(node.name)}"
            tensors[key] = tensors.pop(node.input[1]).T
    assert not decoder, f"Missing exported weights for {tuple(decoder)}"

    for key, actor in actors.items():
        state = actor.state_dict()
        # Gaussian standard deviations are absent from mean-only ONNX graphs.
        for name in state:
            if name != "std":
                state[name] = torch.from_numpy(tensors.pop(f"actors.{key}.{name}").copy())
        actor.load_state_dict(state, strict=True)
    assert not tensors, f"Unmapped inference tensors: {tuple(tensors)}"
    return actors


def compare(torch_actors, onnx_path, lower, upper, onnx_python):
    with StudentOnnx(onnx_path, onnx_python) as runtime, torch.no_grad():
        expected = DecoupledActorOnnx(torch_actors, KEYS)(
            torch.from_numpy(lower), torch.from_numpy(upper)
        ).numpy()
        actual = runtime(lower, upper)
    error = np.abs(actual - expected)
    # Bound the actual PD target error, including saturated observations.
    assert float(error.max()) * 0.25 < 2.5e-4
    saturated = np.max(np.abs(upper), axis=1) >= 100
    if (~saturated).any():
        np.testing.assert_allclose(actual[~saturated], expected[~saturated], atol=2e-5, rtol=2e-5)
    return {
        "max_abs_action_error": float(error.max()),
        "max_abs_joint_target_error_rad": float(error.max()) * 0.25,
        "max_abs_error_without_saturation": float(error[~saturated].max()) if (~saturated).any() else None,
        "saturated_frames": int(saturated.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--onnx-python", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Also check a port student and its sibling ONNX")
    parser.add_argument("--reexport", type=Path, help="Save the recovered official weights through the port exporter")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.reexport is not None and args.reexport.exists():
        parser.error("--reexport requires a new path")
    with np.load(args.observations) as capture:
        lower, upper = capture["lower"], capture["upper"]
    results = {}
    for name in ("holosoma", "original"):
        path = ASSET_ROOT / "sim2sim/models" / f"rpl_{name}_model_19999.onnx"
        model = onnx.load(path)
        onnx.checker.check_model(model)
        assert [value.name for value in model.graph.input] == [
            "actor_obs_lower_body", "actor_obs_upper_body",
        ]
        assert [value.name for value in model.graph.output] == ["action"]
        meta = {item.key: json.loads(item.value) for item in model.metadata_props}
        assert meta["dof_names"] == list(JOINT_NAMES) and meta["kp"] == G1["kp"] and meta["kd"] == G1["kd"]
        with StudentOnnx(path, args.onnx_python) as runtime:
            actions = runtime(lower, upper)
        assert actions.shape == (len(lower), 29) and np.isfinite(actions).all()
        result = {"frames": len(lower), "max_abs_action": float(np.abs(actions).max())}
        if name == "holosoma":
            settings = distillation_settings()["algo"]
            actor_modules = ("actor_lower_body", "actor_upper_body")
            for module, width in zip(actor_modules, (15, 14), strict=True):
                resolved = {**settings["module_dict"][module], "output_dim": [width]}
                assert resolved == meta["experiment_config"]["algo"]["config"]["module_dict"][module]
            actors = restore_official_actors(model.graph, settings)
            result["onnx_vs_port_torch"] = compare(actors, path, lower, upper, args.onnx_python)
            if args.reexport is not None:
                args.reexport.parent.mkdir(parents=True, exist_ok=True)
                export_policy(
                    args.reexport, actors, KEYS, dict(zip(KEYS, (5761, 575), strict=True)), "cpu",
                    {key: meta[key] for key in ("experiment_config", "iteration")},
                    policy="dagger_ma", opset=14, command_ranges=meta["command_ranges"],
                )
                with StudentOnnx(args.reexport, args.onnx_python) as runtime:
                    reexported = runtime(lower, upper)
                np.testing.assert_allclose(reexported, actions, atol=2e-5, rtol=2e-5)
                result["reexport_max_abs_error"] = float(np.abs(reexported - actions).max())
        else:
            # The FALCON graph has different weights and a dynamic batch axis.
            # Verify it with a second interpreter on the same captured frames.
            from onnx.reference import ReferenceEvaluator

            evaluator = ReferenceEvaluator(model)
            ref = evaluator.run(None, {"actor_obs_lower_body": lower[:4], "actor_obs_upper_body": upper[:4]})[0]
            np.testing.assert_allclose(actions[:4], ref, atol=2e-5, rtol=2e-5)
            result["interpreter_max_abs_error_first_four"] = float(np.abs(actions[:4] - ref).max())
        results[name] = result
    if args.checkpoint:
        data = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        actors = make_actors(data["experiment_config"]["algo"]["config"])
        for key, actor in actors.items():
            actor.load_state_dict(data["actor_model_state_dict"][key])
        errors = compare(actors, args.checkpoint.with_suffix(".onnx"), lower, upper, args.onnx_python)
        results["new_port_export"] = {"frames": len(lower), **errors}
    print(json.dumps(results, indent=2))
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
