"""Policy-side checks (need holosoma_inference + onnxruntime): ONNX contract and history layout."""

from __future__ import annotations

from collections import deque

import numpy as np
import pytest

pytest.importorskip("holosoma_inference")
ort = pytest.importorskip("onnxruntime")

from holosoma_inference.policies.dual_mode import _select_policy_class  # noqa: E402

from rpl_mjlab.sim2sim.inference_presets import MODELS_DIR, g1_29dof_rpl_depth, rpl_depth_observation  # noqa: E402
from rpl_mjlab.sim2sim.policy import RplDepthPolicy  # noqa: E402


def _group_dim(group: str) -> int:
    obs = rpl_depth_observation
    frame = sum(obs.obs_dims[t] for t in obs.obs_dict[group])
    return frame * obs.history_length_dict[group]


@pytest.mark.parametrize("model", sorted(MODELS_DIR.glob("*.onnx")), ids=lambda p: p.name)
def test_shipped_students_match_the_observation_layout(model) -> None:
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    shapes = {i.name: i.shape[-1] for i in session.get_inputs()}
    lower = _group_dim("actor_obs") + _group_dim("perception_obs") + _group_dim("command_lin_vel_obs")
    assert shapes == {"actor_obs_lower_body": lower, "actor_obs_upper_body": _group_dim("actor_obs")}
    assert (lower, _group_dim("actor_obs")) == (5761, 575)
    (out,) = session.get_outputs()
    assert out.shape[-1] == 29
    feed = {name: np.zeros((1, dim), dtype=np.float32) for name, dim in shapes.items()}
    assert np.isfinite(session.run(None, feed)[0]).all()


def test_depth_shape_matches_the_sim_block() -> None:
    cam = g1_29dof_rpl_depth.camera
    assert (cam.num_cameras, cam.props.resized_height, cam.props.resized_width) == (2, 27, 48)
    assert rpl_depth_observation.obs_dims["cam_depth"] == 2 * 27 * 48


def test_inference_selects_the_packaged_rpl_policy() -> None:
    assert _select_policy_class(g1_29dof_rpl_depth) is RplDepthPolicy


def _bare_policy(history: dict[str, int], intervals: dict[str, int]) -> RplDepthPolicy:
    policy = object.__new__(RplDepthPolicy)
    policy.obs_terms_sorted = {group: ["b", "a"] if group == "g" else ["x"] for group in history}
    policy.history_length_dict = history
    policy.obs_intervals = intervals
    policy.obs_interval_counter = 0
    policy.group_history = {group: deque(maxlen=n) for group, n in history.items()}
    return policy


def test_history_is_time_major_with_zero_padding() -> None:
    policy = _bare_policy({"g": 3}, {"g": 1})
    outs = []
    for t in range(1, 4):
        outs.append(policy._update_obs_history({"g": {"a": np.full((1, 1), 10 * t), "b": np.full((1, 2), t)}})["g"])
    # terms in obs_terms_sorted order (b, a), frames oldest first, zeros before the first push
    np.testing.assert_array_equal(outs[0], [[0, 0, 0, 0, 0, 0, 1, 1, 10]])
    np.testing.assert_array_equal(outs[2], [[1, 1, 10, 2, 2, 20, 3, 3, 30]])


def test_interval_holds_frames_between_pushes() -> None:
    policy = _bare_policy({"d": 2}, {"d": 5})
    seen = [policy._update_obs_history({"d": {"x": np.full((1, 1), t)}})["d"].ravel().tolist() for t in range(11)]
    assert seen[0] == [0, 0] and seen[4] == [0, 0]
    assert seen[5] == [0, 5] and seen[9] == [0, 5]
    assert seen[10] == [5, 10]
