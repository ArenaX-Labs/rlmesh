from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
import rlmesh
import rlmesh.spaces
from rlmesh.numpy import _numpy_bridge as bridge


def test_dict_obs_fuses_keys_to_leading_batch_axis() -> None:
    lanes = [
        {"img": np.full((2, 2), i, np.float32), "state": np.arange(4) + i}
        for i in range(3)
    ]
    fused = cast(Any, bridge.tree_stack(lanes))
    assert fused["img"].shape == (3, 2, 2)
    assert fused["state"].shape == (3, 4)
    assert (fused["img"][1] == 1).all()


def test_bare_array_obs_fuses() -> None:
    fused = cast(Any, bridge.tree_stack([np.arange(3) + i for i in range(4)]))
    assert fused.shape == (4, 3)


def test_batched_action_splits_back_per_lane() -> None:
    action = np.stack([np.arange(5) + 10 * i for i in range(3)])
    parts = cast(Any, bridge.tree_unstack(action, 3))
    assert len(parts) == 3
    assert parts[2].tolist() == [20, 21, 22, 23, 24]


def test_chunk_splits_batch_axis_only_keeping_horizon() -> None:
    chunk = np.zeros((3, 4, 5))
    chunk[1] = 7
    parts = cast(Any, bridge.tree_unstack(chunk, 3))
    assert [p.shape for p in parts] == [(4, 5), (4, 5), (4, 5)]
    assert (parts[1] == 7).all()


def test_dict_action_round_trips_structurally() -> None:
    action = {
        "move": np.stack([np.ones(2) * i for i in range(3)]),
        "grip": np.array([0, 1, 0]),
    }
    parts = cast(Any, bridge.tree_unstack(action, 3))
    assert len(parts) == 3
    assert parts[2]["move"].tolist() == [2, 2]
    assert parts[1]["grip"] == 1


def test_text_leaf_falls_back_to_per_lane_list() -> None:
    fused = cast(Any, bridge.tree_stack([{"instr": "go"}, {"instr": "stop"}]))
    assert fused["instr"] == ["go", "stop"]


def test_a_text_leaf_returns_as_its_per_lane_list() -> None:
    assert bridge.tree_unstack(["re:go", "re:stop"], 2) == ["re:go", "re:stop"]
    parts = cast(Any, bridge.tree_unstack({"say": ["a", "b"], "move": np.eye(2)}, 2))
    assert parts[1]["say"] == "b"
    assert parts[1]["move"].tolist() == [0, 1]
    with pytest.raises(ValueError, match="into 3 lanes"):
        bridge.tree_unstack(["a", "b"], 3)
    chunks = [["a0", "a1"], ["b0", "b1"]]
    assert bridge.tree_unstack(chunks, 2, chunks=True) == chunks
    text = rlmesh.spaces.Text(4).spec
    pair = rlmesh.spaces.Tuple([text, text]).spec
    fields = cast(Any, bridge.tree_unstack(tuple(chunks), 2, space=pair))
    assert fields == [("a0", "b0"), ("a1", "b1")]


def test_unstack_rejects_wrong_leading_axis() -> None:
    with pytest.raises(ValueError, match="leading batch axis 3"):
        bridge.tree_unstack(np.zeros((2, 5)), 3)


@pytest.mark.parametrize(
    ("lanes", "match"),
    [
        pytest.param(
            [{"x": np.zeros(2)}, {"x": np.zeros(3)}], "ragged", id="ragged-leaf"
        ),
        pytest.param(
            [{"x": None}, {"x": None}], "None observation leaf", id="none-leaf"
        ),
        pytest.param(
            [{"x": np.zeros(2)}, {"y": np.zeros(2)}],
            "ragged keys across 2 lanes",
            id="ragged-keys",
        ),
        pytest.param(
            [[np.zeros(2), np.zeros(2)], [np.zeros(2)]],
            "ragged container lengths across 2 lanes",
            id="ragged-container-lengths",
        ),
    ],
)
def test_unstackable_lanes_raise_a_curated_error(lanes: list[Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        bridge.tree_stack(lanes)


def test_identity_bridge_unstack_requires_per_lane_list() -> None:
    from rlmesh._value_conversion import identity_bridge

    assert identity_bridge.tree_unstack(["a0", "a1"], 2) == ["a0", "a1"]
    with pytest.raises(ValueError, match="cannot split a batched action leaf"):
        identity_bridge.tree_unstack({"move": [0, 1]}, 2)
    with pytest.raises(ValueError, match="cannot split a batched action leaf"):
        identity_bridge.tree_unstack(["a0", "a1", "a2"], 2)
