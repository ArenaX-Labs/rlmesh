from __future__ import annotations

import time
from collections import namedtuple
from collections.abc import Callable
from enum import Enum, IntEnum
from typing import Any, TypeVar, cast

import pytest
import rlmesh


class _Pose:
    def __repr__(self) -> str:
        return "Pose([0, 0, 0], [1, 0, 0, 0])"

    def __str__(self) -> str:
        return "Pose([0, 0, 0], [1, 0, 0, 0])"


class _Color(Enum):
    RED = "red"


class _Count(IntEnum):
    ONE = 1


class _Opaque(Enum):
    X = _Pose()


_Point = namedtuple("_Point", ["x", "y"])

_ACCEPTED: dict[str, Any] = {
    "none": None,
    "flag": True,
    "big": 2**53 + 1,
    "lr": 2.0,
    "name": "cartpole",
    "blob": b"\x00\x01\xff",
    "nested": {"a": [1, "b", {"c": False}]},
}


@pytest.mark.parametrize(
    ("info", "expected"),
    [
        pytest.param(_ACCEPTED, _ACCEPTED, id="accepted-shapes-unchanged"),
        pytest.param({"t": (1, 2, (3,))}, {"t": [1, 2, [3]]}, id="tuples-become-lists"),
        pytest.param(
            {"p": _Point(1, 2)}, {"p": {"x": 1, "y": 2}}, id="namedtuple-via-asdict"
        ),
        pytest.param(
            {"c": _Color.RED, "n": _Count.ONE, "o": _Opaque.X},
            {"c": "red", "n": 1, "o": "X"},
            id="enums-like-the-codec",
        ),
    ],
)
def test_each_shape_sanitizes_like_the_codec(
    info: dict[str, Any], expected: dict[str, Any]
) -> None:
    assert rlmesh.sanitize_metadata(info) == expected


def test_numpy_wrappers_unwrap_via_tolist_and_item() -> None:
    np = pytest.importorskip("numpy")
    out = rlmesh.sanitize_metadata(
        {
            "scalar": np.float32(1.5),
            "count": np.int64(7),
            "arr": np.arange(3, dtype=np.int32),
        }
    )
    assert out == {"scalar": 1.5, "count": 7, "arr": [0, 1, 2]}
    assert type(out["scalar"]) is float
    assert type(out["count"]) is int


def test_rich_leaf_becomes_str_and_non_str_keys_are_stringified() -> None:
    info = cast("dict[str, Any]", {"pose": _Pose(), 5: "five"})
    out = rlmesh.sanitize_metadata(info)
    assert out == {"pose": "Pose([0, 0, 0], [1, 0, 0, 0])", "5": "five"}


def test_reference_cycle_raises_naming_the_key_path() -> None:
    info: dict[str, Any] = {}
    info["outer"] = {"inner": info}
    with pytest.raises(ValueError, match=r"outer\.inner"):
        rlmesh.sanitize_metadata(info)


def test_non_mapping_input_raises_type_error() -> None:
    with pytest.raises(TypeError, match="mapping"):
        rlmesh.sanitize_metadata([("a", 1)])  # type: ignore[arg-type]


class _RichInfoEnv:
    def __init__(self) -> None:
        self.observation_space = rlmesh.spaces.Discrete(2)
        self.action_space = rlmesh.spaces.Discrete(2)

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[int, dict[str, Any]]:
        raw: dict[Any, Any] = {
            "pose": _Pose(),
            "big": 2**53 + 1,
            "blob": b"\x00\xff",
            "nested": {"t": (1, 2)},
            5: "five",
        }
        return 0, rlmesh.sanitize_metadata(raw)

    def step(self, action: object) -> tuple[int, float, bool, bool, dict[str, Any]]:
        return 0, 1.0, True, False, {}

    def close(self) -> None:
        return None


RemoteT = TypeVar("RemoteT")


def _connect_with_retry(factory: Callable[[str], RemoteT], address: str) -> RemoteT:
    deadline = time.monotonic() + 3.0
    last_error: BaseException | None = None
    while time.monotonic() < deadline:
        try:
            return factory(address)
        except Exception as exc:
            last_error = exc
            time.sleep(0.05)
    raise AssertionError(f"failed to connect to {address}") from last_error


def test_sanitized_info_survives_a_served_reset() -> None:
    try:
        server = rlmesh.EnvServer(_RichInfoEnv(), ":0/env")
    except ConnectionError as exc:
        if "Operation not permitted" in str(exc):
            pytest.skip("local tcp bind is not permitted in this environment")
        raise
    server.start()
    try:
        remote = _connect_with_retry(rlmesh.RemoteEnv, server.address)
        try:
            _obs, info = remote.reset(seed=1)
            assert info["pose"] == "Pose([0, 0, 0], [1, 0, 0, 0])"
            assert info["big"] == 2**53 + 1
            assert info["blob"] == b"\x00\xff"
            assert info["nested"] == {"t": [1, 2]}
            assert info["5"] == "five"
        finally:
            remote.close()
    finally:
        server.shutdown()


def _int32_tensor(values: list[int], shape: list[int]) -> rlmesh.Tensor:
    import struct

    return rlmesh.Tensor(struct.pack(f"<{len(values)}i", *values), shape, "int32")


def test_a_tensor_becomes_the_nested_list_of_its_elements() -> None:
    info = {
        "grid": _int32_tensor([1, 2, 3, 4, 5, 6], [2, 3]),
        "scalar": _int32_tensor([7], []),
        "flags": rlmesh.Tensor(b"\x01\x00", [2], "bool"),
    }
    assert rlmesh.sanitize_metadata(info) == {
        "grid": [[1, 2, 3], [4, 5, 6]],
        "scalar": 7,
        "flags": [True, False],
    }


class _TensorInfoEnv(_RichInfoEnv):
    def reset(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[int, dict[str, Any]]:
        return 0, {"grid": _int32_tensor([1, 2, 3, 4], [2, 2])}


def test_the_metadata_codec_carries_a_tensor_as_an_array() -> None:
    np = pytest.importorskip("numpy")
    try:
        server = rlmesh.EnvServer(_TensorInfoEnv(), ":0/env")
    except ConnectionError as exc:
        if "Operation not permitted" in str(exc):
            pytest.skip("local tcp bind is not permitted in this environment")
        raise
    server.start()
    try:
        remote = _connect_with_retry(rlmesh.RemoteEnv, server.address)
        try:
            _obs, info = remote.reset(seed=1)
            assert np.asarray(info["grid"]).dtype == np.int32
            assert np.asarray(info["grid"]).tolist() == [[1, 2], [3, 4]]
        finally:
            remote.close()
    finally:
        server.shutdown()
