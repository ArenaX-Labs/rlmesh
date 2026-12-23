from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from gymnasium.vector import AutoresetMode


def _make_numpy_vector_env(*, action_kind: str, num_envs: int) -> Any:
    from rlmesh._client._remote_vector_env import RemoteVectorEnvBase
    from rlmesh.numpy import RemoteVectorEnv

    env: Any = RemoteVectorEnv.__new__(RemoteVectorEnv)
    action_space = SimpleNamespace(kind=action_kind)
    env._env_contract = SimpleNamespace(action_space=action_space, num_envs=num_envs)
    assert isinstance(env, RemoteVectorEnvBase)
    return env


def test_encode_actions_encodes_numpy_batch_once() -> None:
    from rlmesh._rlmesh import Tensor

    env = _make_numpy_vector_env(action_kind="box", num_envs=3)
    actions = np.zeros((3, 4), dtype=np.float32)

    encoded = env._encode_actions(actions)

    assert isinstance(encoded, Tensor)
    assert encoded.shape == [3, 4]


def test_encode_actions_turns_scalar_lanes_into_python_scalars() -> None:
    env = _make_numpy_vector_env(action_kind="discrete", num_envs=3)

    assert env._encode_actions(np.array([2, 0, 1])) == [2, 0, 1]


def test_encode_actions_encodes_object_array_lanes_one_by_one() -> None:
    from rlmesh._rlmesh import Tensor

    env = _make_numpy_vector_env(action_kind="box", num_envs=3)
    actions = np.empty(3, dtype=object)
    for lane in range(3):
        actions[lane] = np.full(4, lane, np.float32)

    encoded = env._encode_actions(actions)

    assert isinstance(encoded, list)
    assert [item.shape for item in encoded if isinstance(item, Tensor)] == [[4]] * 3


def test_encode_actions_passes_through_dict_action_space() -> None:
    env = _make_numpy_vector_env(action_kind="dict", num_envs=2)
    actions = {"move": np.zeros((2, 4), dtype=np.float32)}

    assert env._encode_actions(actions) is actions


def test_encode_actions_passes_through_list_batch() -> None:
    env = _make_numpy_vector_env(action_kind="discrete", num_envs=2)
    actions = [0, 1]

    assert env._encode_actions(actions) is actions


def test_encode_actions_passes_through_on_count_mismatch() -> None:
    env = _make_numpy_vector_env(action_kind="box", num_envs=3)
    actions = np.zeros((2, 4), dtype=np.float32)

    assert env._encode_actions(actions) is actions


@pytest.mark.parametrize(
    ("given", "as_enum", "expected"),
    [
        pytest.param("NextStep", False, "NEXT_STEP", id="restores-enum-from-string"),
        pytest.param("SAME_STEP", True, "SAME_STEP", id="idempotent-on-enum"),
    ],
)
def test_normalize_autoreset_mode_restores_enum(
    given: str, as_enum: bool, expected: str
) -> None:
    from rlmesh._client._remote_vector_env import _normalize_autoreset_mode

    mode = AutoresetMode[given] if as_enum else given
    normalized = _normalize_autoreset_mode({"autoreset_mode": mode})

    assert normalized["autoreset_mode"] is AutoresetMode[expected]


@pytest.mark.parametrize(
    "metadata",
    [
        pytest.param({"render_fps": 30}, id="other-keys"),
        pytest.param({"autoreset_mode": "bogus"}, id="unknown-string"),
    ],
)
def test_normalize_autoreset_mode_leaves_unknown_string(
    metadata: dict[str, object],
) -> None:
    from rlmesh._client._remote_vector_env import _normalize_autoreset_mode

    assert _normalize_autoreset_mode(metadata) == metadata


class _FakeNativeClient:
    def __init__(self, *, num_envs: int = 2) -> None:
        self._num_envs = num_envs
        self.closed = False

    def address(self) -> str:
        return "127.0.0.1:5555/env"

    def handshake(self) -> Any:
        return SimpleNamespace(num_envs=self._num_envs)

    def env_id(self) -> str:
        return "env-id"

    def close(self) -> None:
        self.closed = True


def test_accessors_read_state_cached_at_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rlmesh._client import _remote_base
    from rlmesh._native import RemoteVectorEnv

    fake = _FakeNativeClient(num_envs=3)
    monkeypatch.setattr(_remote_base, "load_native", lambda _: lambda *_, **__: fake)
    env = RemoteVectorEnv("127.0.0.1:5555/env")
    fake.env_id = None  # type: ignore[method-assign]
    assert env.env_id == "env-id"
    assert env.num_envs == 3


def test_client_timeouts_pass_through_to_native(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rlmesh._client import _remote_base
    from rlmesh._native import RemoteVectorEnv

    captured: dict[str, Any] = {}

    def client(address: str, **options: Any) -> Any:
        captured.update(options, address=address)
        return _FakeNativeClient(num_envs=3)

    monkeypatch.setattr(
        _remote_base, "load_native", lambda name: {"PyVectorEnvClient": client}[name]
    )
    RemoteVectorEnv(
        "127.0.0.1:5555/env", connect_timeout_seconds=1.5, request_timeout_seconds=2.5
    )
    assert captured == {
        "address": "127.0.0.1:5555/env",
        "connect_timeout_seconds": 1.5,
        "request_timeout_seconds": 2.5,
    }
