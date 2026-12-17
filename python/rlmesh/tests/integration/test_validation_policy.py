"""A served env's observations are checked against its space under the validation policy."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, cast

import numpy as np
import pytest

POLICY_ENV_VAR = "RLMESH_VALIDATION_POLICY"
WARNING_KEY = "rlmesh.conformance.warning"
ABOVE_HIGH = {
    "kind": "observation",
    "path": "$",
    "detail": "$: Box value at element 1 out of bounds: above high bound",
}

IN_BOUNDS, LEAVE_BOUNDS, NOT_A_NUMBER = 0, 1, 2


class DriftingEnv:
    """Element 1 of the observation leaves the bounds, or is NaN, on request."""

    def __init__(self, dtype: str, high: float, outside: float) -> None:
        from rlmesh import spaces

        self.observation_space = spaces.Box(0, high, shape=(4,), dtype=dtype)
        self.action_space = spaces.Discrete(3)
        self.dtype = dtype
        self.outside = outside

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[Any, dict[str, object]]:
        _ = seed, options
        return np.zeros(4, dtype=self.dtype), {}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, object]]:
        observation = np.zeros(4, dtype=self.dtype)
        if action == LEAVE_BOUNDS:
            observation[1] = self.outside
        elif action == NOT_A_NUMBER:
            observation[1] = np.nan
        return observation, 0.0, False, False, {}

    def close(self) -> None:
        return None


def narrow_uint8() -> DriftingEnv:
    return DriftingEnv("uint8", high=200, outside=250)


def unit_float32() -> DriftingEnv:
    return DriftingEnv("float32", high=1.0, outside=2.5)


@contextmanager
def served(env: object) -> Iterator[str]:
    import rlmesh

    try:
        server = rlmesh.EnvServer(cast("Any", env), host="127.0.0.1", port=0)
    except ConnectionError as exc:
        if "Operation not permitted" in str(exc):
            pytest.skip("local tcp bind is not permitted in this environment")
        raise
    server.start()
    try:
        yield server.address
    finally:
        server.shutdown()


@pytest.mark.parametrize("make_env", [narrow_uint8, unit_float32])
def test_warn_delivers_an_out_of_bounds_observation_and_reports_it_once(
    make_env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rlmesh.numpy import RemoteEnv

    monkeypatch.delenv(POLICY_ENV_VAR, raising=False)
    env = make_env()
    with served(env) as address:
        remote = RemoteEnv(address)
        _, reset_info = remote.reset(seed=0)
        _, _, _, _, inside_info = remote.step(IN_BOUNDS)
        observation, _, _, _, first_info = remote.step(LEAVE_BOUNDS)
        _, _, _, _, second_info = remote.step(LEAVE_BOUNDS)
        remote.close()

    assert WARNING_KEY not in reset_info
    assert WARNING_KEY not in inside_info
    np.testing.assert_array_equal(observation, [0, env.outside, 0, 0])
    assert first_info[WARNING_KEY] == [ABOVE_HIGH]
    assert WARNING_KEY not in second_info


@pytest.mark.parametrize("make_env", [narrow_uint8, unit_float32])
def test_strict_rejects_an_out_of_bounds_observation(
    make_env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rlmesh
    from rlmesh.numpy import RemoteEnv

    monkeypatch.setenv(POLICY_ENV_VAR, "strict")
    with served(make_env()) as address:
        remote = RemoteEnv(address)
        remote.reset(seed=0)
        remote.step(IN_BOUNDS)
        with pytest.raises(rlmesh.EnvironmentException) as raised:
            remote.step(LEAVE_BOUNDS)

    assert str(raised.value) == f"[INTERNAL] {ABOVE_HIGH['detail']}"


@pytest.mark.parametrize("make_env", [narrow_uint8, unit_float32])
def test_off_delivers_an_out_of_bounds_observation_without_a_warning(
    make_env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rlmesh.numpy import RemoteEnv

    monkeypatch.setenv(POLICY_ENV_VAR, "off")
    env = make_env()
    with served(env) as address:
        remote = RemoteEnv(address)
        remote.reset(seed=0)
        observation, _, _, _, info = remote.step(LEAVE_BOUNDS)
        remote.close()

    np.testing.assert_array_equal(observation, [0, env.outside, 0, 0])
    assert WARNING_KEY not in info


@pytest.mark.parametrize("policy", ["warn", "strict", "off"])
def test_a_nan_observation_is_rejected_under_every_policy(
    policy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rlmesh
    from rlmesh.numpy import RemoteEnv

    monkeypatch.setenv(POLICY_ENV_VAR, policy)
    with served(unit_float32()) as address:
        remote = RemoteEnv(address)
        remote.reset(seed=0)
        with pytest.raises(rlmesh.EnvironmentException) as raised:
            remote.step(NOT_A_NUMBER)

    assert (
        str(raised.value)
        == "[INTERNAL] step failed: ValueError: $: Box value at element 1 is NaN"
    )


def test_an_observation_that_cannot_leave_its_bounds_is_delivered_unchecked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rlmesh.numpy import RemoteEnv

    monkeypatch.setenv(POLICY_ENV_VAR, "strict")
    env = DriftingEnv("uint8", high=255, outside=255)
    with served(env) as address:
        remote = RemoteEnv(address)
        remote.reset(seed=0)
        observation, _, _, _, info = remote.step(LEAVE_BOUNDS)
        remote.close()

    np.testing.assert_array_equal(observation, [0, 255, 0, 0])
    assert WARNING_KEY not in info


def test_each_lane_reports_its_own_warning_beside_the_endpoint_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rlmesh.numpy import RemoteVectorEnv

    monkeypatch.delenv(POLICY_ENV_VAR, raising=False)
    with served([narrow_uint8(), narrow_uint8()]) as address:
        remote = RemoteVectorEnv(address)
        remote.reset(seed=0)
        _, _, _, _, first_info = remote.step([LEAVE_BOUNDS, IN_BOUNDS])
        _, _, _, _, second_info = remote.step([LEAVE_BOUNDS, LEAVE_BOUNDS])
        remote.close()

    assert first_info[WARNING_KEY] == [ABOVE_HIGH]
    assert first_info["final_info"][0][WARNING_KEY] == [ABOVE_HIGH]
    assert WARNING_KEY not in first_info["final_info"][1]
    assert WARNING_KEY not in second_info
    assert WARNING_KEY not in second_info["final_info"][0]
    assert second_info["final_info"][1][WARNING_KEY] == [ABOVE_HIGH]
