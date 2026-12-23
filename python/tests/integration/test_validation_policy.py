from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
import rlmesh.numpy

KEY = "rlmesh.conformance.warning"


class Env(gym.Env):  # type: ignore[misc]
    observation_space = gym.spaces.Box(-1, 1, (2,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (1,), np.float32)
    observed = 0.0

    def reset(self, *, seed: Any = None, options: Any = None) -> Any:
        return np.zeros(2, np.float32), {}

    def step(self, action: Any) -> Any:
        return np.full(2, self.observed, np.float32), 0.0, False, False, {}


class Vector(gym.vector.VectorEnv):  # type: ignore[misc]
    num_envs = 2
    single_observation_space = Env.observation_space
    single_action_space = Env.action_space
    observation_space = gym.vector.utils.batch_space(single_observation_space, 2)
    action_space = gym.vector.utils.batch_space(single_action_space, 2)
    observed = 0.0

    def reset(self, *, seed: Any = None, options: Any = None) -> Any:
        return np.zeros((2, 2), np.float32), {}

    def step(self, actions: Any) -> Any:
        no = np.zeros(2, bool)
        return np.full((2, 2), self.observed, np.float32), np.zeros(2), no, no, {}


def _steps(make: str, action: float, observed: float) -> list[list[str]]:
    """The kinds warned of by two equal steps of a fresh server."""
    copies: list[Any] = (
        [Vector()]
        if make == "vector"
        else [Env() for _ in range(1 + (make == "lanes"))]
    )
    for copy in copies:
        copy.observed = observed
    server = rlmesh.EnvServer(copies if make == "lanes" else copies[0], "127.0.0.1:0")
    server.start()
    many = make != "one"
    client = rlmesh.numpy.RemoteVectorEnv if many else rlmesh.numpy.RemoteEnv
    actions = np.full((2, 1) if many else (1,), action, np.float32)
    try:
        with client(server.address) as remote:
            remote.reset(seed=0)
            infos = [remote.step(actions)[4] for _ in range(2)]
    finally:
        server.shutdown()
    return [[warning["kind"] for warning in info.get(KEY, [])] for info in infos]


@pytest.mark.parametrize("policy", ["warn", "strict", "off"])
@pytest.mark.parametrize("make", ["one", "lanes", "vector"])
def test_a_python_env_follows_the_validation_policy(
    monkeypatch: pytest.MonkeyPatch, make: str, policy: str
) -> None:
    monkeypatch.setenv("RLMESH_VALIDATION_POLICY", policy)
    lanes = 2 if make == "lanes" else 1
    assert _steps(make, 1.0, 1.0) == [[], []]
    for kind, action, observed in (("action", 5.0, 0.0), ("observation", 0.0, 5.0)):
        if policy == "strict":
            with pytest.raises(rlmesh.EnvironmentException, match="above high bound"):
                _steps(make, action, observed)
        else:
            told = [kind] * lanes if policy == "warn" else []
            assert _steps(make, action, observed) == [told, []]
    with pytest.raises(ValueError, match=r"doesn't fit .* is NaN"):
        _steps(make, 0.0, float("nan"))
