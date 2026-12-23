"""The Gymnasium clients on every Gymnasium version we allow."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
import rlmesh.numpy
from gymnasium import spaces
from rlmesh.spaces import from_gymnasium_space

SPACES = {
    "discrete": spaces.Discrete(3),
    "discrete_start": spaces.Discrete(3, start=2),
    "multi_discrete": spaces.MultiDiscrete([3, 4]),
    "multi_binary": spaces.MultiBinary(3),
    "box": spaces.Box(0, 1, (2,), np.float32),
    "dict": spaces.Dict({"pick": spaces.Discrete(2)}),
    "tuple": spaces.Tuple((spaces.Discrete(2), spaces.Box(0, 1, (2,), np.float32))),
}


class Echo(gym.Env):  # type: ignore[misc]
    def __init__(self, space: Any) -> None:
        self.observation_space = self.action_space = space

    def reset(self, *, seed: Any = None, options: Any = None) -> Any:
        super().reset(seed=seed)
        return self.observation_space.sample(), {}

    def step(self, action: Any) -> Any:
        return self.observation_space.sample(), 0.0, False, False, {}


@pytest.mark.parametrize("name", sorted(SPACES))
def test_an_env_is_stepped_in_its_own_gymnasium_spaces(name: str) -> None:
    space: Any = SPACES[name]
    server = rlmesh.EnvServer(Echo(space), "127.0.0.1:0")
    server.start()
    try:
        with rlmesh.numpy.RemoteEnv(server.address) as remote:
            assert remote.action_space == space
            assert space.contains(remote.reset(seed=1)[0])
            assert space.contains(remote.step(space.sample())[0])
    finally:
        server.shutdown()


@pytest.mark.parametrize("name", sorted(SPACES))
def test_copies_are_stepped_as_one_gymnasium_vector_env(name: str) -> None:
    space: Any = SPACES[name]
    server = rlmesh.EnvServer([Echo(space), Echo(space)], "127.0.0.1:0")
    server.start()
    try:
        with rlmesh.numpy.RemoteVectorEnv(server.address) as remote:
            single: Any = remote.single_action_space
            batch: Any = remote.action_space
            assert single == space
            remote.reset(seed=1)
            rewards = remote.step(batch.sample())[1]
            assert list(rewards) == [0.0, 0.0]
    finally:
        server.shutdown()


@pytest.mark.parametrize("name", sorted(SPACES))
def test_a_spec_gives_back_the_gymnasium_space_it_was_read_from(name: str) -> None:
    assert from_gymnasium_space(SPACES[name]).spec.to_gym_space() == SPACES[name]
