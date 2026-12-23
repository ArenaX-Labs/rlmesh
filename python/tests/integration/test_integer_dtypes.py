"""An integer space keeps the dtype that Gymnasium gives it, on both sides of a served env."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
import rlmesh.numpy
from gymnasium import spaces
from gymnasium.vector.utils import batch_space

SPACES = [
    spaces.MultiDiscrete([3, 4], dtype=np.int32),
    spaces.MultiDiscrete([[3, 4], [5, 6]], dtype=np.int32),
    spaces.MultiDiscrete([3, 4], dtype=np.int16, start=[-1, 2]),
    spaces.MultiDiscrete([3, 4], dtype=np.uint8),
    spaces.MultiDiscrete([3, 4]),
    spaces.Discrete(3, dtype=np.int32),
    spaces.Discrete(3, dtype=np.uint8, start=1),
    spaces.Discrete(3, dtype=np.int16, start=-1),
    spaces.Discrete(3, dtype=np.uint64),
    spaces.Discrete(3),
    spaces.MultiBinary(3),
]


class Echo(gym.Env[Any, Any]):
    def __init__(self, space: Any) -> None:
        self.observation_space = self.action_space = space
        self.seen: list[Any] = []

    def reset(self, **_: Any) -> tuple[Any, dict[str, Any]]:
        return self.observation_space.sample(), {}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        self.seen.append(action)
        return action, 0.0, False, False, {}


class Echoes(gym.vector.VectorEnv[Any, Any, Any]):
    num_envs = 2

    def __init__(self, space: Any) -> None:
        self.metadata = {"autoreset_mode": gym.vector.AutoresetMode.NEXT_STEP}
        self.single_observation_space = self.single_action_space = space
        self.observation_space = self.action_space = batch_space(space, 2)
        self.seen: list[Any] = []

    def reset(self, **_: Any) -> tuple[Any, dict[str, Any]]:
        return self.observation_space.sample(), {}

    def step(self, actions: Any) -> Any:
        self.seen.append(actions)
        done = np.zeros(2, bool)
        return actions, np.zeros(2), done, done, {}


@pytest.mark.parametrize("space", SPACES, ids=str)
@pytest.mark.parametrize("vector", [False, True], ids=["single", "vector"])
def test_actions_and_observations_keep_the_spaces_dtype(
    space: Any, vector: bool
) -> None:
    env: Any = Echoes(space) if vector else Echo(space)
    client = rlmesh.numpy.RemoteVectorEnv if vector else rlmesh.numpy.RemoteEnv
    server = rlmesh.EnvServer(env, "127.0.0.1:0")
    server.start()
    try:
        assert server.env_contract.action_space.dtype == str(space.dtype)
        with client(server.address) as remote:
            action = env.action_space.sample()
            first, _ = remote.reset(seed=0)
            second = remote.step(action)[0]
    finally:
        server.shutdown()
    for observation in (first, second):
        assert observation.dtype == space.dtype
    assert np.array_equal(second, action)
    assert np.array_equal(env.seen[0], action)
    if vector or not isinstance(space, spaces.Discrete):
        assert env.seen[0].dtype == space.dtype


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_a_framework_sends_an_int32_action(framework: str) -> None:
    module = pytest.importorskip(f"rlmesh.{framework}")
    pytest.importorskip(framework)
    env = Echo(SPACES[0])
    action = np.array([2, 3], np.int32)
    if framework == "torch":
        import torch

        sent: Any = torch.from_numpy(action)
    else:
        import jax.numpy as jnp

        sent = jnp.asarray(action)
    server = rlmesh.EnvServer(env, "127.0.0.1:0")
    server.start()
    try:
        with module.RemoteEnv(server.address) as remote:
            remote.reset(seed=0)
            remote.step(sent)
    finally:
        server.shutdown()
    assert env.seen[0].dtype == np.int32 and env.seen[0].tolist() == [2, 3]


def test_a_choice_is_of_an_integer_dtype_that_holds_it() -> None:
    with pytest.raises(ValueError, match="must be an integer type, got float32"):
        rlmesh.spaces.Discrete(3, dtype="float32")
    with pytest.raises(ValueError, match="value 299 does not fit dtype uint8"):
        rlmesh.spaces.Discrete(300, dtype="uint8")
