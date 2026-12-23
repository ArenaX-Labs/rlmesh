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


def flavors() -> list[Any]:
    def torch_array(array: Any) -> Any:
        import torch

        return torch.from_numpy(array.copy())

    def jax_array(array: Any) -> Any:
        import jax.numpy as jnp

        return jnp.asarray(array)

    makers = {"numpy": np.asarray, "torch": torch_array, "jax": jax_array}
    return [
        pytest.param("rlmesh", np.asarray, id="neutral"),
        *(
            pytest.param(f"rlmesh.{name}", make, id=name)
            for name, make in makers.items()
        ),
    ]


FLAVOR = pytest.mark.parametrize(("module", "array"), flavors())


@FLAVOR
@pytest.mark.parametrize("given", ["int64", "int32", "uint8", "bool"])
@pytest.mark.parametrize("space", SPACES, ids=str)
def test_an_answer_of_any_integer_dtype_is_taken(
    module: str, array: Any, given: str, space: Any
) -> None:
    flavor = pytest.importorskip(module)
    answer = np.ones(space.shape, given)
    if not space.contains(answer.astype(space.dtype)):
        pytest.skip("1 is no member of it")
    env = Echo(space)
    flavor.Model(lambda _: array(answer)).run(env, episodes=1, max_episode_steps=1)
    server = rlmesh.EnvServer(env, "127.0.0.1:0")
    server.start()
    try:
        with flavor.RemoteEnv(server.address) as remote:
            remote.reset(seed=0)
            remote.step(array(answer))
    finally:
        server.shutdown()
    assert [np.array_equal(seen, answer) for seen in env.seen] == [True, True]


@FLAVOR
def test_a_number_the_dtype_does_not_hold_is_refused_and_never_wraps(
    module: str, array: Any
) -> None:
    flavor = pytest.importorskip(module)
    text = "300 does not fit the space's uint8, which holds 0 to 255"
    for space, answer in (
        (spaces.MultiDiscrete([3, 4], dtype=np.uint8), np.array([1, 300], np.int32)),
        (spaces.Discrete(3, dtype=np.uint8), np.array(300, np.int32)),
    ):
        env = Echo(space)
        with pytest.raises(ValueError, match=text):
            model = flavor.Model(lambda _, answer=answer: array(answer))
            model.run(env, episodes=1, max_episode_steps=1)
        server = rlmesh.EnvServer([env, Echo(space)], "127.0.0.1:0")
        server.start()
        try:
            with flavor.RemoteVectorEnv(server.address) as remote:
                remote.reset(seed=0)
                with pytest.raises(ValueError, match=text):
                    remote.step(array(np.stack([answer, answer])))
        finally:
            server.shutdown()
        assert env.seen == []


def test_an_env_may_return_any_integer_dtype_for_its_space() -> None:
    space = spaces.MultiDiscrete([3, 4], dtype=np.int16)
    env = Echo(space)
    env.reset = lambda **_: (np.array([2, 3]), {})  # type: ignore[method-assign]
    server = rlmesh.EnvServer(env, "127.0.0.1:0")
    server.start()
    try:
        with rlmesh.numpy.RemoteEnv(server.address) as remote:
            first = remote.reset(seed=0)[0]
    finally:
        server.shutdown()
    assert first.dtype == np.int16 and first.tolist() == [2, 3]
