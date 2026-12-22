"""A Box of shape ``()`` is what Gymnasium makes of it, on every side of a run."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
import rlmesh.numpy
from rlmesh import adapters as adapt

DTYPES = ["float32", "float64", "uint8", "int64"]


class Valve(gym.Env[Any, Any]):
    def __init__(self, dtype: str = "float32") -> None:
        self.level = gym.spaces.Box(0, 9, (), np.dtype(dtype))  # type: ignore[arg-type]
        self.observation_space = gym.spaces.Dict({"level": self.level})
        self.action_space = gym.spaces.Box(0, 9, (), np.dtype(dtype))  # type: ignore[arg-type]
        self.seen: list[Any] = []

    def observe(self) -> dict[str, Any]:
        return {"level": np.asarray(len(self.seen) + 3, self.level.dtype)}

    def reset(self, **_: Any) -> tuple[Any, dict[str, Any]]:
        self.seen.clear()
        return self.observe(), {}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        self.seen.append(action)
        return self.observe(), 0.0, len(self.seen) == 2, False, {}


def is_number(value: Any, expected: float, dtype: str) -> bool:
    return (np.shape(value), str(value.dtype), value) == ((), dtype, expected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("copies", [1, 3])
def test_the_model_and_the_env_get_numbers_with_a_dtype(
    dtype: str, copies: int
) -> None:
    seen: list[Any] = []

    class Echo(rlmesh.numpy.Model):
        def predict(self, observation: Any) -> Any:
            seen.append(observation["level"])
            return observation["level"]

    envs = [Valve(dtype) for _ in range(copies)]
    server = rlmesh.EnvServer(envs, "127.0.0.1:0")
    server.start()
    try:
        Echo().run(server.address, episodes=copies)
    finally:
        server.shutdown()
    assert sorted(seen) == sorted([3, 4] * copies)
    assert all(is_number(value, value, dtype) for value in seen)
    for env in envs:
        first, second = env.seen
        assert is_number(first, 3, dtype) and is_number(second, 4, dtype)


@pytest.mark.parametrize("action", [2, 2.0, [2], np.float32(2), np.array([2.0])])
def test_a_client_steps_with_a_number_in_any_form(action: Any) -> None:
    env = Valve()
    server = rlmesh.EnvServer(env, "127.0.0.1:0")
    server.start()
    try:
        with rlmesh.RemoteEnv(server.address) as remote:
            level = remote.reset(seed=0)[0]["level"]
            assert (level.shape, level.dtype) == ([], "float32")
            remote.step(action)
    finally:
        server.shutdown()
    assert is_number(env.seen[0], 2, "float32")


def test_a_batch_of_numbers_has_one_axis() -> None:
    envs = [Valve() for _ in range(3)]
    server = rlmesh.EnvServer(envs, "127.0.0.1:0")
    server.start()
    try:
        with rlmesh.numpy.RemoteVectorEnv(server.address) as remote:
            assert remote.reset(seed=0)[0]["level"].tolist() == [3, 3, 3]
            remote.step(np.array([1, 2, 3], np.float32))
    finally:
        server.shutdown()
    assert [env.seen[0] for env in envs] == [1, 2, 3]


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_space_is_gymnasiums(dtype: str) -> None:
    space = rlmesh.spaces.from_gymnasium_space(Valve(dtype).level)
    assert rlmesh.spaces.to_gymnasium_space(space) == Valve(dtype).level
    assert space.contains(5) and space.contains(space.sample())
    assert not space.contains(10) and not space.contains([5])
    with pytest.raises(ValueError, match=r"shape\[0\] must be > 0"):
        rlmesh.spaces.Box(0, 1, shape=(0, 3))


def test_an_adapter_reads_and_commands_a_number_as_a_width_of_one() -> None:
    env = adapt.tag(
        Valve(),
        adapt.EnvTags(
            observation={"level": adapt.StateTag("x/level")},
            action=adapt.Action(adapt.Actuator("x/valve", dim=1)),
        ),
    )
    spec = adapt.ModelSpec(
        input={"level": adapt.State("x/level")},
        output=adapt.Action(adapt.Actuator("x/valve", dim=1)),
    )
    model = rlmesh.numpy.Model(lambda observation: observation["level"] + 1, spec=spec)
    model.run(env, episodes=1)
    assert [float(action) for action in env.unwrapped.seen] == [4, 5]


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_a_framework_gets_an_array_without_axes(framework: str) -> None:
    pytest.importorskip(framework)
    module = pytest.importorskip(f"rlmesh.{framework}")
    shapes: list[tuple[int, ...]] = []

    def predict(observation: Any) -> Any:
        shapes.append(tuple(observation["level"].shape))
        return observation["level"]

    env = Valve()
    module.Model(predict).run(env, episodes=1)
    assert shapes == [(), ()] and [float(action) for action in env.seen] == [3, 4]
