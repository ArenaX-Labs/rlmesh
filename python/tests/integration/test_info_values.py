"""What an env puts into ``info`` reaches a binding as it reaches a run's hooks and a RemoteEnv."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from typing import Any, ClassVar, cast

import gymnasium as gym
import numpy as np
import pytest
import rlmesh

#: What an env may report, and whether its one element is true.
VALUES: dict[str, tuple[Any, bool | None]] = {
    "bool": (False, False),
    "bool_": (np.bool_(False), False),
    "bool_ true": (np.bool_(True), True),
    "int64": (np.int64(0), False),
    "float32": (np.float32(0.0), False),
    "float64": (np.float64(0.5), True),
    "uint64": (np.uint64(2**63 + 1), True),
    "0-d": (np.array(False), False),
    "one element": (np.array([False]), False),
    "one element true": (np.array([[True]]), True),
    "one object": (np.array([False], dtype=object), False),
    "several": (np.array([True, True]), None),
    "several floats": (np.ones((2, 2), np.float32), None),
    "none": (np.zeros((0,), np.float32), None),
    "text": ("False", None),
    "nothing": (None, None),
    "bytes": (b"x", None),
    "list": ([np.bool_(False), 1], None),
    "nested": ({"in": np.bool_(False), "v": np.arange(2)}, None),
}


class Reports(gym.Env[Any, Any]):
    observation_space = action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)

    def __init__(self, value: object) -> None:
        self.info = {"touched": value, "is_success": value}
        self.steps = 0

    def reset(self, **_: object) -> tuple[Any, dict[str, Any]]:
        self.steps = 0
        return np.zeros(1, np.float32), dict(self.info)

    def step(self, action: object) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        self.steps += 1
        done = self.steps >= 2
        return np.zeros(1, np.float32), 0.0, done, False, dict(self.info)


class Draws(Reports):
    metadata: ClassVar[dict[str, Any]] = {"render_modes": ["rgb_array"]}
    render_mode = "rgb_array"

    def render(self) -> Any:
        return np.full((4, 4, 3), self.steps, np.uint8)


class Keeps(rlmesh.RunHooks):
    info: Mapping[str, Any]
    result: rlmesh.RunResult

    def on_step(self, event: rlmesh.StepEvent) -> None:
        self.info = event.info

    def on_run_end(self, result: rlmesh.RunResult) -> None:
        self.result = result


def _shown(value: Any) -> Any:
    """``value`` with the type of every part, to compare what two paths give."""
    if isinstance(value, Mapping):
        parts = cast("Mapping[str, Any]", value)
        return {key: _shown(part) for key, part in parts.items()}
    if isinstance(value, (list, tuple)):
        return type(value), [_shown(part) for part in cast("list[Any]", value)]
    if isinstance(value, (np.ndarray, np.generic)):
        return type(value), value.dtype, value.shape, value.tolist()
    return type(value), value


def _own(info: Mapping[str, Any]) -> Any:
    return _shown({key: info[key] for key in ("touched", "is_success")})


def _model(flavour: str) -> tuple[Any, Any]:
    if flavour == "neutral":
        return rlmesh.Model(lambda observation: observation), rlmesh.RemoteEnv
    if flavour in ("torch", "jax"):
        pytest.importorskip(flavour)
    module = importlib.import_module(f"rlmesh.{flavour}")
    return module.Model(lambda observation: observation), module.RemoteEnv


@pytest.mark.parametrize("name", VALUES)
@pytest.mark.parametrize("flavour", ["neutral", "numpy", "torch", "jax"])
def test_a_binding_gives_the_info_of_a_run_and_of_a_remote_env(
    flavour: str, name: str
) -> None:
    value, truth = VALUES[name]
    model, remote_env = _model(flavour)
    run = Keeps()
    of_a_run = model.run(Reports(value), episodes=1, hooks=run).episodes[0].success
    assert of_a_run is truth

    with rlmesh.EnvServer(Reports(value), "127.0.0.1:0") as server:
        server.start()
        remote = remote_env(server.address)
        reset = _own(remote.reset()[1])
        observation, *_, info = remote.step(remote.action_space.sample())
        stepped = _own(info)
        remote.close()
        assert (observation is not None, reset) == (True, stepped)
        for env in (Reports(value), server.address):
            hooks = Keeps()
            with model.bind(env, hooks=hooks) as binding:
                assert _own(binding.reset()[1]) == reset
                binding.step()
                info = binding.step()[4]
            assert _own(info) == stepped
            assert _own(hooks.info) == _own(run.info)
            assert hooks.result.episodes[0].success is truth
            assert hooks.result.success_rate == (None if truth is None else truth)
            if truth is not None:
                assert bool(info["touched"]) is truth
        (routed,) = model.run_routes([server.address], episodes=1)
        assert routed.episodes[0].success is truth


@pytest.mark.parametrize(
    "of", [np.bool_, np.int64, np.float32, lambda flag: np.array([flag])]
)
def test_each_lane_of_a_vector_env_has_its_own_success(
    of: Callable[[bool], Any],
) -> None:
    lanes = [lambda flag=flag: Reports(of(flag)) for flag in (False, True)]
    model, _ = _model("numpy")
    result = model.run(gym.vector.SyncVectorEnv(lanes), episodes=2)
    assert sorted(cast("Any", e.success) for e in result.episodes) == [False, True]


def test_a_binding_renders_the_frame_of_a_served_env_as_a_remote_env_does() -> None:
    model, remote_env = _model("numpy")
    with rlmesh.EnvServer(Draws(None), "127.0.0.1:0") as server:
        server.start()
        remote = remote_env(server.address)
        remote.reset()
        frame = remote.render()
        remote.close()
        with model.bind(server.address) as binding:
            binding.reset()
            assert _shown(binding.render()) == _shown(frame)


def test_a_tensor_is_as_true_as_its_one_element() -> None:
    def tensor(value: object, dtype: str) -> rlmesh.Tensor:
        array = np.asarray(value, dtype)
        return rlmesh.Tensor(array.tobytes(), array.shape, dtype)

    for dtype in ("bool", "int32", "uint64", "float16", "float32"):
        for shape in ((), (1,), (1, 1)):
            assert not tensor(np.zeros(shape), dtype)
            assert tensor(np.ones(shape), dtype)
    for several in ([True, True], []):
        with pytest.raises(ValueError, match="neither true nor false"):
            bool(tensor(several, "bool"))


def test_a_binding_renders_an_env_object_between_its_steps() -> None:
    env = Draws(None)
    with rlmesh.Model(lambda observation: observation).bind(env) as binding:
        binding.reset()
        binding.step()
        assert cast("Any", binding.render()).tolist() == env.render().tolist()


@pytest.mark.parametrize("of", [bool, np.bool_, lambda flag: np.array([flag])])
@pytest.mark.parametrize(
    "where", ["on_step", "transform_observation", "transform_action", "reset"]
)
def test_the_last_step_the_env_played_decides_an_episode_a_hook_ends(
    where: str, of: Callable[[bool], Any]
) -> None:
    class Endless(Reports):
        def step(self, action: object) -> tuple[Any, float, bool, bool, dict[str, Any]]:
            observation, reward, _, _, _ = super().step(action)
            flag = of(self.steps == 3)
            return observation, reward, False, False, {"is_success": flag}

    class Ends(Keeps):
        def on_step(self, event: rlmesh.StepEvent) -> None:
            if where == "on_step" and event.step == 2:
                raise rlmesh.EndEpisode("enough")

        def transform_observation(
            self, observation: Any, *, episode: int, step: int
        ) -> Any:
            if (where, step) in (("transform_observation", 3), ("reset", 0)):
                raise rlmesh.EndEpisode("enough")
            return observation

        def transform_action(self, action: Any, *, episode: int, step: int) -> Any:
            if (where, step) == ("transform_action", 3):
                raise rlmesh.EndEpisode("enough")
            return action

    model, _ = _model("numpy")
    ran = model.run(Endless(None), episodes=2, hooks=Ends()).episodes
    hooks = Ends()
    with model.bind(Endless(None), hooks=hooks) as binding:
        for _ in range(2):
            binding.reset()
            while not binding.done:
                binding.step()
    played = (0, None) if where == "reset" else (3, True)
    for episodes in (ran, hooks.result.episodes):
        assert [(e.steps, e.success) for e in episodes] == [played] * 2
