"""Which actions a late chunk plays on the stepped clock."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
from live_support import served_model
from rlmesh.numpy import Model


class _Env(gym.Env[Any, Any]):
    """16 ticks; keeps the action it was given on each."""

    def __init__(self) -> None:
        self.observation_space = gym.spaces.Box(0.0, 100.0, (1,), np.float32)
        self.action_space = gym.spaces.Box(0.0, 100.0, (1,), np.float32)
        self.resets = 0
        self.played: list[int] = []

    def reset(self, *, seed: Any = None, options: Any = None) -> tuple[Any, Any]:
        self.resets += 1
        self.played = []
        return np.zeros(1, np.float32), {}

    def step(self, action: Any) -> tuple[Any, Any, Any, Any, Any]:
        self.played.append(int(action[0]))
        tick = len(self.played)
        return np.array([tick], np.float32), 0.0, tick >= 16, False, {}


class _Undeclared(Model):
    """Each action is the tick it is meant for."""

    spec = rlmesh.NO_ADAPTER
    length = 12

    def predict_chunk(self, observation: Any) -> Any:
        ticks = observation[0] + np.arange(self.length)
        return ticks.astype(np.float32).reshape(-1, 1)


class _Chunks(_Undeclared):
    native_chunk = 12


class _Single(Model):
    spec = rlmesh.NO_ADAPTER

    def predict(self, observation: Any) -> Any:
        return observation


@contextlib.contextmanager
def _reached(model: Any, served: bool) -> Iterator[Any]:
    if not served:
        yield model
        return
    with served_model(model) as address:
        yield rlmesh.Model(address)


@pytest.mark.parametrize("served", [False, True])
@pytest.mark.parametrize("model", [_Chunks, _Undeclared])
@pytest.mark.parametrize("latency", [0, 1, 4])
def test_every_tick_plays_the_action_meant_for_it(
    served: bool, model: type[Model], latency: int
) -> None:
    env = _Env()
    with _reached(model(), served) as reached:
        reached.run(env, clock=rlmesh.Clock.stepped(replan_every=8, latency=latency))
    assert env.played == list(range(16))


@pytest.mark.parametrize("served", [False, True])
def test_a_model_that_returns_one_action_at_a_time_plays_it_late(served: bool) -> None:
    env = _Env()
    with _reached(_Single(), served) as reached:
        reached.run(env, clock=rlmesh.Clock.stepped(latency=1))
    assert env.played == [0, *range(15)]


@pytest.mark.parametrize("served", [False, True])
def test_a_chunk_too_short_for_the_latency_is_refused_before_the_first_reset(
    served: bool,
) -> None:
    env = _Env()
    with (
        _reached(_Chunks(), served) as reached,
        pytest.raises(ValueError, match=r"use replan_every=9$") as refused,
    ):
        reached.run(env, clock=rlmesh.Clock.stepped(replan_every=10, latency=3))
    assert str(refused.value).startswith(
        "replan_every=10 and latency=3 ticks need 13 actions per predict and the model's "
        "chunk is 12"
    )
    assert env.resets == 0


@pytest.mark.filterwarnings("ignore:the model returned")
@pytest.mark.parametrize("served", [False, True])
def test_a_chunk_of_undeclared_length_that_is_too_short_replans_early(
    served: bool,
) -> None:
    env = _Env()
    with _reached(_Undeclared(), served) as reached:
        reached.run(env, clock=rlmesh.Clock.stepped(replan_every=10, latency=3))
    assert env.played == list(range(16))


@pytest.mark.filterwarnings("ignore:the model returned")
@pytest.mark.parametrize("served", [False, True])
@pytest.mark.parametrize(
    ("replan_every", "latency"),
    [(8, 0), (8, 1), (8, 3), (4, 3), (4, 1), (2, 1), (5, 5)],
)
def test_a_model_whose_chunks_shrink_towards_the_end_plays_every_tick(
    served: bool, replan_every: int, latency: int
) -> None:
    class Rest(_Undeclared):
        """Plans the rest of the 16 ticks, at least 2 actions and at most 12."""

        def predict_chunk(self, observation: Any) -> Any:
            left = int(np.clip(16 - observation[0], 2, 12))
            return super().predict_chunk(observation)[:left]

    env = _Env()
    clock = rlmesh.Clock.stepped(replan_every=replan_every, latency=latency)
    with _reached(Rest(), served) as reached:
        result = reached.run(env, episodes=2, clock=clock)
    assert [episode.steps for episode in result.episodes] == [16, 16]
    assert env.played == list(range(16))


@pytest.mark.filterwarnings("ignore:the model returned")
@pytest.mark.parametrize("served", [False, True])
def test_a_chunk_no_longer_than_the_latency_is_refused_with_the_reason(
    served: bool,
) -> None:
    class Short(_Undeclared):
        length = 3

    env = _Env()
    with (
        _reached(Short(), served) as reached,
        pytest.raises(ValueError, match=r"returned 3 actions, and at latency=3 ticks"),
    ):
        reached.run(env, clock=rlmesh.Clock.stepped(replan_every=8, latency=3))
    assert env.played == [0, 1, 2]


@pytest.mark.parametrize("served", [False, True])
def test_the_refusal_names_a_replan_every_the_env_takes(served: bool) -> None:
    class Ahead(_Env):
        metadata: ClassVar[dict[str, Any]] = {rlmesh.ENV_CHUNK_KEY: 8}

        def plan(self, actions: Any) -> None: ...

    env = Ahead()
    with (
        _reached(_Chunks(), served) as reached,
        pytest.raises(ValueError, match=r"use replan_every=8$"),
    ):
        reached.run(env, clock=rlmesh.Clock.stepped(replan_every=16, latency=2))
    assert env.resets == 0


@pytest.mark.parametrize(
    ("model", "words"),
    [
        (_Chunks, "elapsed actions dropped"),
        (_Undeclared, "elapsed actions dropped (a lone action plays late)"),
        (_Single, "elapsed actions dropped (a lone action plays late)"),
    ],
)
def test_the_clock_line_names_the_rule_a_late_chunk_follows(
    model: type[Model], words: str
) -> None:
    result = model().run(_Env(), clock=rlmesh.Clock.stepped(replan_every=1, latency=1))
    assert f"latency   1 tick simulated, {words}\n" in str(result.clock)
