from __future__ import annotations

import datetime
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
from rlmesh.numpy import Model


class _Env(gym.Env[Any, Any]):
    def __init__(self, render_fps: int | None = 50) -> None:
        self.observation_space = gym.spaces.Box(0.0, 100.0, (1,), np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self.metadata = {} if render_fps is None else {"render_fps": render_fps}
        self._t = 0

    def reset(self, *, seed: Any = None, options: Any = None) -> tuple[Any, Any]:
        super().reset(seed=seed)
        self._t = 0
        return np.array([0.0], np.float32), {}

    def step(self, action: Any) -> tuple[Any, Any, Any, Any, Any]:
        self._t += 1
        return np.array([self._t], np.float32), 1.0, self._t >= 16, False, {}


class _Chunks(Model):
    native_chunk = 16

    def predict_chunk(self, observation: Any) -> Any:
        return np.zeros(16, np.int64)


def test_each_clock_takes_only_its_own_settings() -> None:
    assert repr(rlmesh.Clock.stepped()) == "Clock.stepped()"
    assert (
        repr(rlmesh.Clock.stepped(replan_every=8, latency=2))
        == "Clock.stepped(replan_every=8, latency=2)"
    )
    assert (
        repr(rlmesh.Clock.wall(replan_every="100ms"))
        == 'Clock.wall(replan_every="100ms")'
    )
    assert repr(rlmesh.Clock.stepped(latency=datetime.timedelta(milliseconds=40))) == (
        'Clock.stepped(latency="40ms")'
    )
    assert rlmesh.Clock.stepped().name == "stepped"
    assert rlmesh.Clock.wall().name == "wall"
    with pytest.raises(TypeError):
        rlmesh.Clock.wall(latency=2)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        rlmesh.Clock.stepped(8)  # type: ignore[misc]


def test_equal_clocks_compare_and_hash_equal() -> None:
    a = rlmesh.Clock.stepped(replan_every=8, latency=2)
    b = rlmesh.Clock.stepped(replan_every=8, latency=2)
    assert a == b
    assert hash(a) == hash(b)
    assert a != rlmesh.Clock.stepped(replan_every=8)
    assert rlmesh.Clock.stepped(replan_every="100ms") == rlmesh.Clock.stepped(
        replan_every=datetime.timedelta(seconds=0.1)
    )


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"replan_every": True}, TypeError, "got a bool"),
        ({"replan_every": 1.5}, TypeError, "got float"),
        ({"latency": -1}, ValueError, "latency must be between 0 and"),
        ({"latency": "2 ticks"}, ValueError, "is neither ticks nor a time"),
        (
            {"latency": datetime.timedelta(seconds=-1)},
            ValueError,
            "latency must be a time of at least 0",
        ),
    ],
)
def test_a_setting_that_is_neither_ticks_nor_a_time_is_refused(
    kwargs: dict[str, Any], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        rlmesh.Clock.stepped(**kwargs)


def test_a_run_reports_the_clock_it_followed() -> None:
    result = _Chunks().run(
        _Env(), clock=rlmesh.Clock.stepped(replan_every=8, latency=2)
    )
    assert result.clock is not None
    assert str(result.clock) == (
        "clock     stepped, 50 Hz ticks (env)\n"
        "replan    every 8 ticks (160 ms); model chunk 16; env chunk 1\n"
        "latency   2 ticks simulated (40 ms)\n"
        "late      never (the world waits)"
    )
    assert (result.clock.replan_every, result.clock.latency) == (8, 2)
    assert (result.clock.tick_hz, result.clock.model_chunk) == (50.0, 16)


def test_a_time_resolves_at_the_env_tick_rate() -> None:
    clock = rlmesh.Clock.stepped(replan_every="160ms", latency="40ms")
    result = _Chunks().run(_Env(), clock=clock)
    assert result.clock is not None
    assert (result.clock.replan_every, result.clock.latency) == (8, 2)


def test_a_time_is_refused_against_an_env_with_no_tick_rate() -> None:
    with pytest.raises(ValueError, match="the env declares no tick rate"):
        _Chunks().run(
            _Env(render_fps=None), clock=rlmesh.Clock.stepped(replan_every="100ms")
        )


def test_no_clock_is_a_stepped_run_at_the_model_cadence_with_no_latency() -> None:
    result = _Chunks().run(_Env(render_fps=None))
    assert result.clock is not None
    assert str(result.clock) == (
        "clock     stepped, ticks at no declared rate\n"
        "replan    every 1 tick; model chunk 16; env chunk 1\n"
        "latency   none (the model is charged no ticks)\n"
        "late      never (the world waits)"
    )


def test_the_schedule_rules_refuse_naming_both_numbers() -> None:
    with pytest.raises(ValueError, match="latency=9 ticks exceeds replan_every=8"):
        _Chunks().run(_Env(), clock=rlmesh.Clock.stepped(replan_every=8, latency=9))
    with pytest.raises(
        ValueError, match="replan_every=32 ticks exceeds the model's chunk of 16"
    ):
        _Chunks().run(_Env(), clock=rlmesh.Clock.stepped(replan_every=32))


def test_the_wall_clock_is_refused_naming_what_runs_it_today() -> None:
    with pytest.raises(ValueError, match=r"rlmesh\.realtime\.Controller, an opt-in"):
        _Chunks().run(_Env(), clock=rlmesh.Clock.wall(replan_every="100ms"))


def test_the_old_run_settings_are_gone() -> None:
    with pytest.raises(TypeError):
        _Chunks().run(_Env(), execution_horizon=2)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        _Chunks().run(_Env(), inference_delay=1)  # type: ignore[call-arg]
