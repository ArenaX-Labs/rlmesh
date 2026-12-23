"""A Python run follows the cadence Rust decides (see ``run::tests::cadence``)."""

from __future__ import annotations

import contextlib
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
from live_support import served_model
from rlmesh.numpy import Model


class _Env(gym.Env[Any, Any]):
    observation_space = gym.spaces.Box(0.0, 100.0, (1,), np.float32)
    action_space = gym.spaces.Discrete(2)

    def __init__(self) -> None:
        self._t = 0

    def reset(self, *, seed: Any = None, options: Any = None) -> tuple[Any, Any]:
        super().reset(seed=seed)
        self._t = 0
        return np.array([0.0], np.float32), {}

    def step(self, action: Any) -> tuple[Any, Any, Any, Any, Any]:
        self._t += 1
        return np.array([self._t], np.float32), 1.0, self._t >= 8, False, {}


class _Declares(Model):
    native_chunk = 8

    def __init__(self, execution_horizon: int | None) -> None:
        self._horizon = execution_horizon
        super().__init__()

    def load(self) -> None:
        self.execution_horizon = self._horizon

    def predict_chunk(self, observation: Any) -> Any:
        return np.zeros(8, np.int64)


@pytest.mark.parametrize(
    ("declared", "served", "clock", "expected"),
    [
        (4, False, rlmesh.Clock.stepped(replan_every=2), 2),
        (4, True, rlmesh.Clock.stepped(replan_every=2), 2),
        (4, False, None, 4),
        (4, True, None, 4),
        (None, False, None, 1),
        (None, True, None, 1),
    ],
    ids=[
        "clock sets it",
        "clock sets it over a served model",
        "clock follows a local model",
        "clock follows a served model",
        "nothing declared",
        "nothing declared, served",
    ],
)
def test_a_python_run_follows_the_cadence_rust_decides(
    declared: int | None, served: bool, clock: rlmesh.Clock | None, expected: int
) -> None:
    model = _Declares(declared)
    scope = served_model(model) if served else contextlib.nullcontext(None)
    with scope as address:
        policy = Model(address) if address is not None else model
        result = policy.run(_Env(), episodes=1, clock=clock)
    assert result.clock is not None
    assert result.clock.replan_every == expected


@pytest.mark.parametrize("served", [False, True], ids=["local", "served"])
def test_a_replan_every_beyond_the_models_chunk_is_refused_by_that_name(
    served: bool,
) -> None:
    model = _Declares(None)
    scope = served_model(model) if served else contextlib.nullcontext(None)
    with scope as address:
        policy = Model(address) if address is not None else model
        with pytest.raises(
            ValueError,
            match="replan_every=9 ticks exceeds the model's chunk of 8 actions: it "
            "cannot produce that many actions per predict; replan every 8 ticks or fewer",
        ):
            policy.run(_Env(), episodes=1, clock=rlmesh.Clock.stepped(replan_every=9))
