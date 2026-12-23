"""The names an author would give their own attributes are free on a model."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest
import rlmesh
from rlmesh.numpy import Model

_USUAL = """
_action _actions _agent _backend _batch _batches _batch_size _buffer _cache _calls _camera
_checkpoint _chunk _client _concurrency _config _count _device _dtype _encoder _engine _env
_episode _episodes _generator _handler _hidden _history _horizon _index _inner _input
_instruction _language _loaded _lock _logger _loop _model _module _name _net _network _obs
_observation _options _output _params _pipeline _plan _policy _pool _predict _processor
_prompt _queue _random _ready _rng _running _seed _served _server _session _source _spec _state
_stats _step _steps _target _task _thread _tokenizer _transform _wrapped _wrapper _weights
_worker
""".split()


class _Env:
    observation_space = rlmesh.spaces.Box(0, 1, (1,), "float32")
    action_space = rlmesh.spaces.Discrete(100)

    def __init__(self) -> None:
        self.actions: list[int] = []

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        self.actions.clear()
        return np.zeros(1, np.float32), {}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        self.actions.append(int(action))
        return np.zeros(1, np.float32), 0.0, len(self.actions) == 4, False, {}

    def close(self) -> None:
        return None


class _SetsTheUsualNames(Model):
    value: object

    def _set(self) -> None:
        for name in _USUAL:
            setattr(self, name, self.value)

    def predict(self, observation: Any) -> int:
        for name in _USUAL:
            assert getattr(self, name) is self.value, f"the model took {name}"
        return 42


class _BeforeInit(_SetsTheUsualNames):
    def __init__(self) -> None:
        self._set()
        super().__init__()


class _AfterInit(_SetsTheUsualNames):
    def __init__(self) -> None:
        super().__init__()
        self._set()


class _InLoad(_SetsTheUsualNames):
    def load(self) -> None:
        self._set()


@pytest.mark.parametrize("make", [_BeforeInit, _AfterInit, _InLoad])
@pytest.mark.parametrize(
    "value", [object(), True, "text"], ids=["object", "true", "text"]
)
def test_a_subclass_may_set_the_usual_names(
    make: type[_SetsTheUsualNames], value: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_SetsTheUsualNames, "value", value, raising=False)
    env = _Env()

    model = make()
    model.run(env, episodes=2)

    assert env.actions == [42] * 4
    model.close()


def test_a_model_takes_no_new_single_word_name() -> None:
    """Such as ``_random``: an author picks it too. Name an attribute with two words or more."""
    model = _SetsTheUsualNames()
    ours = {name for name in vars(model) if name.startswith("_")}
    for cls in Model.__mro__:
        if cls.__module__.startswith("rlmesh"):
            ours.update(name for name in vars(cls) if not name.startswith("__"))

    single = {name for name in ours if re.fullmatch("_[a-z]+", name)}

    assert single == {"_bridge", "_gated", "_overlap", "_preprocesses"}
