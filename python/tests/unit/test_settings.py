"""A mistyped environment variable is refused by name where it is first needed."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
import rlmesh.adapters as adapt
import rlmesh.numpy


class _Env(gym.Env[Any, Any]):
    observation_space = gym.spaces.Dict(
        {"q": gym.spaces.Box(-1.0, 1.0, (1,), np.float32)}
    )
    action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)

    def reset(self, **_: object) -> tuple[Any, dict[str, Any]]:
        return {"q": np.zeros(1, np.float32)}, {}

    def step(self, action: object) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        return self.reset()[0], 0.0, False, False, {}


def _served() -> None:
    rlmesh.EnvServer(_Env(), "127.0.0.1:0")


def _run() -> None:
    rlmesh.numpy.Model(lambda _: np.zeros(1, np.float32)).run(
        _Env(), max_episode_steps=1
    )


def _run_with_a_spec() -> None:
    joints = adapt.Action(adapt.Actuator(adapt.ACTION_JOINT_POS, dim=1))
    spec = adapt.ModelSpec({"q": adapt.State(adapt.JOINT_POS)}, joints)
    tags = adapt.EnvTags(
        observation={"q": adapt.StateTag(adapt.JOINT_POS)}, action=joints
    )
    model = rlmesh.numpy.Model(lambda _: np.zeros(1, np.float32), spec=spec)
    model.run(adapt.tag(_Env(), tags), max_episode_steps=1)


@pytest.mark.parametrize(
    ("name", "value", "takes", "use"),
    [
        ("VALIDATION_POLICY", "strikt", '"warn", "strict" or "off"', _served),
        ("VALIDATION_POLICY", "strikt", '"warn", "strict" or "off"', _run),
        ("EPISODE_CAPACITY", "ten", "a whole number of episodes", _run),
        (
            "FRAME_HISTORY_LIMIT_BYTES",
            "2GB",
            "a whole number of bytes",
            _run_with_a_spec,
        ),
    ],
)
def test_a_mistyped_variable_is_refused_by_name_with_what_it_takes(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    value: str,
    takes: str,
    use: Callable[[], None],
) -> None:
    use()
    monkeypatch.setenv(f"RLMESH_{name}", value)
    with pytest.raises(ValueError, match=f'RLMESH_{name}="{value}".*{takes}'):
        use()
