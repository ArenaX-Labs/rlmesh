from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
import rlmesh.numpy
from rlmesh import adapters, spaces

UNBOUNDED = spaces.Box("-inf", "inf", (1,), "int32")
WHOLE = gym.spaces.Box(-(2**31), 2**31 - 1, (1,), np.int32)


class _Gripper:
    observation_space = spaces.Dict({"q": spaces.Box(-1.0, 1.0, (1,), "float32")})

    def __init__(self, action_space: Any) -> None:
        self.action_space = action_space
        self.played: list[Any] = []

    def reset(self, *, seed: Any = None, options: Any = None) -> Any:
        return {"q": np.zeros(1, np.float32)}, {}

    def step(self, action: Any) -> Any:
        self.played.append(np.asarray(action).tolist())
        return {"q": np.zeros(1, np.float32)}, 0.0, True, False, {}

    def close(self) -> None: ...


def _tagged(action_space: Any, tag_range: tuple[float, float]) -> _Gripper:
    actuator = adapters.Actuator(adapters.ACTION_GRIPPER, dim=1, range=tag_range)
    return adapters.tag(
        _Gripper(action_space),
        adapters.EnvTags(
            {"q": adapters.StateTag(role=adapters.GRIPPER_POS)},
            adapters.Action(actuator),
        ),
    )


@pytest.mark.parametrize("served", [False, True], ids=["local", "served"])
@pytest.mark.parametrize("action_space", [UNBOUNDED, WHOLE], ids=["unbounded", "whole"])
def test_a_tag_gives_an_integer_space_without_bounds_its_range(
    action_space: Any, served: bool
) -> None:
    env = _tagged(action_space, (0.0, 100.0))
    model = rlmesh.numpy.Model(
        lambda _: np.array([0.5], np.float32),
        spec=adapters.ModelSpec(
            {"q": adapters.State(adapters.GRIPPER_POS)},
            adapters.Action(
                adapters.Actuator(adapters.ACTION_GRIPPER, dim=1, range=(0.0, 1.0))
            ),
        ),
    )
    if served:
        server = rlmesh.EnvServer(env, "127.0.0.1:0")
        server.start()
        try:
            model.run(server.address, episodes=1)
        finally:
            server.shutdown()
    else:
        model.run(env, episodes=1)
    assert env.played == [[50]]


@pytest.mark.parametrize(
    ("action_space", "tag_range"),
    [
        (WHOLE, (0.0, 1e10)),
        (gym.spaces.Box(0, 200, (1,), np.int32), (0.0, 100.0)),
    ],
    ids=["beyond_the_dtype", "bounds_of_its_own"],
)
def test_a_tag_that_contradicts_an_integer_space_is_refused(
    action_space: Any, tag_range: tuple[float, float]
) -> None:
    with pytest.raises(adapters.AdapterResolutionError, match="disagrees"):
        _tagged(action_space, tag_range)
