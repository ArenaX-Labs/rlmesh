from __future__ import annotations

from typing import Any, cast

import jax
import numpy as np
import torch
from rlmesh import Tensor, realtime
from rlmesh.jax import realtime as jax_realtime
from rlmesh.numpy import realtime as numpy_realtime
from rlmesh.realtime.results import RunStats
from rlmesh.torch import realtime as torch_realtime
from typing_extensions import assert_type

robot = realtime.Robot("bot")
assert_type(robot, realtime.Robot[Tensor])
part = robot.add("arm", realtime.parts.Text())
assert_type(part, realtime.Part[Tensor])
assert_type(part.due(), Tensor | dict[str, Tensor] | None)
tick = cast(realtime.Tick, object())
assert_type(tick.value, Tensor | dict[str, Tensor] | None)
step = cast(realtime.Step, object())
assert_type(step.actions, dict[str, dict[str, Tensor] | None])

numpy_part = numpy_realtime.Robot("bot").add("arm", numpy_realtime.parts.Text())
assert_type(numpy_part, numpy_realtime.Part)
assert_type(
    numpy_part.due(), np.ndarray[Any, Any] | dict[str, np.ndarray[Any, Any]] | None
)
numpy_step = cast(numpy_realtime.Step, object())
assert_type(numpy_step.actions, dict[str, dict[str, np.ndarray[Any, Any]] | None])

torch_part = torch_realtime.Robot("bot").add("arm", torch_realtime.parts.Text())
assert_type(torch_part.due(), torch.Tensor | dict[str, torch.Tensor] | None)
assert_type(
    cast(torch_realtime.Tick, object()).value,
    torch.Tensor | dict[str, torch.Tensor] | None,
)

jax_part = jax_realtime.Robot("bot").add("arm", jax_realtime.parts.Text())
assert_type(jax_part.due(), jax.Array | dict[str, jax.Array] | None)

controller = numpy_realtime.Controller(hz=10)
assert_type(controller, numpy_realtime.Controller)


def predict(observation: numpy_realtime.Observation) -> dict[str, Any]:
    return {"arm": observation["q"]}


assert_type(
    numpy_realtime.drive({"hz": 10}, "bot", predict, session="", duration=1.0), RunStats
)
assert_type(realtime.drive({"hz": 10}, None, predict, session=""), RunStats)
