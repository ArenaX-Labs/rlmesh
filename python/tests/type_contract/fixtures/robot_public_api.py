from __future__ import annotations

from typing import Any, cast

import jax
import numpy as np
import rlmesh
import rlmesh.jax
import rlmesh.numpy
import rlmesh.torch
import torch
from rlmesh import Tensor, parts, types
from typing_extensions import assert_type

robot = rlmesh.Robot("bot")
assert_type(robot, rlmesh.Robot[Tensor])
part = robot.add("arm", parts.Text())
assert_type(part, parts.Part[Tensor])
assert_type(part.due(), Tensor | dict[str, Tensor] | None)
assert_type(part.edge_stats(), types.EdgeStats)
assert_type(robot.health(), types.Health)
assert_type(robot.held, list[types.Held])
assert_type(rlmesh.Host().health(), list[types.HostLink])
tick = cast(parts.Tick, object())
assert_type(tick.value, Tensor | dict[str, Tensor] | None)

numpy_part = rlmesh.numpy.Robot("bot").add("arm", parts.Text())
assert_type(numpy_part, parts.Part[np.ndarray[Any, Any]])
assert_type(
    numpy_part.due(), np.ndarray[Any, Any] | dict[str, np.ndarray[Any, Any]] | None
)

torch_part = rlmesh.torch.Robot("bot").add("arm", parts.Text())
assert_type(torch_part.due(), torch.Tensor | dict[str, torch.Tensor] | None)

jax_part = rlmesh.jax.Robot("bot").add("arm", parts.Text())
assert_type(jax_part.due(), jax.Array | dict[str, jax.Array] | None)
