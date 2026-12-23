from __future__ import annotations

import threading
from collections.abc import Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, contextmanager
from typing import Any

import numpy as np
import rlmesh
import rlmesh.numpy
from live_support import WAIT
from rlmesh.adapters import Action, Actuator, ModelSpec
from rlmesh.parts import Part


def connect(
    name: str, parts: Mapping[str, Any], **options: Any
) -> tuple[rlmesh.numpy.Robot, dict[str, Part[np.ndarray[Any, Any]]]]:
    robot = rlmesh.numpy.Robot(name, **options)
    added = {path: robot.add(path, part) for path, part in parts.items()}
    return robot.connect(), added


@contextmanager
def driving(
    robot: str, action: list[float], *actuators: Actuator, **run: Any
) -> Iterator[Future[rlmesh.RunResult]]:
    """A model that keeps sending ``action`` to the robot at ``robot``, until the block ends.

    Its chunks last 2 s, so that a busy machine does not let a part run dry.
    """
    ended = threading.Event()

    class Until(rlmesh.RunHooks):
        def on_step(self, event: rlmesh.StepEvent) -> None:
            if ended.is_set():
                raise rlmesh.StopRun

    class Constant(rlmesh.numpy.Model):
        spec = ModelSpec({}, Action(*actuators))
        native_chunk = 100

        def predict_chunk(self, observation: Any, horizon: int) -> Any:
            return np.tile(np.array(action, np.float32), (100, 1))

    model = Constant()
    clock = rlmesh.Clock.wall(tick_hz=50, replan_every=5)
    with ThreadPoolExecutor(1) as pool, closing(model):
        limited = {"duration": 60, **run}
        driven = pool.submit(model.run, robot, clock=clock, hooks=Until(), **limited)
        try:
            yield driven
        finally:
            ended.set()
            driven.result(WAIT)
