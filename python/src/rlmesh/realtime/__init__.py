"""Real-time sessions: robots, controllers and the edge (Experimental).

The physical-AI API, beside the evaluation API (Gym envs, model servers)
of the top-level package. A robot is a set of parts by path, each a value
from :mod:`~rlmesh.realtime.parts`. A controller declares what it wants by
kind and path, binds to a robot, and sends timed action chunks that the
robot's edge plays, holds, or replaces with its safe behaviour::

    from rlmesh import realtime
    from rlmesh.realtime import Command, Safe, actions, inputs, parts

    with realtime.Host() as host:
        robot = realtime.Robot("gimbal-1", session=host)
        servos = robot.add(
            "servos",
            parts.Joints(
                names=["pan", "tilt"], hz=50, command=Command.POSITION, safe=Safe.HOLD
            ),
        )
        robot.connect()
        robot.arm()
        controller = realtime.Controller(
            hz=10,
            inputs={"q": inputs.joints("gimbal-1:servos", fields=["pos"])},
            actions={
                "servos": actions.joints(
                    "gimbal-1:servos", command=Command.POSITION, chunk=5
                )
            },
            session=host,
        )
        controller.bind("gimbal-1")
        print(controller.binding)  # the binding table
        # robot loop: servos.publish(read_servos()); target = servos.due()
        controller.run(lambda obs: {"servos": obs["q"][None]}, duration=5.0)

:mod:`~rlmesh.realtime.inputs` and :mod:`~rlmesh.realtime.actions` each
return the plain dict they stand for (``inputs.joints("gimbal-1:servos")``
is ``{"kind": "joints", "at": "gimbal-1:servos"}``), and a dict written by
hand is accepted wherever one is.

A robot can also run in lockstep (``Robot(..., clock=Clock.LOCKSTEP)``):
each step is one call of its ``step()``. The same :class:`Controller`
and the same ``predict`` run it, by episodes
(``controller.bind("sim").run(predict, episodes=20)``), and so they run a Gym
env. ``controller.bind(env)`` serves one, and a controller binds one served
with ``rlmesh.EnvServer`` by its name. ``RemoteEnv`` at a lockstep robot's participant
address (``robot.address``) drives it as a Gymnasium env. Existing Gym envs
and v1 models reach lockstep through their own servers and runs, unchanged.

Every rule (normalisation, binding, conversions, leases, the edge, the run
loop) runs in Rust; this module converts NumPy arrays at the boundary.
Observations are read-only arrays over the runtime's buffers (no copy when
aligned); ``publish`` copies its values before returning, so arrays can be
reused at once.
"""

from __future__ import annotations

from .._rlmesh import (
    BindingRefused,
    SessionException,
    SessionLost,
    SessionRefused,
    StartSkipped,
    parse_address,
)
from . import actions as actions
from . import inputs as inputs
from . import parts as parts
from . import results as results
from ._clock import Clock, Rate
from ._command import Command, Safe
from ._controller import BindingTable, Controller, Resume, RunMode, drive
from ._controller import Predict as Predict
from ._host import BoardData, Host
from ._observation import Meta, Observation, Step
from ._recording import SessionRecorder, read_recording
from ._robot import Part, Robot, Tick

__all__ = [
    "BindingRefused",
    "BindingTable",
    "BoardData",
    "Clock",
    "Command",
    "Controller",
    "Host",
    "Meta",
    "Observation",
    "Part",
    "Rate",
    "Resume",
    "Robot",
    "RunMode",
    "Safe",
    "SessionException",
    "SessionLost",
    "SessionRecorder",
    "SessionRefused",
    "StartSkipped",
    "Step",
    "Tick",
    "actions",
    "drive",
    "inputs",
    "parse_address",
    "parts",
    "read_recording",
    "results",
]
