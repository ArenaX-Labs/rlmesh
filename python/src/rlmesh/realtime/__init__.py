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
        # the robot's loop, in its own program: robot.control({"servos": hold})
        controller.run(lambda obs: {"servos": obs["q"].reshape([1, 2])}, duration=5.0)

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

Every rule runs in Rust: normalisation, binding, conversions, leases, the
edge and the run loop. This module needs no array library. Inputs and
commands come out as read-only ``rlmesh.Tensor`` values over the runtime's
buffers. ``publish`` and ``predict`` take a ``Tensor``, any buffer of
numbers, an array with ``__dlpack__``, or a number or nested list of numbers.
``publish`` copies its values before it returns, so you can reuse an array
at once.

To work in NumPy, Torch or JAX arrays, import the same module from that
backend::

    from rlmesh.numpy import realtime
    from rlmesh.numpy.realtime import Command, Safe, actions, inputs, parts

``rlmesh.torch.realtime`` and ``rlmesh.jax.realtime`` work the same way.
Values come out as that library's arrays over the runtime's buffers, with no
copy. NumPy arrays are read-only. Torch cannot mark a tensor read-only, so
clone a tensor before you write to it. JAX copies a buffer it cannot share,
and its arrays are immutable.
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
