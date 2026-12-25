"""A robot's parts, described as values (Experimental).

One class per kind. :meth:`rlmesh.Robot.add` takes a part and returns its handle::

    import rlmesh
    from rlmesh import parts

    robot = rlmesh.Robot("gimbal-1", session=host)
    servos = robot.add(
        "servos",
        parts.Joints(
            names=["pan", "tilt"],
            hz=50,
            command=parts.Command.POSITION,
            safe=parts.Safe.HOLD,
            limits={"pan": (-0.6, 0.6), "tilt": (-0.4, 0.4)},
        ),
    )
    camera = robot.add("camera", parts.Camera(width=640, height=480, hz=30))

``hz`` is the rate the part publishes at. A part without a ``command`` only publishes, and one
with it needs a ``safe`` behaviour. Units are SI unless ``units`` says otherwise. The host checks
every rule when the robot connects.

``send`` says when a sample goes out: ``"every"``, ``"latest(hz=30)"`` or ``"latest(max_mbps=20)"``.
``max_clock_error_ms`` is the largest clock error under which a part takes commands, by default a
quarter of ``max_action_age_ms`` and at least 5 ms. Parts of one ``group`` drive the same
actuators and are commanded one at a time: see ``on_handover`` on :class:`~rlmesh.Robot`.

``latch=True`` keeps applying the last target while the lease is held. The lease outlives a hung
program, so one that hangs keeps a latched part at its last target. Only a command that holds its
target can latch, such as a position; a latched velocity, torque, wrench or delta would keep the
robot moving and is refused. :class:`Switch` and :class:`Value` latch by default.
"""

from __future__ import annotations

from ._robots._command import Command, Safe
from ._robots._parts import (
    Camera,
    Custom,
    Depth,
    Gripper,
    Hand,
    Imu,
    Joints,
    Pose,
    Reward,
    Success,
    Switch,
    Tactile,
    Text,
    Value,
    Velocity,
    Wrench,
    array,
)
from ._robots._robot import Part, Tick

__all__ = [
    "Camera",
    "Command",
    "Custom",
    "Depth",
    "Gripper",
    "Hand",
    "Imu",
    "Joints",
    "Part",
    "Pose",
    "Reward",
    "Safe",
    "Success",
    "Switch",
    "Tactile",
    "Text",
    "Tick",
    "Value",
    "Velocity",
    "Wrench",
    "array",
]
