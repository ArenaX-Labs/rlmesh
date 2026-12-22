"""A robot's parts, described as values (Experimental).

One class per kind. :meth:`rlmesh.Robot.add` takes a part and
returns its handle::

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

Every part takes keywords only. The common ones come first: ``names``,
``hz``, ``command``, ``safe`` and ``limits``. ``hz`` is the rate the part
publishes at. ``command`` is a :class:`Command`, the mode
the part takes commands in, and a part without one publishes only.
``safe`` is a :class:`Safe`, what a commanded part does
when nothing drives it.

A streaming part also takes ``send`` (when a sample goes out:
``"every"``, ``"latest(hz=30)"``, ``"latest(max_mbps=20)"``),
``priority``, ``doc`` and ``max_age_ms``. A commandable part also takes
``control_hz``, ``hold_max_ms``, ``max_action_age_ms``,
``max_clock_error_ms`` (the largest clock error the edge takes chunks
under; by default a quarter of ``max_action_age_ms``, at least 5 ms),
``merge`` and ``group`` (parts that drive the same actuators, one leased at a
time: see ``on_handover`` on :class:`~rlmesh.Robot`). Units are SI
unless ``units`` says otherwise.
The host checks every rule when the robot connects.

``latch=True`` keeps applying the last target while the lease is held. The
lease outlives a hung program, so one that hangs keeps a latched part at its
last target. A command that holds its target can latch: ``POSITION`` on :class:`Joints`,
:class:`Hand` and :class:`Gripper`, ``ABSOLUTE`` on :class:`Pose`, and
``SET``. :class:`Switch` and :class:`Value` latch by default. A latched
velocity, torque, wrench or delta command would keep the robot moving. So
``Joints`` and ``Hand`` refuse ``latch=True`` with ``VELOCITY`` or
``TORQUE``, ``Pose`` refuses it with ``DELTA``, and :class:`Wrench`,
:class:`Velocity` and :class:`Custom` take no ``latch``.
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
