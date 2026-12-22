"""A robot's parts, described as values (Experimental).

One class per kind. :meth:`rlmesh.realtime.Robot.add` takes a part and
returns its handle::

    from rlmesh import realtime
    from rlmesh.realtime import Command, Safe, parts

    robot = realtime.Robot("gimbal-1", session=host)
    servos = robot.add(
        "servos",
        parts.Joints(
            names=["pan", "tilt"],
            hz=50,
            command=Command.POSITION,
            safe=Safe.HOLD,
            limits={"pan": (-0.6, 0.6), "tilt": (-0.4, 0.4)},
        ),
    )
    camera = robot.add("camera", parts.Camera(width=640, height=480, hz=30))

Every part takes keywords only. The common ones come first: ``names``,
``hz``, ``command``, ``safe`` and ``limits``. ``hz`` is the rate the part
publishes at. ``command`` is a :class:`~rlmesh.realtime.Command`, the mode
the part takes commands in, and a part without one publishes only.
``safe`` is a :class:`~rlmesh.realtime.Safe`, what a commanded part does
when nothing drives it.

A streaming part also takes ``send`` (the publication controller:
``"every"``, ``"latest(hz=30)"``, ``"latest(max_mbps=20)"``),
``priority``, ``doc`` and ``max_age_ms``. A commandable part also takes
``control_hz``, ``hold_max_ms``, ``max_action_age_ms``,
``max_clock_error_ms`` (the largest clock error the edge takes chunks
under; by default a quarter of ``max_action_age_ms``, at least 5 ms),
``merge`` and ``group`` (parts that drive the same actuators, one leased at a
time: see ``on_handover`` on :class:`~rlmesh.realtime.Robot`). Units are SI
unless ``units`` says otherwise.
The host checks every rule when the robot connects.

``latch=True`` keeps applying the last target while the lease is held. The
lease outlives a hung program, so one that hangs keeps a latched part at its
last target. A
command that holds its target can latch: ``POSITION`` on :class:`Joints`,
:class:`Hand` and :class:`Gripper`, ``ABSOLUTE`` on :class:`Pose`, and
``SET``. :class:`Switch` and :class:`Value` latch by default. A latched
velocity, torque, wrench or delta command would keep the robot moving. So
``Joints`` and ``Hand`` refuse ``latch=True`` with ``VELOCITY`` or
``TORQUE``, ``Pose`` refuses it with ``DELTA``, and :class:`Wrench`,
:class:`Velocity` and :class:`Custom` take no ``latch``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any, ClassVar, cast

from ._command import Command, Safe, command_mode
from ._entries import DType, dtype_name
from ._entries import shape as field_shape

__all__ = [
    "Camera",
    "Custom",
    "Depth",
    "Gripper",
    "Hand",
    "Imu",
    "Joints",
    "Pose",
    "Reward",
    "Success",
    "Switch",
    "Tactile",
    "Text",
    "Value",
    "Velocity",
    "Wrench",
    "array",
]


def array(dtype: DType, shape: int | Sequence[int] = ()) -> list[Any]:
    """A field's element type and shape, as :class:`Custom` ``fields`` take it.

    ``dtype`` is a NumPy dtype, a Python type NumPy understands (``float``
    is ``float64``) or the dtype's name; ``shape`` is a tuple of sizes, one
    size, or ``()`` for a scalar. NumPy is needed only for the first two::

        parts.array(np.float32, (17, 3))  # ["float32", [17, 3]]
        parts.array("bool", 4)  # ["bool", [4]]
    """
    return [
        dtype_name("dtype", dtype, text=True),
        field_shape("shape", shape),
    ]


def _plain(value: Any) -> Any:
    if isinstance(value, Command):
        return value.value
    if isinstance(value, Safe):
        return value.name
    if isinstance(value, Mapping):
        items = cast("Mapping[str, Any]", value)
        return {key: _plain(item) for key, item in items.items()}
    if isinstance(value, Sequence) and not isinstance(value, str):
        return [_plain(item) for item in cast("Sequence[Any]", value)]
    return value


@dataclass(frozen=True, kw_only=True, repr=False)
class _Part:
    _kind: ClassVar[str | None] = None
    _commands: ClassVar[tuple[Command, ...]] = ()
    _latches: ClassVar[tuple[Command, ...]] = ()

    def __post_init__(self) -> None:
        command: object = getattr(self, "command", None)
        if self._commands and command is not None:
            command_mode(type(self).__name__, command, self._commands)
            if getattr(self, "latch", None) and command not in self._latches:
                holds = " or ".join(repr(mode) for mode in self._latches)
                raise ValueError(
                    f"{type(self).__name__} with command {command!r} cannot latch: "
                    f"only {holds} holds its target"
                )
        safe: object = getattr(self, "safe", None)
        if safe is not None and not isinstance(safe, Safe):
            raise TypeError(
                f"safe must be a Safe (Safe.STOP, Safe.HOLD or Safe.custom(...)), "
                f"not {safe!r}"
            )

    def _map(self) -> dict[str, Any]:
        """The part as the host's map takes it."""
        out: dict[str, Any] = {} if self._kind is None else {"kind": self._kind}
        for field in fields(self):
            value = getattr(self, field.name)
            if value is not None:
                out[field.name] = _plain(value)
        return out

    def __repr__(self) -> str:
        given = (
            f"{field.name}={getattr(self, field.name)!r}"
            for field in fields(self)
            if getattr(self, field.name) is not None
        )
        return f"{type(self).__name__}({', '.join(given)})"


_JOINT_COMMANDS = (Command.POSITION, Command.VELOCITY, Command.TORQUE)
_QUANTITY = {Command.POSITION: "pos", Command.VELOCITY: "vel", Command.TORQUE: "effort"}


def _joint_set(part: Joints | Hand, out: dict[str, Any]) -> dict[str, Any]:
    """``out`` with the set's ``fields`` and its ``limits`` in the host's form, checked."""
    if isinstance(part.names, str):
        raise TypeError(f"names={part.names!r}: a list of joint names, not one string")
    if part.fields is None:
        out["fields"] = ["pos"]
    if part.limits is None:
        return out
    if part.command is None:
        raise ValueError("limits are for a commanded set: give command=")
    if part.names is None:
        raise ValueError("limits are by joint name: a set given by count takes none")
    names = list(part.names)
    unknown = [joint for joint in part.limits if joint not in names]
    if unknown:
        raise ValueError(
            f"limits: no joint {unknown[0]!r} (the joints: {', '.join(names)})"
        )
    pairs: list[list[float]] = []
    for joint in names:
        if joint not in part.limits:
            raise ValueError(
                f"limits: no range for joint {joint!r}: give every joint's or none"
            )
        lo, hi = part.limits[joint]
        if not -math.inf < lo <= hi < math.inf:
            raise ValueError(
                f"limits[{joint!r}]=({lo}, {hi}): finite, and lo no higher than hi"
            )
        pairs.append([lo, hi])
    out["limits"] = {_QUANTITY[part.command]: pairs}
    return out


@dataclass(frozen=True, kw_only=True, repr=False)
class Camera(_Part):
    """A camera: ``image``, ``uint8 [height, width, 3]`` (``format="mono8"``: ``[..., 1]``).

    ``encoding="jpeg"`` (at ``quality``, default 80) sends JPEG frames: the
    robot encodes what it publishes, or publishes frames already encoded
    (:meth:`rlmesh.realtime.Part.publish_jpeg`).
    """

    _kind: ClassVar[str | None] = "camera"

    hz: float
    width: int
    height: int
    encoding: str | None = None
    quality: int | None = None
    format: str | None = None
    frame: str | None = None
    fov_deg: float | None = None
    intrinsics: Sequence[float] | None = None
    mount: str | None = None
    send: str | None = None
    priority: str | None = None
    doc: str | None = None
    max_age_ms: float | None = None


@dataclass(frozen=True, kw_only=True, repr=False)
class Depth(_Part):
    """A depth camera: ``depth``, ``float32 [height, width]`` in m (``dtype="uint16"``: mm).

    ``range`` bounds the field: ``{"depth": (lo, hi)}``.
    """

    _kind: ClassVar[str | None] = "depth"

    hz: float
    width: int
    height: int
    dtype: str | None = None
    range: Mapping[str, tuple[float, float]] | None = None
    frame: str | None = None
    fov_deg: float | None = None
    intrinsics: Sequence[float] | None = None
    send: str | None = None
    priority: str | None = None
    doc: str | None = None
    max_age_ms: float | None = None


@dataclass(frozen=True, kw_only=True, repr=False)
class Joints(_Part):
    """A set of joints by ``names`` (or ``count``): it publishes each joint's ``pos``.

    ``fields`` publishes more: ``["pos", "vel", "effort"]``. ``command``
    is ``POSITION``, ``VELOCITY`` or ``TORQUE``. ``limits`` gives every
    joint's range or none, by name, in the command's quantity:
    ``{"pan": (-0.6, 0.6), "tilt": (-0.4, 0.4)}``. A set given by
    ``count`` takes none.
    """

    _kind: ClassVar[str | None] = "joints"
    _commands: ClassVar[tuple[Command, ...]] = _JOINT_COMMANDS
    _latches: ClassVar[tuple[Command, ...]] = (Command.POSITION,)

    names: Sequence[str] | None = None
    hz: float
    command: Command | None = None
    safe: Safe | None = None
    limits: Mapping[str, tuple[float, float]] | None = None
    count: int | None = None
    fields: Sequence[str] | None = None
    prismatic: bool | None = None
    dtype: str | None = None
    units: Mapping[str, str] | None = None
    range: Mapping[str, Any] | None = None
    gains: Mapping[str, float] | None = None
    control_hz: float | None = None
    hold_max_ms: float | None = None
    max_action_age_ms: float | None = None
    max_clock_error_ms: float | None = None
    latch: bool | None = None
    merge: str | None = None
    group: str | None = None
    send: str | None = None
    priority: str | None = None
    doc: str | None = None
    max_age_ms: float | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _joint_set(self, {})

    def _map(self) -> dict[str, Any]:
        return _joint_set(self, super()._map())


@dataclass(frozen=True, kw_only=True, repr=False)
class Hand(_Part):
    """A hand's joints by ``names``: :class:`Joints` under its own kind, so a hand controller never binds an arm."""

    _kind: ClassVar[str | None] = "hand"
    _commands: ClassVar[tuple[Command, ...]] = _JOINT_COMMANDS
    _latches: ClassVar[tuple[Command, ...]] = (Command.POSITION,)

    names: Sequence[str]
    hz: float
    command: Command | None = None
    safe: Safe | None = None
    limits: Mapping[str, tuple[float, float]] | None = None
    fields: Sequence[str] | None = None
    prismatic: bool | None = None
    dtype: str | None = None
    units: Mapping[str, str] | None = None
    range: Mapping[str, Any] | None = None
    gains: Mapping[str, float] | None = None
    control_hz: float | None = None
    hold_max_ms: float | None = None
    max_action_age_ms: float | None = None
    max_clock_error_ms: float | None = None
    latch: bool | None = None
    merge: str | None = None
    group: str | None = None
    send: str | None = None
    priority: str | None = None
    doc: str | None = None
    max_age_ms: float | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _joint_set(self, {})

    def _map(self) -> dict[str, Any]:
        return _joint_set(self, super()._map())


@dataclass(frozen=True, kw_only=True, repr=False)
class Wrench(_Part):
    """A force/torque sensor in ``frame``: ``force [3]`` N, ``torque [3]`` N*m.

    ``point`` names the point the wrench is taken at. ``command`` is
    ``WRENCH``. ``limits`` is by field: ``{"force": (lo, hi)}``.
    """

    _kind: ClassVar[str | None] = "wrench"
    _commands: ClassVar[tuple[Command, ...]] = (Command.WRENCH,)

    hz: float
    command: Command | None = None
    safe: Safe | None = None
    limits: Mapping[str, Any] | None = None
    frame: str
    point: str | None = None
    dtype: str | None = None
    units: Mapping[str, str] | None = None
    range: Mapping[str, Any] | None = None
    control_hz: float | None = None
    hold_max_ms: float | None = None
    max_action_age_ms: float | None = None
    max_clock_error_ms: float | None = None
    merge: str | None = None
    group: str | None = None
    send: str | None = None
    priority: str | None = None
    doc: str | None = None
    max_age_ms: float | None = None


@dataclass(frozen=True, kw_only=True, repr=False)
class Imu(_Part):
    """An IMU in ``frame`` publishing ``fields``: ``orientation``, ``ang_vel``, ``lin_acc``, ``gravity``."""

    _kind: ClassVar[str | None] = "imu"

    hz: float
    frame: str
    fields: Sequence[str]
    rotation: str | None = None
    dtype: str | None = None
    units: Mapping[str, str] | None = None
    range: Mapping[str, Any] | None = None
    send: str | None = None
    priority: str | None = None
    doc: str | None = None
    max_age_ms: float | None = None


@dataclass(frozen=True, kw_only=True, repr=False)
class Pose(_Part):
    """The pose of ``child`` in ``frame``: ``pos [3]`` m and ``rot``.

    ``command`` is ``ABSOLUTE``, or ``DELTA`` from the ``reference``.
    ``limits`` is by field: ``{"pos": {"max_norm": 0.01}}``.
    """

    _kind: ClassVar[str | None] = "pose"
    _commands: ClassVar[tuple[Command, ...]] = (Command.ABSOLUTE, Command.DELTA)
    _latches: ClassVar[tuple[Command, ...]] = (Command.ABSOLUTE,)

    hz: float
    command: Command | None = None
    safe: Safe | None = None
    limits: Mapping[str, Any] | None = None
    frame: str
    child: str
    rotation: str | None = None
    reference: str | None = None
    dtype: str | None = None
    units: Mapping[str, str] | None = None
    range: Mapping[str, Any] | None = None
    control_hz: float | None = None
    hold_max_ms: float | None = None
    max_action_age_ms: float | None = None
    max_clock_error_ms: float | None = None
    latch: bool | None = None
    merge: str | None = None
    group: str | None = None
    send: str | None = None
    priority: str | None = None
    doc: str | None = None
    max_age_ms: float | None = None


@dataclass(frozen=True, kw_only=True, repr=False)
class Gripper(_Part):
    """A gripper opening: ``pos [1]``, 0 closed to 1 open. ``command`` is ``POSITION``.

    ``width_m`` is the opening in m at each end. ``binary`` marks a gripper
    that is only open or closed.
    """

    _kind: ClassVar[str | None] = "gripper"
    _commands: ClassVar[tuple[Command, ...]] = (Command.POSITION,)
    _latches: ClassVar[tuple[Command, ...]] = (Command.POSITION,)

    hz: float
    command: Command | None = None
    safe: Safe | None = None
    limits: Mapping[str, Any] | None = None
    width_m: tuple[float, float] | None = None
    binary: bool | None = None
    dtype: str | None = None
    units: Mapping[str, str] | None = None
    range: Mapping[str, Any] | None = None
    control_hz: float | None = None
    hold_max_ms: float | None = None
    max_action_age_ms: float | None = None
    max_clock_error_ms: float | None = None
    latch: bool | None = None
    merge: str | None = None
    group: str | None = None
    send: str | None = None
    priority: str | None = None
    doc: str | None = None
    max_age_ms: float | None = None


@dataclass(frozen=True, kw_only=True, repr=False)
class Switch(_Part):
    """An on/off part: ``on``, a bool. ``command=Command.SET`` drives it, and without one it is a button."""

    _kind: ClassVar[str | None] = "switch"
    _commands: ClassVar[tuple[Command, ...]] = (Command.SET,)
    _latches: ClassVar[tuple[Command, ...]] = (Command.SET,)

    hz: float
    command: Command | None = None
    safe: Safe | None = None
    control_hz: float | None = None
    hold_max_ms: float | None = None
    max_action_age_ms: float | None = None
    max_clock_error_ms: float | None = None
    latch: bool | None = None
    merge: str | None = None
    group: str | None = None
    send: str | None = None
    priority: str | None = None
    doc: str | None = None
    max_age_ms: float | None = None


@dataclass(frozen=True, kw_only=True, repr=False)
class Value(_Part):
    """One number: ``value``, a float32 in ``unit`` within ``range`` ``(lo, hi)``. ``command=Command.SET`` drives it."""

    _kind: ClassVar[str | None] = "value"
    _commands: ClassVar[tuple[Command, ...]] = (Command.SET,)
    _latches: ClassVar[tuple[Command, ...]] = (Command.SET,)

    hz: float
    command: Command | None = None
    safe: Safe | None = None
    limits: Mapping[str, Any] | None = None
    unit: str | None = None
    range: tuple[float, float] | None = None
    control_hz: float | None = None
    hold_max_ms: float | None = None
    max_action_age_ms: float | None = None
    max_clock_error_ms: float | None = None
    latch: bool | None = None
    merge: str | None = None
    group: str | None = None
    send: str | None = None
    priority: str | None = None
    doc: str | None = None
    max_age_ms: float | None = None


@dataclass(frozen=True, kw_only=True, repr=False)
class Velocity(_Part):
    """A base twist in ``frame``: ``linear`` and ``angular``. ``command`` is ``VELOCITY``.

    ``dof`` is ``planar`` (the default) or ``spatial``.
    """

    _kind: ClassVar[str | None] = "velocity"
    _commands: ClassVar[tuple[Command, ...]] = (Command.VELOCITY,)

    hz: float
    command: Command | None = None
    safe: Safe | None = None
    limits: Mapping[str, Any] | None = None
    frame: str
    dof: str | None = None
    dtype: str | None = None
    units: Mapping[str, str] | None = None
    range: Mapping[str, Any] | None = None
    control_hz: float | None = None
    hold_max_ms: float | None = None
    max_action_age_ms: float | None = None
    max_clock_error_ms: float | None = None
    merge: str | None = None
    group: str | None = None
    send: str | None = None
    priority: str | None = None
    doc: str | None = None
    max_age_ms: float | None = None


@dataclass(frozen=True, kw_only=True, repr=False)
class Tactile(_Part):
    """Taxels: ``values [shape]``, normalized."""

    _kind: ClassVar[str | None] = "tactile"

    hz: float
    shape: Sequence[int]
    layout: str | None = None
    dtype: str | None = None
    units: Mapping[str, str] | None = None
    range: Mapping[str, Any] | None = None
    send: str | None = None
    priority: str | None = None
    doc: str | None = None
    max_age_ms: float | None = None


@dataclass(frozen=True, kw_only=True, repr=False)
class Text(_Part):
    """Text events: ``text``, utf8. A task, a label."""

    _kind: ClassVar[str | None] = "text"

    priority: str | None = None
    doc: str | None = None


@dataclass(frozen=True, kw_only=True, repr=False)
class Reward(_Part):
    """Reward events: ``reward``, a float32."""

    _kind: ClassVar[str | None] = "reward"

    priority: str | None = None
    doc: str | None = None


@dataclass(frozen=True, kw_only=True, repr=False)
class Success(_Part):
    """Outcome events: ``success``, a bool."""

    _kind: ClassVar[str | None] = "success"

    priority: str | None = None
    doc: str | None = None


@dataclass(frozen=True, kw_only=True, repr=False)
class Custom(_Part):
    """A part of your own kind ``ns/name``, with its ``fields`` (``{name: array(dtype, shape)}``).

    A detector's boxes::

        parts.Custom(
            kind="yolo/boxes",
            hz=30,
            fields={
                "xyxy": parts.array("float32", (8, 4)),
                "score": parts.array("float32", 8),
            },
        )

    ``command`` is the kind's mode: a :class:`~rlmesh.realtime.Command`
    when one fits (``Command.POSITION``), else a name of your own
    (``"go"``). The part then takes commands in ``command_fields``, by
    default its ``fields``.
    """

    kind: str
    hz: float
    command: Command | str | None = None
    safe: Safe | None = None
    limits: Mapping[str, Any] | None = None
    fields: Mapping[str, Any]
    command_fields: Mapping[str, Any] | None = None
    frame: str | None = None
    units: Mapping[str, str] | None = None
    range: Mapping[str, Any] | None = None
    control_hz: float | None = None
    hold_max_ms: float | None = None
    max_action_age_ms: float | None = None
    max_clock_error_ms: float | None = None
    merge: str | None = None
    group: str | None = None
    send: str | None = None
    priority: str | None = None
    doc: str | None = None
    max_age_ms: float | None = None
