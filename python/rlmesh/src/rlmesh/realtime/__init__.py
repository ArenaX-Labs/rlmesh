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

import enum
import inspect
import json
import logging
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - import guard
    raise ImportError("rlmesh.realtime requires numpy. Install rlmesh[robot].") from exc

from .._client._endpoint import redact_address
from .._rlmesh import (
    BindingRefused,
    SessionException,
    SessionLost,
    SessionRefused,
    StartSkipped,
    Tensor,
    V2Controller,
    V2Due,
    V2Host,
    V2LockstepRobot,
    V2Observation,
    V2Rate,
    V2Recorder,
    V2Robot,
    parse_address,
    run_session,
)
from . import actions as actions
from . import inputs as inputs
from . import parts as parts
from . import results as results
from ._command import Command, Safe
from ._entries import Conversion, from_space
from .results import (
    EdgeStats,
    Event,
    HandBack,
    Health,
    Held,
    HostLink,
    RunStats,
)

if TYPE_CHECKING:
    from typing import TypeAlias

    from typing_extensions import Self

    from .._server import EnvServer
    from ..types import SupportsMake, SupportsResetStep

    Array: TypeAlias = np.ndarray[Any, Any]
else:
    Array = object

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

#: A predict function: an observation in (and, when it takes a second
#: argument, the :class:`Controller` running it), one ``[chunk, ...]`` array (or a
#: dict of arrays) per action entry out.
Predict = (
    Callable[["Observation"], Mapping[str, Any]]
    | Callable[["Observation", "Controller"], Mapping[str, Any]]
)

_log = logging.getLogger(__name__)


def _close_leaving(close: Callable[[], object], exc: BaseException | None) -> None:
    """Close on leaving a ``with`` block; an exception already in flight stays the one raised."""
    if exc is None:
        close()
        return
    try:
        close()
    except Exception as failed:
        _log.warning("closing after %s also failed: %s", type(exc).__name__, failed)


class BoardData(enum.Enum):
    """How a host carries boards' realtime parts (``rlmesh host --board-data``)."""

    #: Over the host's datagram path, UDP on its own port number, back to TCP while
    #: that path is broken. The default.
    UDP = "udp"
    #: Over the session's TCP links: no UDP socket. For a sandbox or network
    #: that forbids UDP.
    TCP = "tcp"
    #: Over the datagram path only, for measuring it: never back to TCP.
    UDP_ONLY = "udp-only"


class Host:
    """The session at ``address`` (``[host/][session]``), by the hosting rule.

    ``":0"``, the default, hosts a session in this process on an OS-assigned
    port; an address without a host joins the local host on port 7447, or
    hosts the session here when nothing listens there. Participants
    (robots, controllers, operators) connect to its ``address``, in this
    process or another. Use it as a context manager, or ``close()``.

    It listens on loopback only: an address on another interface is refused
    unless ``insecure=True`` (sessions other machines join are ``rlmesh host``'s).
    On loopback every link presents the password the address's key derives;
    a host bound beyond it gates no link, and only the handshake admits. It
    signs every sample and command but does not encrypt them; ``rlmesh host``
    encrypts beyond loopback.

    ``board_data`` is how a session hosted here carries boards' realtime
    parts (:class:`BoardData` or its value, ``"tcp"``); ``None`` takes
    ``RLMESH_BOARD_DATA`` from the environment, else ``udp``, so one
    variable sets it for every host a process starts for itself.
    """

    def __init__(
        self,
        address: str = ":0",
        *,
        lease_grace_ms: int = 250,
        insecure: bool = False,
        board_data: BoardData | Literal["udp", "tcp", "udp-only"] | None = None,
    ) -> None:
        if isinstance(board_data, BoardData):
            board_data = board_data.value
        self._native: V2Host = V2Host(address, lease_grace_ms, insecure, board_data)

    @property
    def address(self) -> str:
        """``{ip}:{port}[/{session}]#{key}``: what participants connect to.

        The key is a credential (its holder attaches as device ``local``):
        pass the address to the processes you mean to join, not to logs.
        """
        return self._native.address

    def __repr__(self) -> str:
        return f"Host({redact_address(self.address)!r})"

    def health(self) -> list[HostLink]:
        """Each participant's link as this host measured it, about once a second.

        Dicts of ``participant``, ``heartbeats``, ``rtt_ms``,
        ``last_heartbeat_ms``, ``data_path`` (a robot's realtime parts:
        ``"tcp"`` or ``"udp"``), ``chunks_accepted``, ``chunk_timing`` (per
        commanded part, by ``robot:path``: ``received``, ``accepted``,
        ``lost``, ``late_ms``, ``late_max_ms``, ``gap_max_ms``, as in
        :meth:`Part.edge_stats`), ``datagram_board`` / ``datagram_host``
        (each end of a board's datagram path, or ``None``), ``path_time``
        (a robot offered the datagram path: ``udp_s`` and ``tcp_s`` its
        realtime parts rode each path since it attached, and the host's
        ``fallbacks`` and ``returns`` between them; else ``None``) and
        ``datagram_relay`` (how long the host took to relay its chunks,
        subscriber to socket: ``ms``, counts in buckets ``[0, 1)``,
        ``[1, 2)``, ``[2, 4)`` ... ``[64, inf)`` ms, and ``max_ms``; else
        ``None``). Empty for a session another process hosts.
        """
        return cast("list[HostLink]", self._native.health())

    def close(self) -> None:
        """Stop the host."""
        self._native.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        _close_leaving(self.close, exc)


def _address(session: Host | str) -> str:
    return session.address if isinstance(session, Host) else session


def _participant(session: str, name: str) -> str:
    """The address of participant ``name`` in the session at ``session``."""
    base, mark, key = session.partition("#")
    base = base.rstrip("/")
    return f"{base}/{name}{mark}{key}" if base else f"{name}{mark}{key}"


def _lowered(spec: Mapping[str, Any]) -> dict[str, Any]:
    """``spec`` with each space among its entries as the entry it stands for."""
    out = dict(spec)
    for side in ("inputs", "actions"):
        entries: object = spec.get(side)
        if isinstance(entries, Mapping):
            out[side] = {
                name: from_space(f"{side}[{name!r}]", value, action=side == "actions")
                for name, value in cast("Mapping[str, object]", entries).items()
            }
    return out


class _Field(NamedTuple):
    name: str
    dtype: np.dtype[Any] | None
    shape: tuple[int, ...]
    size: int


def _fields(raw: Sequence[tuple[str, str, Sequence[int]]]) -> tuple[_Field, ...]:
    out: list[_Field] = []
    for name, dtype, shape in raw:
        dims = tuple(int(d) for d in shape)
        out.append(
            _Field(
                name,
                None if dtype == "utf8" else np.dtype(dtype),
                dims,
                int(np.prod(dims, dtype=np.int64)),
            )
        )
    return tuple(out)


def _bytes(path: str, field: _Field, value: object) -> memoryview:
    """One field as C-contiguous bytes of its declared dtype (same-kind casts only)."""
    if field.dtype is None:
        raise TypeError(f"{path}.{field.name} is text: publish a str")
    array: Array = np.asarray(value)
    if array.dtype != field.dtype:
        if not np.can_cast(array.dtype, field.dtype, casting="same_kind"):
            raise TypeError(
                f"{path}.{field.name}: cannot publish {array.dtype} as {field.dtype}"
            )
        array = array.astype(field.dtype)
    if array.size != field.size:
        raise ValueError(
            f"{path}.{field.name}: {array.shape} has {array.size} elements, "
            f"the part declares {list(field.shape)}"
        )
    return _flat_bytes(array)


def _flat_bytes(array: Array) -> memoryview:
    """The array's elements as one C-contiguous run of bytes (copied only if not contiguous)."""
    flat: Array = np.ascontiguousarray(array).ravel()
    return flat.data.cast("B")


def _array(tensor: object) -> Array:
    """A native tensor as a read-only NumPy array over the same buffer."""
    return np.asarray(cast("Tensor", tensor))


def _value(value: object) -> object:
    if isinstance(value, Tensor):
        return _array(value)
    if isinstance(value, dict):
        fields = cast("dict[str, object]", value)
        return {name: _array(tensor) for name, tensor in fields.items()}
    return value


def _plain(value: Any) -> Any:
    """A NumPy value, a part, a ``Command`` or a ``Safe`` as plain JSON data (``json.dumps``'s default)."""
    if isinstance(value, np.ndarray | np.generic):
        return cast("Any", value).tolist()
    if isinstance(value, parts._Part):  # pyright: ignore[reportPrivateUsage]
        return value._map()  # pyright: ignore[reportPrivateUsage]
    if isinstance(value, Command):
        return value.value
    if isinstance(value, Safe):
        return value.name
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _json(value: Any) -> str:
    """A map, ``info`` or reset ``options`` as JSON; NumPy values become lists and numbers."""
    return json.dumps(value, default=_plain)


def _action(entry: str, value: object) -> tuple[str, list[int], memoryview]:
    array: Array = np.asarray(value)
    dtype: np.dtype[Any] = array.dtype
    if dtype.kind not in "biuf":
        raise TypeError(f"{entry}: {dtype} is not a numeric array")
    return (str(dtype), [int(d) for d in array.shape], _flat_bytes(array))


def _actions(actions: Mapping[str, Any]) -> dict[str, object]:
    if not isinstance(actions, Mapping):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError("predict must return a dict keyed by action name")
    packed: dict[str, object] = {}
    for entry, value in actions.items():
        if isinstance(value, Mapping):
            fields = cast("Mapping[str, object]", value)
            packed[entry] = {
                name: _action(f"{entry}.{name}", array)
                for name, array in fields.items()
            }
        else:
            packed[entry] = _action(entry, value)
    return packed


class Tick:
    """One control tick of a commanded part: :attr:`Part.tick`, set by :meth:`Part.due`.

    ``mode`` is ``driving``, ``hold``, ``safe``, ``estop`` or ``idle``.
    ``value`` is the command to apply to ``path`` (one array, or a dict
    for a multi-field command), after the edge's validation and clamping;
    ``None`` when nothing is applied. ``safe`` names the declared safe
    behaviour to run now. ``handover`` is ``(group, from_path, to_path)`` on
    the tick a command-group handover starts. ``lease_token``,
    ``chunk_seq`` and ``index`` name the chunk and action the command came
    from, ``based_on`` the input samples it was computed from (``(path,
    seq_first, seq_last)``), ``received_ns`` and ``slot_ns`` when the edge
    received that chunk and when this action's slot starts (the robot's
    clock).
    """

    __slots__ = (
        "based_on",
        "chunk_seq",
        "handover",
        "index",
        "lease_token",
        "mode",
        "path",
        "received_ns",
        "safe",
        "slot_ns",
        "value",
    )

    def __init__(self, native: V2Due) -> None:
        self.path: str = native.path
        self.mode: str = native.mode
        self.safe: str | None = native.safe
        self.handover: tuple[str, str, str] | None = native.handover
        self.lease_token: int | None = native.lease_token
        self.chunk_seq: int | None = native.chunk_seq
        self.index: int | None = native.index
        self.received_ns: int | None = native.received_ns
        self.slot_ns: int | None = native.slot_ns
        self.based_on: list[tuple[str, int, int]] = native.based_on
        fields = native.fields
        self.value: Array | dict[str, Array] | None
        if fields is None:
            self.value = None
        elif len(fields) == 1:
            self.value = _array(next(iter(fields.values())))
        else:
            self.value = {name: _array(t) for name, t in fields.items()}

    def __repr__(self) -> str:
        return f"Tick(path={self.path!r}, mode={self.mode!r}, value={self.value!r}, safe={self.safe!r})"


def _sample(
    owner: str,
    parts: Mapping[str, tuple[_Field, ...]],
    path: str,
    value: object,
    fields: Mapping[str, object],
) -> list[str | memoryview]:
    """One sample of ``owner``'s part ``path`` as its fields' buffers, in declaration order."""
    declared = parts.get(path)
    if declared is None:
        raise ValueError(
            f"{owner} has no part {path!r} (its parts: {', '.join(parts)})"
        )
    if value is not None and fields:
        raise TypeError(f"{path}: pass the value or keyword fields, not both")
    if isinstance(value, Mapping):
        values = dict(cast("Mapping[str, object]", value))
    elif value is not None:
        if len(declared) != 1:
            names = ", ".join(f.name for f in declared)
            raise TypeError(
                f"{path} has fields {names}: one keyword per field ({declared[0].name}=...)"
            )
        values = {declared[0].name: value}
    else:
        values = dict(fields)
    unknown = set(values) - {f.name for f in declared}
    missing = [f.name for f in declared if f.name not in values]
    if unknown or missing:
        raise TypeError(
            f"{path}: fields {', '.join(f.name for f in declared)} "
            f"(missing {missing or 'none'}, unknown {sorted(unknown) or 'none'})"
        )
    buffers: list[str | memoryview] = []
    for field in declared:
        item = values[field.name]
        if field.dtype is None:
            if not isinstance(item, str):
                raise TypeError(f"{path} is text: publish a str")
            buffers.append(item)
        else:
            buffers.append(_bytes(path, field, item))
    return buffers


class Clock(enum.Enum):
    """Who owns a robot's time: the world, or whoever steps it.

    The robot chooses, where it is declared, and says so when it joins the
    session; a controller or env learns it from what it binds to
    (:attr:`Controller.clock`).
    """

    #: The world runs whether anyone acts or not: the robot publishes what
    #: it measures and plays what its edge says is due, at its own rate. A
    #: :class:`Controller` drives it for a ``duration``. The default.
    WALL = "wall"
    #: Time advances one step per call of the robot's ``step()``,
    #: and waits for it: :meth:`Robot.serve` serves the steps. A
    #: :class:`Controller` runs it by ``episodes``, and ``RemoteEnv`` at
    #: :attr:`Robot.address` drives it as a Gymnasium env.
    LOCKSTEP = "lockstep"


class Robot:
    """One robot: its parts declared, published and commanded.

    :meth:`add` declares each part, a value from
    :mod:`~rlmesh.realtime.parts`, and returns its :class:`Part` handle.
    :meth:`connect` joins the session::

        robot = realtime.Robot("gimbal-1", session=host)
        servos = robot.add(
            "servos",
            parts.Joints(
                names=["pan", "tilt"],
                hz=50,
                command=Command.POSITION,
                safe=Safe.HOLD,
            ),
        )
        with robot.connect():
            robot.arm()
            rate = realtime.Rate(50)
            while running:
                target = servos.due()
                if target is not None:
                    write_servos(target)
                elif servos.safe:
                    hold_servos()
                servos.publish(read_servos())
                rate.sleep()

    The host normalises the parts, and every commandable part gets an edge.
    ``on_handover(group, from_path, to_path)`` runs when a command group's
    lease moves between members (switch the device's control mode there);
    the group dispatches nothing until it returns.

    ``session`` is a :class:`Host` or its address. The default, ``""``,
    joins the local session or hosts it, by the hosting rule (:class:`Host`),
    so a controller left without ``session=`` finds the robot.

    ``clock`` is a :class:`Clock` (or its value, ``"wall"`` or
    ``"lockstep"``). A lockstep robot is served with :meth:`serve`.

    When the host drops the robot (a network gap past its presence grace)
    it joins again on its own; meanwhile its edge holds, then goes safe.
    The host has it wait for :meth:`rearm` unless ``rlmesh host --rearm-robots``.
    """

    def __init__(
        self,
        name: str,
        *,
        session: Host | str = "",
        timeout: float = 10.0,
        on_handover: Callable[[str, str, str], None] | None = None,
        clock: Clock | Literal["wall", "lockstep"] = Clock.WALL,
    ) -> None:
        try:
            self._clock = Clock(clock)
        except ValueError:
            raise ValueError(f"clock={clock!r}: Clock.WALL or Clock.LOCKSTEP") from None
        self._name = name
        self._address = _address(session)
        self._timeout = timeout
        self._on_handover = on_handover
        self._map: dict[str, dict[str, Any]] = {}
        self._native: V2Robot | None = None
        self._lockstep: V2LockstepRobot | None = None
        self._step: dict[str, Any] | None = None
        self._fields: dict[str, tuple[_Field, ...]] = {}
        self._kinds: dict[str, str] = {}
        self._commanded: set[str] = set()
        self._jpeg: set[str] = set()

    def add(self, path: str, part: Any) -> Part:
        """Declare the part at ``path`` and return its handle, before :meth:`connect`.

        ``part`` is a value from :mod:`~rlmesh.realtime.parts`, or a mapping
        in the host's format (a map loaded from JSON). A commanded part on
        a wall-clock robot names its ``safe`` behaviour. A lockstep robot
        never runs one, and takes ``Safe.STOP`` when none is named.
        """
        if self._native is not None:
            raise SessionException(
                f"robot {self._name} is connected: add its parts before connect()"
            )
        if path in self._map:
            raise ValueError(f"{self._name} already has a part {path!r}")
        if isinstance(part, parts._Part):  # pyright: ignore[reportPrivateUsage]
            entry = part._map()  # pyright: ignore[reportPrivateUsage]
        elif isinstance(part, Mapping):
            entry = dict(cast("Mapping[str, Any]", part))
        else:
            raise TypeError(
                f"{path}: a part from rlmesh.realtime.parts or a mapping, not {part!r}"
            )
        if entry.get("command") is not None and entry.get("safe") is None:
            if self._clock is not Clock.LOCKSTEP:
                raise ValueError(
                    f"{path} takes commands: name its safe behaviour "
                    "(safe=Safe.STOP, Safe.HOLD or Safe.custom(...))"
                )
            entry["safe"] = "stop"
        self._map[path] = entry
        self._kinds[path] = str(entry.get("kind", ""))
        if entry.get("command") is not None:
            self._commanded.add(path)
        return Part(self, path)

    def connect(self) -> Self:
        """Declare the parts and join the session. Returns the robot, so ``with robot.connect():`` closes it."""
        if self._native is not None:
            raise SessionException(f"robot {self._name} is already connected")
        if self._clock is Clock.LOCKSTEP:
            self._lockstep = V2LockstepRobot(
                self._address, self._name, _json(self._map)
            )
            self._native = cast("V2Robot", self._lockstep)
        else:
            self._native = V2Robot(
                self._address, self._name, _json(self._map), self._timeout
            )
        self._adopt()
        return self

    def _adopt(self) -> None:
        self._fields = {}
        self._kinds = {}
        self._commanded = set()
        self._jpeg = set()
        for part in self._live.parts():
            path = cast("str", part["path"])
            self._kinds[path] = cast("str", part["kind"])
            self._fields[path] = _fields(
                cast("list[tuple[str, str, list[int]]]", part["fields"])
            )
            if part.get("command") is not None:
                self._commanded.add(path)
            if part.get("encoding") == "jpeg":
                self._jpeg.add(path)

    @property
    def _live(self) -> V2Robot:
        if self._native is None:
            raise SessionException(
                f"robot {self._name} is not connected: call connect() first"
            )
        return self._native

    @property
    def name(self) -> str:
        """The robot's participant id."""
        return self._name

    @property
    def address(self) -> str:
        """The robot's participant address, with its host's real port (after :meth:`connect`).

        It carries its session's key: a credential, as :attr:`Host.address`
        says.
        """
        return self._live.address

    def __repr__(self) -> str:
        if self._native is None:
            return f"Robot({self._name!r}, not connected)"
        return f"Robot({self._name!r}, address={redact_address(self.address)!r})"

    @property
    def parts(self) -> dict[str, str]:
        """Each part's kind, by path, in authored order."""
        return dict(self._kinds)

    @property
    def mode(self) -> str:
        """The session mode (``disarmed``, ``armed``, ``active``, ``safe``, ``estop``)."""
        return self._live.mode

    @property
    def mode_reason(self) -> str:
        """Why the mode is what it is (``robot_lost``, ``estop_local``, ...; ``unspecified`` before any change)."""
        return self._live.mode_reason

    @property
    def held(self) -> list[Held]:
        """Every robot held until re-armed by name: ``robot``, ``reason``, ``detail``, ``at_ns``, ``message``."""
        return cast("list[Held]", self._live.held)

    def serve(
        self,
        step: Callable[[], Any],
        reset: Callable[[int | None, dict[str, Any] | None], Any] | None = None,
        *,
        background: bool = False,
        timeout: float = 10.0,
    ) -> None:
        """Serve a lockstep robot's steps: one ``step()`` per step.

        Inside ``step`` each commanded part's :meth:`Part.due` is that
        step's command, validated and clamped to the part's ``limits`` as a
        wall-clock edge would (``None``: not commanded this step); a step
        with an invalid command (a NaN) is refused before ``step`` runs.
        Inside ``step`` and ``reset(seed, options)`` the robot publishes its
        parts; each returns ``None`` or ``(reward, terminated, truncated[,
        info])`` (``reset`` may return just ``info``). Declares and arms
        first; with ``background``, returns once serving (stop with
        :meth:`close`). Whoever drives it (a :class:`Controller`, or
        ``RemoteEnv`` at :attr:`address`) owns its time.
        """
        if self._clock is not Clock.LOCKSTEP:
            raise RuntimeError(
                f"{self.name} runs on the wall clock: Robot(..., clock=Clock.LOCKSTEP)"
            )
        lockstep = cast("V2LockstepRobot", self._live)

        def outcome(result: Any) -> tuple[float, bool, bool, str]:
            if result is None:
                return (0.0, False, False, "")
            if isinstance(result, Mapping):
                return (0.0, False, False, _json(result))
            reward, terminated, truncated, *rest = result
            info = rest[0] if rest else None
            return (
                float(reward),
                bool(terminated),
                bool(truncated),
                "" if info is None else _json(info),
            )

        def on_step(commands: dict[str, Any]) -> tuple[float, bool, bool, str]:
            self._step = {path: _value(value) for path, value in commands.items()}
            try:
                return outcome(step())
            finally:
                self._step = None

        def on_reset(
            seed: int | None, options_json: str
        ) -> tuple[float, bool, bool, str]:
            options = json.loads(options_json) if options_json else None
            return outcome(reset(seed, options) if reset is not None else None)

        lockstep.serve(on_step, on_reset, background, timeout)

    def arm(self) -> None:
        """DISARMED or SAFE to ARMED, in a fresh epoch; nothing when already armed.

        It clears no robot's hold: see :meth:`rearm`.
        """
        self._live.arm()

    def rearm(self, robot: str) -> None:
        """Let ``robot``, stopped on its own, take leases again.

        A robot that faulted, restarted or declared commandable parts while
        the session was armed is held until it is re-armed by name. The
        session must already be armed; a robot that is not held is left as
        it is.
        """
        self._live.rearm(robot)

    def disarm(self) -> None:
        """Back to DISARMED."""
        self._live.disarm()

    def keep(self, label: str = "keep") -> None:
        """Ask the host to keep its recording of the last minutes as an incident named ``label``.

        Kept out of the rolling purge's reach, like the cockpit's Keep. At
        most every 5 s; a host that records nothing refuses it.
        """
        self._live.keep(label)

    def estop(self, reason: str = "estop") -> None:
        """Emergency stop, latched here with no network (any thread, a button handler too).

        The next :meth:`Part.due` purges every queue and asks for the safe
        behaviour (mode ``estop``), and the host is told in the background.
        Latched until :meth:`clear_estop`, then disarm and arm.
        """
        self._live.estop(reason)

    def clear_estop(self) -> None:
        """Clear the local e-stop latch and tell the host (after any unsent e-stop); then disarm and arm."""
        self._live.clear_estop()

    def report_safe(self, reason: str) -> None:
        """Tell the host the robot fell back on its own (a device watchdog fired)."""
        self._live.report_safe(reason)

    def now_ns(self) -> int:
        """This robot's clock: ``time.monotonic_ns()``."""
        return self._live.now_ns()

    def health(self, *, wait: bool = False, timeout: float | None = None) -> Health:
        """The session's live link health, as the host last published it (once a second).

        The same as :meth:`Controller.health`, read through this robot's link.
        """
        if self._clock is Clock.LOCKSTEP:
            raise SessionException(
                f"robot {self.name} runs lockstep: its session has no live link health"
            )
        return cast(
            "Health",
            self._live.health(wait, self._timeout if timeout is None else timeout),
        )

    def close(self) -> None:
        """Detach from the session. Before :meth:`connect` it does nothing."""
        if self._native is not None:
            self._native.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        _close_leaving(self.close, exc)


class Part:
    """One part of a :class:`Robot`: what :meth:`Robot.add` returns.

    Its calls work once the robot is connected::

        target = servos.due()  # this tick's command, or None
        if target is not None:
            write_servos(target)
        elif servos.safe:
            hold_servos()
        servos.publish(read_servos())

    A call the part cannot take (:meth:`due` on a part that takes no
    commands, :meth:`publish_jpeg` on one that is not a JPEG camera) raises
    ``TypeError``.
    """

    __slots__ = ("_robot", "path", "tick")

    def __init__(self, robot: Robot, path: str) -> None:
        self._robot = robot
        #: The part's path in its robot's map.
        self.path: str = path
        #: The last :meth:`due` call's tick, on a wall-clock robot (``None``:
        #: nothing to do, or no call yet).
        self.tick: Tick | None = None

    @property
    def kind(self) -> str:
        """The part's kind (``joints``, ``camera``, ``ns/name``, ...)."""
        return self._robot._kinds[self.path]  # pyright: ignore[reportPrivateUsage]

    @property
    def commanded(self) -> bool:
        """Whether the part takes commands (it declared a ``command`` mode)."""
        return self.path in self._robot._commanded  # pyright: ignore[reportPrivateUsage]

    @property
    def safe(self) -> bool:
        """Whether the last :meth:`due` asked for the part's safe behaviour.

        The session is disarmed or e-stopped, or nothing has driven the
        part for too long. Always false on a lockstep robot.
        """
        return self.tick is not None and self.tick.safe is not None

    def due(self) -> Array | dict[str, Array] | None:
        """Tick the part's edge: the command to apply now, or ``None``.

        One array, or a dict for a multi-field command, after the edge's
        validation and clamping. Call it once per control tick, at the
        part's control rate: the call is the edge's tick, so its lateness is
        the robot's. With ``None``, :attr:`safe` says whether to run the safe
        behaviour. :attr:`tick` has the mode and timing. Inside a lockstep
        robot's ``step()`` it is that step's command.

        Parts in one command ``group`` share an edge: call it on one of them
        per control tick. A command for another member comes back as
        ``None`` here, and :attr:`tick` names that member (``tick.path``)
        and holds its ``value``.
        """
        robot = self._robot
        native = robot._live  # pyright: ignore[reportPrivateUsage]
        self._commands("due")
        if robot._lockstep is not None:  # pyright: ignore[reportPrivateUsage]
            step = robot._step  # pyright: ignore[reportPrivateUsage]
            if step is None:
                raise SessionException(
                    f"{self.path}: a lockstep robot reads due() inside its step()"
                )
            return step.get(self.path)
        due = native.due(self.path)
        self.tick = None if due is None else Tick(due)
        if self.tick is None:
            return None
        if self.tick.handover is not None:
            on_handover = robot._on_handover  # pyright: ignore[reportPrivateUsage]
            if on_handover is not None:
                on_handover(*self.tick.handover)
            native.handover_done(self.path)
        return self.tick.value if self.tick.path == self.path else None

    def publish(
        self,
        value: object = None,
        /,
        *,
        capture_ns: int | None = None,
        **fields: object,
    ) -> int | None:
        """Publish one sample; never blocks on the network.

        A single-field part takes the value itself (``camera.publish(frame)``,
        ``task.publish("pick")``); a multi-field part takes one keyword per
        field (``arm.publish(pos=q, vel=dq)``) or a dict. Values are cast to
        the declared dtype when the cast is same-kind (``float64`` to
        ``float32``) and must have the declared element count.
        ``capture_ns`` is ``time.monotonic_ns()`` at capture (now by
        default). Returns the sample's seq, or ``None`` when it was
        coalesced, handed to the image encoder, or published in lockstep.
        """
        robot = self._robot
        native = robot._live  # pyright: ignore[reportPrivateUsage]
        buffers = _sample(
            robot.name,
            robot._fields,  # pyright: ignore[reportPrivateUsage]
            self.path,
            value,
            fields,
        )
        if robot._lockstep is not None:  # pyright: ignore[reportPrivateUsage]
            robot._lockstep.publish(self.path, buffers)  # pyright: ignore[reportPrivateUsage]
            return None
        return native.publish(self.path, buffers, capture_ns)

    def publish_jpeg(
        self, jpeg: bytes | bytearray | memoryview, /, *, capture_ns: int | None = None
    ) -> None:
        """Publish one camera frame already encoded as JPEG, sent as it is.

        For a camera that hands out JPEG (a Pi camera, a USB webcam in MJPEG
        mode): no decode, no re-encode. The part is a camera declared
        ``encoding="jpeg"``; the frame's header must give its declared width
        and height. The same rate ceiling and bitrate budget apply as to
        :meth:`publish`; never blocks on the network.
        """
        robot = self._robot
        native = robot._live  # pyright: ignore[reportPrivateUsage]
        if robot._lockstep is not None:  # pyright: ignore[reportPrivateUsage]
            raise TypeError("publish_jpeg is for a wall-clock robot")
        if self.path not in robot._jpeg:  # pyright: ignore[reportPrivateUsage]
            raise TypeError(
                f"{self.path} is not a camera declared encoding='jpeg': publish() its frames"
            )
        native.publish_jpeg(self.path, jpeg, capture_ns)

    def edge_stats(self) -> EdgeStats:
        """The counters of the part's edge.

        Accepted, rejected (and ``rejected_by`` reason), mode ticks, and
        ``clock_refused``: while its clock error refuses chunks, a dict of
        ``part``, ``participant``, ``error_ms``, ``bound_ms`` and ``message``.
        How the part's chunks arrived: ``received`` (any outcome), ``lost``
        (gaps in their seqs under one lease), ``late_ms`` (accepted chunks
        by lateness on arrival against their first slot, in buckets of
        ``[0, 1)``, ``[1, 2)``, ``[2, 4)`` ... ``[64, inf)`` ms),
        ``late_max_ms`` and ``gap_max_ms`` (the longest time between two
        accepted chunks).
        """
        native = self._robot._live  # pyright: ignore[reportPrivateUsage]
        self._commands("edge_stats")
        if self._robot._lockstep is not None:  # pyright: ignore[reportPrivateUsage]
            raise TypeError(f"{self.path}: edge_stats() is for a wall-clock robot")
        return cast("EdgeStats", native.edge_stats(self.path))

    def _commands(self, call: str) -> None:
        if not self.commanded:
            raise TypeError(
                f"{self.path} takes no commands: {call}() is for a commanded part"
            )

    def __repr__(self) -> str:
        return f"Part({self._robot.name}:{self.path}, {self.kind})"


class Meta:
    """A snapshot's metadata (``obs.meta``): ages, staleness and provenance."""

    __slots__ = (
        "ages_ns",
        "based_on",
        "blank",
        "padded",
        "seqs",
        "skew_ns",
        "stale",
        "time_ns",
    )

    def __init__(self, native: V2Observation) -> None:
        #: Each input's conservative age at the snapshot, by entry name
        #: (``None``: blank).
        self.ages_ns: dict[str, int | None] = native.ages
        #: Each input's seq range delivered, ``(seq_first, seq_last)``, by
        #: entry name (``None``: blank). Entry names hold across a rebind;
        #: stream ids do not.
        self.seqs: dict[str, tuple[int, int] | None] = native.seqs
        #: Inputs delivered stale under ``allow: hold``.
        self.stale: frozenset[str] = frozenset(native.stale)
        #: Window slots padded by ``allow: warmup``, by entry.
        self.padded: dict[str, int] = native.padded
        #: Inputs bound to a constant (``allow: blank``).
        self.blank: frozenset[str] = frozenset(native.blank)
        #: The newest capture minus the oldest, across inputs.
        self.skew_ns: int = native.skew_ns
        #: Per stream, ``(stream id, seq_first, seq_last)``: the chunk's
        #: ``based_on``, by the ids of the binding in force (:attr:`Controller.binding`).
        self.based_on: list[tuple[int, int, int]] = native.based_on
        #: The session time the snapshot was taken at.
        self.time_ns: int = native.time_ns


class Observation(Mapping[str, Any]):
    """What ``predict`` receives: each input by entry name, plus ``meta``.

    Arrays are read-only and stay valid while the observation lives; text
    inputs are ``str``; several fields that are not one concatenable array
    arrive as a dict.
    """

    __slots__ = ("_native", "_values", "meta")

    def __init__(self, native: V2Observation) -> None:
        self._native = native
        raw = cast("dict[str, object]", native.values)
        self._values: dict[str, Any] = {entry: _value(v) for entry, v in raw.items()}
        self.meta: Meta = Meta(native)

    def __getitem__(self, entry: str) -> Any:
        return self._values[entry]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def age_ms(self, name: str) -> float | None:
        """How old input ``name`` was at the snapshot, in ms; ``None`` for a blank input.

        The conservative age :attr:`Meta.ages_ns` holds, in milliseconds. On
        a lockstep robot it is session time: the steps since the robot last
        published it, one action period each.
        Raises ``KeyError`` for a name the controller has no input for.
        """
        ages = self.meta.ages_ns
        if name not in ages:
            raise KeyError(
                f"no input {name!r} (the inputs: {', '.join(ages) or 'none'})"
            )
        age = ages[name]
        return None if age is None else age / 1e6

    def __repr__(self) -> str:
        return f"Observation({', '.join(self._values)})"


class RunMode(enum.Enum):
    """What :meth:`Controller.run` does with a start it cannot command.

    A start cannot command while the controller holds none of its leases: the
    session is not armed, a higher class preempted it, or its robot is held.
    """

    #: The start is skipped (``no_lease``): ``predict`` runs only while the
    #: controller can command. The default.
    COMMAND = "command"
    #: ``predict`` runs on the same rate and inputs, and its actions are
    #: converted and checked as for sending, then dropped: nothing reaches a
    #: robot. The run commands from the first start whose inputs were read
    #: with a lease held, without a restart.
    SHADOW = "shadow"


class Resume(enum.Enum):
    """What :meth:`Controller.run` does once a higher class took a part from it and let go.

    A part is taken when a participant of a higher priority class preempts
    the controller (an operator jumping in). Losing a lease for any other reason
    (its own lapse, a disarm, its robot held or restarting) never parks it:
    it is asked for again as soon as it can be.
    """

    #: The part stays parked: the controller does not take it back when the
    #: holder releases it, detaches or dies, until :meth:`Controller.resume`,
    #: or until the holder hands it back (``release(to="model")``). The
    #: robot's part goes to its safe behaviour meanwhile. The default.
    MANUAL = "manual"
    #: The part is asked for again as soon as it is free: the robot moves
    #: again the moment its holder lets go, however it lets go (its
    #: process dying too). Prefer the default and an explicit hand-back.
    AUTO = "auto"


class Step:
    """A completed start, as ``on_step`` receives it (:meth:`Controller.run`)."""

    __slots__ = ("actions", "parts", "seqs", "shadow", "time_ns")

    def __init__(self, native: Mapping[str, Any]) -> None:
        #: A shadow start: its actions were checked and not sent.
        self.shadow: bool = native["shadow"]
        #: The session time of the start's snapshot.
        self.time_ns: int = native["time_ns"]
        #: Each action entry's chunk as the part's edge receives it: one
        #: ``[chunk, ...]`` array per command field (``None``: a dropped entry).
        self.actions: dict[str, dict[str, Array] | None] = {
            entry: None if value is None else cast("dict[str, Array]", _value(value))
            for entry, value in native["actions"].items()
        }
        #: The part each action entry commands, ``robot:path`` (``None``: dropped).
        self.parts: dict[str, str | None] = native["parts"]
        #: Each entry's chunk seq when it was sent (``None``: not sent).
        self.seqs: dict[str, int | None] = native["seqs"]

    def __repr__(self) -> str:
        kind = "shadow" if self.shadow else "sent"
        return f"Step({kind}, {', '.join(self.actions)})"


class BindingTable:
    """A binding table: what each entry is bound to and how it is delivered."""

    __slots__ = ("fingerprint", "json", "replan_hz", "table", "warnings")

    def __init__(self, native: V2Controller) -> None:
        #: The human table, as the cockpit shows it.
        self.table: str = native.table
        #: The binding fingerprint (16 hex digits).
        self.fingerprint: str = native.fingerprint
        #: The machine-readable table the fingerprint is taken over.
        self.json: dict[str, Any] = cast(
            "dict[str, Any]", json.loads(native.table_json)
        )
        #: Warnings the binding was accepted with.
        self.warnings: list[str] = native.warnings
        #: The replan rate R.
        self.replan_hz: float = native.replan_hz

    def __str__(self) -> str:
        return self.table

    def __repr__(self) -> str:
        return f"BindingTable({self.json['controller']!r} on {self.json['robot']!r}, {self.fingerprint})"


def _arity(predict: Callable[..., Any]) -> int:
    """2 for ``predict(obs, controller)``: two required positional parameters; else 1."""
    try:
        params = list(inspect.signature(predict).parameters.values())
    except (TypeError, ValueError):
        return 1
    ordered = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )
    positional = [p for p in params if p.kind in ordered]
    required = [p for p in positional if p.default is inspect.Parameter.empty]
    if len(required) > 2:
        raise TypeError(
            f"predict takes {len(required)} arguments: def predict(obs) or "
            "def predict(obs, controller)"
        )
    if len(required) == 2:
        return 2
    if not positional and not any(
        p.kind is inspect.Parameter.VAR_POSITIONAL for p in params
    ):
        raise TypeError(
            "predict takes no argument: def predict(obs) or def predict(obs, controller)"
        )
    return 1


class Controller:
    """A controller: its spec and, once bound, the loop that runs it.

    The spec is given by keyword, its entries built with
    :mod:`~rlmesh.realtime.inputs` and :mod:`~rlmesh.realtime.actions`::

        tracker = realtime.Controller(
            hz=15,
            inputs={"cam": inputs.camera("webcam:cam")},
            actions={
                "servos": actions.joints(
                    "gimbal-1:servos", command=Command.POSITION, hz=50, chunk=4
                )
            },
            session="",
        )

    or as one dict, its first argument, with the same keys: ``hz`` (the
    replan rate), ``inputs``, ``actions`` and ``allow`` (conversions every
    entry may use). Passing both raises ``TypeError``.

    An entry may also be a leaf space, from :mod:`rlmesh.spaces` or
    Gymnasium: ``Box``, ``Discrete``, ``MultiDiscrete``, ``MultiBinary`` or
    ``Text``. It stands for the part a served environment declares for an
    untagged leaf of that space, so it binds by kind. A ``Dict`` or ``Tuple`` space raises
    ``TypeError``, so give one entry per leaf space.

    ``session`` is the session the controller joins: a :class:`Host` or its
    address. Left out, binding a robot by name joins the local session, or
    hosts it, by the hosting rule (:class:`Host`), as a :class:`Robot` does.
    Binding an environment object without it serves the environment in a
    session of its own, so it never meets a robot on this machine.

    ``priority`` is the lease class it attaches with: ``model`` (default),
    ``operator`` (preempts models: teleop), ``safety`` or ``scripted``.

    ``timeout`` is how long :meth:`bind` waits for the robots to join, and
    :meth:`acquire` and a hand-back wait for what they need; ``None`` waits
    for as long as it takes (Ctrl-C interrupts it).

    ``publishes`` declares parts of the controller's own to :meth:`publish`
    annotations on (a detector's boxes, a tracker's target), built with
    :mod:`~rlmesh.realtime.parts`, none commandable:
    ``{"target": parts.Custom(kind="x/target", hz=30, fields={"xy":
    parts.array("float32", 2)})}``. They appear under the controller's name
    (``tracker/target``): recorded, shown in the cockpit, readable by other
    controllers (:func:`rlmesh.realtime.inputs.of`), and never bound to this one.
    A controller that publishes runs on the wall clock only.

    The robot it binds to decides the clock (:attr:`clock`), and
    :meth:`run` follows it, so one ``predict`` runs either::

        reach.bind("sim").run(predict, episodes=20)  # lockstep: evaluated, repeatable
        reach.bind("ur10e").run(predict)  # wall clock: drives the real robot

    It runs a Gym environment the same way. :meth:`bind` serves the
    environment you give it, and leaving the ``with`` block stops it::

        balance = realtime.Controller(
            hz=50,
            inputs={"x": spaces.Box(-np.inf, np.inf, (4,), np.float32)},
            actions={"push": spaces.Discrete(2)},
        )
        with balance:
            stats = balance.bind(gym.make("CartPole-v1")).run(lean, episodes=2, seed=0)
    """

    def __init__(
        self,
        spec: Mapping[str, Any] | None = None,
        *,
        hz: float | None = None,
        inputs: Mapping[str, Any] | None = None,
        actions: Mapping[str, Any] | None = None,
        allow: Sequence[Conversion] | None = None,
        session: Host | str | None = None,
        name: str = "controller",
        priority: str = "model",
        timeout: float | None = 10.0,
        publishes: Mapping[str, Any] | None = None,
    ) -> None:
        keywords = {"hz": hz, "inputs": inputs, "actions": actions, "allow": allow}
        given = [key for key, value in keywords.items() if value is not None]
        if spec is not None and given:
            raise TypeError(
                "Controller takes the controller spec as one dict or as keywords, not both: "
                f"drop {'=, '.join(given)}= or the dict"
            )
        if spec is None:
            if hz is None:
                raise TypeError(
                    "Controller needs hz= with inputs= or actions= (or the spec as one dict)"
                )
            if inputs is None and actions is None:
                raise TypeError("Controller needs inputs=, actions= or both")
            spec = {key: value for key, value in keywords.items() if value is not None}
        self._spec_json = _json(_lowered(spec))
        self._publishes_json = _json(publishes) if publishes else None
        self._address = None if session is None else _address(session)
        self._name = name
        self._priority = priority
        self._timeout = timeout
        self._native: V2Controller | None = None
        self._fields: dict[str, tuple[_Field, ...]] = {}
        self._server: EnvServer | None = None
        self._built_env: object = None

    @property
    def name(self) -> str:
        """The controller's participant id."""
        return self._name

    def __repr__(self) -> str:
        session = None if self._address is None else redact_address(self._address)
        return f"Controller({self._name!r}, session={session!r})"

    def bind(
        self,
        robot: str | SupportsResetStep | SupportsMake | None = None,
        *,
        under: str | None = None,
        at: Mapping[str, str] | None = None,
        names: Mapping[str, str] | None = None,
        allow: Sequence[Conversion] | None = None,
        timeout: float | None | Literal["controller"] = "controller",
        **captures: str,
    ) -> Self:
        """Attach, bind to ``robot``'s parts and declare the binding; returns the controller, to :meth:`run`.

        With no ``robot`` it binds the session's view of every robot, each
        under its name, so one controller drives several: its actions name
        their robot (``"at": "gimbal-1:servos"``).
        ``under`` scopes relative selectors, ``at`` overrides an entry's
        path, ``names={"entry": "positional"}`` binds joints by index,
        ``allow`` adds conversions for every entry, and keyword captures
        fill ``{name}`` segments. Raises :class:`BindingRefused` with the
        binder's explanation, at once; a robot that has not appeared yet is
        waited for, up to ``timeout`` (then ``TimeoutError``, naming it):
        ``"controller"`` (default) is the controller's, a number overrides it for
        this bind alone (:meth:`acquire` and a hand-back keep the controller's),
        ``None`` waits for as long as it takes.

        The robot's clock, as it declared it on joining, is the controller's
        (:attr:`clock`): a lockstep robot is bound alone, and a binding that
        names several robots, any of them lockstep, raises
        :class:`BindingRefused`. :attr:`binding` is the table bound.

        ``robot`` may also be an environment object: a Gymnasium environment,
        another object with ``reset()``, ``step()`` and its spaces, or an
        :class:`~rlmesh.EnvFactory`. The controller serves it in this process
        as the robot ``env``, in the controller's session or, without one, in
        a session of its own. :meth:`close` stops that server. Your
        environment stays open, and one built from a factory is closed.
        """
        if self._native is not None:
            raise SessionException(f"controller {self._name} is already bound")
        if isinstance(timeout, str) and timeout != "controller":
            raise ValueError(
                f'timeout={timeout!r}: give seconds, None or "controller" (its own)'
            )
        positional: list[str] = []
        for entry, mode in (names or {}).items():
            if mode != "positional":
                raise ValueError(
                    f'names={{{entry!r}: {mode!r}}}: only "positional" is an override; '
                    "joint name lists belong in the controller spec"
                )
            positional.append(entry)
        local = self._address is None and (robot is None or isinstance(robot, str))
        if robot is None or isinstance(robot, str):
            address, name = self._address or "", robot
        else:
            address, name = self._serve(robot), "env"
        try:
            self._native = V2Controller(
                address,
                self._name,
                self._spec_json,
                name,
                priority=self._priority,
                under=under,
                at=dict(at or {}),
                positional=positional,
                allow=list(allow or ()),
                captures=dict(captures),
                timeout_s=self._timeout if timeout == "controller" else timeout,
                wait_timeout_s=self._timeout,
                publishes_json=self._publishes_json,
            )
        except BaseException as err:
            self._release()
            if local and isinstance(err, TimeoutError):
                raise TimeoutError(
                    f"{err}; the controller joined the local session, so give "
                    "it session= when its robots are in another"
                ) from err
            raise
        self._fields = {
            cast("str", part["path"]): _fields(
                cast("list[tuple[str, str, list[int]]]", part["fields"])
            )
            for part in self._native.published_parts()
        }
        return self

    def _serve(self, target: object) -> str:
        """Serve the environment ``target`` as robot ``env`` and return its session's address."""
        from .._models._connect import (
            classify_env_target,
            factory_env,
            local_edition,
            serve_local,
        )

        refusal = TypeError(
            "bind() takes a robot's name or an environment object, not "
            f"{type(target).__name__}: for a served environment, give the "
            "controller its session= and bind its name"
        )
        try:
            kind, payload = classify_env_target(target)
        except TypeError:
            raise refusal from None
        if kind not in ("env", "factory"):
            raise refusal
        session = run_session(None) if self._address is None else self._address
        env = payload
        if kind == "factory":
            env = self._built_env = factory_env(payload)
        try:
            self._server = serve_local(
                env, _participant(session, "env"), local_edition(payload)
            )
        except BaseException:
            self._release()
            raise
        return session

    def _release(self) -> None:
        from .._models._connect import shutdown_env

        server, self._server = self._server, None
        env, self._built_env = self._built_env, None
        try:
            if server is not None:
                server.shutdown()
        finally:
            if env is not None:
                shutdown_env(env)

    def publish(
        self,
        path: str,
        value: object = None,
        /,
        *,
        capture_ns: int | None = None,
        **fields: object,
    ) -> int | None:
        """Publish one sample of one of the controller's own parts (``publishes``), after :meth:`bind`.

        Takes values the way :meth:`Part.publish` does, and never blocks
        on the network. Returns the sample's seq, or ``None`` when it was
        coalesced.
        """
        native = self._bound()
        if not self._fields:
            raise ValueError(
                f"controller {self._name} publishes nothing: pass publishes="
            )
        buffers = _sample(self._name, self._fields, path, value, fields)
        return native.publish(path, buffers, capture_ns)

    def _bound(self) -> V2Controller:
        if self._native is None:
            raise SessionException(
                f"controller {self._name} is not bound: call bind() first"
            )
        return self._native

    @property
    def binding(self) -> BindingTable:
        """The binding table in force (after :meth:`bind`): after a ``rebound`` event, the new one."""
        return BindingTable(self._bound())

    @property
    def clock(self) -> Clock:
        """The bound robot's clock (after :meth:`bind`), which :meth:`run` follows."""
        return Clock(self._bound().clock)

    def observe(self) -> Observation:
        """A controller start now; raises :class:`StartSkipped` when one is skipped."""
        return Observation(self._bound().observe())

    def send(
        self, actions: Mapping[str, Any], observation: Observation
    ) -> dict[str, int | None]:
        """Send one timed chunk per action entry, computed from ``observation``.

        ``actions`` maps each action entry to its ``[chunk, ...]`` array
        (or a dict of arrays). Returns each entry's chunk seq, or ``None``
        when this controller does not hold the part's lease.
        """
        native = observation._native  # pyright: ignore[reportPrivateUsage]
        return self._bound().send(_actions(actions), native)

    def acquire(self) -> dict[str, int]:
        """Take the binding's leases now (preempting a lower class), then keep them.

        Waits, up to the controller's ``timeout``, for the host to measure the
        clocks an edge needs, so a chunk sent right after is not rejected
        (``TimeoutError`` naming whose is missing). Returns the lease token
        per part, keyed ``robot:path`` (``{"ur10e:arm": token}``); raises :class:`SessionRefused` (``status`` ``LEASE_BUSY``,
        ``GROUP_BUSY``, ``NOT_READY``, ...) when they cannot be granted.
        """
        return dict(self._bound().acquire())

    def release(self, *, to: str | None = None) -> list[HandBack] | None:
        """Give the leases back; they are not re-requested until acquire() or run().

        ``to="model"`` hands them back to the model this controller took the
        parts from (an operator letting go of a robot it took over by
        :meth:`acquire`): that controller resumes those parts, and only those,
        as if its own :meth:`resume` had been called, and reports a
        ``handed_back`` event. A plain release leaves it parked. The hand-back
        waits, up to the controller's ``timeout``, for the model to hold the parts
        again, and returns one dict per controller handed back to: ``to`` (its
        name), ``parts`` (``robot:path``) and ``taken`` (whether it held them
        again in time).

        Between the release and the model's first chunk the robot does what it
        does after any release: a position part holds its last target, any
        other runs its safe behaviour, for at most the part's ``hold_max``;
        the model's new lease then holds it, untimed, until its first chunk.

        Raises :class:`SessionRefused`, releasing nothing, when a part was taken
        from nobody (no model is parked on it) or from another class, when
        its robot is held (a hand-back never clears a hold), when the model's
        process or the session host is too old to resume on a hand-back
        (``status`` ``INCOMPATIBLE``), or when this controller holds nothing.
        """
        native = self._bound()
        if to is None:
            native.release()
            return None
        return cast("list[HandBack] | None", native.release(to))

    @property
    def holds(self) -> bool:
        """Whether this controller holds every lease its binding commands."""
        return self._bound().holds()

    def run(
        self,
        predict: Predict,
        *,
        duration: float | None = None,
        mode: RunMode = RunMode.COMMAND,
        on_step: Callable[[Step], object] | None = None,
        resume: Resume | None = None,
        episodes: int | None = None,
        seed: int | None = None,
    ) -> RunStats:
        """Run the controller on this thread, on its robot's clock; returns the run's counters (:meth:`stats`).

        ``predict(obs)`` gets each start's observation and returns one
        ``[chunk, ...]`` array (or a dict of arrays) per action entry. A
        ``predict`` with two required positional parameters is called as
        ``predict(obs, controller)``, with this controller (to :meth:`publish` from
        inside it); any other with one. The choice is made once, when the
        run starts. If ``predict`` raises, the controller stops commanding,
        releases its leases and the exception propagates. ``on_step(step)``,
        if given, is called after each completed start with a :class:`Step`:
        the actions as the robot receives them, marked ``shadow`` or with
        their chunk seqs; if it raises, the run ends as when ``predict``
        raises.

        The two clocks take different settings, and each raises
        ``ValueError`` at once for the other's: ``duration``, ``mode`` and
        ``resume`` are the wall clock's, ``episodes`` and ``seed`` lockstep's.

        **Lockstep** (:attr:`clock` is ``Clock.LOCKSTEP``): runs ``episodes``
        episodes (default 1), each from the robot's reset, until it ends or
        :meth:`stop`. ``seed`` is a base seed: each episode's reset seed is
        derived from it, the robot and the episode's number exactly as
        ``Model.run_routes(..., base_seed=)`` derives it, so the same seed
        runs the same episodes through either. An env that declared the ``trial_index``
        reset option gets each episode's 0-based ordinal in it, as
        ``Model.run`` sends it. One ``predict`` per chunk: a chunk of H
        actions is H steps, their rewards summed. The controller's action rate
        sets the session time a step stands for, so ``obs.age_ms`` and
        history windows keep their meaning; nothing waits on real time, and
        no input is ever stale or missing. Arming and the lease are taken
        care of; ``mode=RunMode.SHADOW`` and ``resume`` raise. The result
        has ``clock`` ``"lockstep"``, ``starts``, ``chunks_sent`` and
        ``episodes``: one ``{"return", "steps", "terminated", "truncated"}``
        per episode.

        **Wall clock**: ``predict`` is called at most at the replan rate, one
        inference in flight; a start that falls while it runs is skipped,
        never queued. Leases are requested once the inputs are warm,
        re-requested after a lapse, a disarm or a re-arm, and released when
        the run returns. Stops after ``duration`` seconds or on
        :meth:`stop`; ``episodes`` and ``seed`` raise.

        A part a higher class takes (an operator preempting the controller) is
        parked: the controller does not take it back when the operator releases
        it or their process dies; the robot's part goes to its safe
        behaviour. A ``parked`` event names the part and who took it, starts
        are skipped as ``parked``, and :meth:`stats` lists it under
        ``parked``, until :meth:`resume` (from any thread) or the operator's
        ``release(to="model")`` hands it back (a ``handed_back`` event).
        ``resume=Resume.AUTO`` takes it back as soon as it is free
        (``Resume.MANUAL`` is the default). Raises :class:`SessionLost`
        (``reason`` ``robot_lost`` or ``host_lost``) when the robot's
        heartbeats lapse or the host is gone.

        On a session that is not armed it waits for an operator to arm it,
        commanding nothing: it warns once each time (a ``waiting_to_arm``
        event), and :meth:`stats` says so under ``waiting``.

        When an input's publisher goes away (an ``input_lost`` event) the
        starts that need it are skipped as ``publisher_gone``; when it comes
        back, restarts or declares its parts again, the controller binds again on
        its own (a ``rebound`` event) and keeps the leases it holds. A part
        that comes back as something the controller cannot read raises
        :class:`BindingRefused`, naming it and what changed.

        With ``mode=RunMode.SHADOW`` a start that cannot command (the session
        not armed, preempted, its robot held) still calls ``predict``, so its
        own published parts keep flowing and a failing model surfaces at
        once; its actions are converted and checked, and nothing is sent.
        The run commands from the first start whose inputs were read with a
        lease held, and says so on each change (``shadowing`` and
        ``commanding`` events). :meth:`stats` counts ``shadow_predictions``.
        """
        native = self._bound()
        if not isinstance(mode, RunMode):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"mode must be a RunMode, not {mode!r}")
        if resume is not None and not isinstance(resume, Resume):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"resume must be a Resume, not {resume!r}")

        if _arity(predict) == 2:
            two = cast(
                "Callable[[Observation, Controller], Mapping[str, Any]]", predict
            )

            def call(raw: V2Observation) -> dict[str, Any]:
                return _actions(two(Observation(raw), self))

        else:
            one = cast("Callable[[Observation], Mapping[str, Any]]", predict)

            def call(raw: V2Observation) -> dict[str, Any]:
                return _actions(one(Observation(raw)))

        def step(raw: dict[str, Any]) -> None:
            if on_step is not None:
                on_step(Step(raw))

        native.run(
            call,
            duration,
            mode.value,
            None if on_step is None else step,
            None if resume is None else resume.value,
            episodes,
            seed,
        )
        return self.stats()

    def stop(self) -> None:
        """Ask a :meth:`run` in progress (on another thread) to return."""
        self._bound().stop()

    def health(self, *, wait: bool = False, timeout: float | None = None) -> Health:
        """The session's live link health, as the host last published it (once a second).

        The first call subscribes (nothing is received or decoded before
        it) and waits for the host's first publication; later calls return
        the newest at once, and ``wait=True`` waits for the next one. Raises
        ``TimeoutError`` past ``timeout`` seconds (default: the object's
        ``timeout``).

        Returns ``epoch``, ``host_ns`` (the host's clock when it published)
        and ``links``: one dict per attached participant, keyed by its
        name, as the host measures it. Durations are in ms, as in
        :meth:`Controller.stats` and :meth:`Part.edge_stats`:

        - ``heartbeats``, ``rtt_ms`` (the latest heartbeat round trip;
          ``None`` before one), ``jitter_ms``, ``heartbeat_gap_max_ms``,
          ``last_heartbeat_age_ms``;
        - ``offset_ms`` and ``offset_error_ms``: its clock mapping, host
          minus participant, and the mapping's error bound (``None`` until
          mapped);
        - ``health``: what it reports of itself (``ok``, ``degraded``,
          ``unhealthy``, ``unknown``);
        - robots: ``last_chunk_accepted`` and ``last_chunk_applied`` (the
          newest chunk seq, 0 for none), ``queue_depth``, ``rejected`` and
          ``rejected_by`` (chunks refused since it attached, by reason, as
          :meth:`Part.edge_stats` names them), ``clock_refused`` (one dict
          per part refusing for a clock error: ``part``, ``participant``,
          ``error_ms``, ``bound_ms``);
        - ``published``: per part it publishes (``robot:path``), samples
          ``published`` and ``coalesced``; ``last_seq_seen``: the newest seq
          it received per part it reads;
        - ``run``: a bound controller's counters from its latest report
          (``starts``, ``completions``, ``skipped`` by reason,
          ``chunks_sent``, ``pending_ms``, ``latency_p50_ms``,
          ``latency_p99_ms``, ``drifting``), else ``None``.
        """
        limit = self._timeout if timeout is None else timeout
        return cast("Health", self._bound().health(wait, limit))

    def resume(self) -> list[str]:
        """Hand the parts a higher class took back to this controller; returns them (``robot:path``).

        Safe to call from any thread while :meth:`run` is in progress on
        another. The controller asks for them again: at once when they are free,
        or once their holder lets go.
        """
        return self._bound().resume()

    def stats(self) -> RunStats:
        """The latest run's counters, its ``clock`` saying which: see :meth:`run` for a lockstep run's.

        On the wall clock: starts, completions, skips by reason, chunks sent
        and latency.

        ``aligned_to`` names the input whose publication the starts are
        phased just after (wall clock), ``phase_offset_ms`` how far.
        ``clock_refused`` says, per leased part whose edge refuses this
        controller's chunks for its clock, the measured error and the bound.
        ``waiting`` says what the controller waits for before it can command
        (the session not armed), or is ``None``. ``shadow_predictions``
        counts the starts a shadow run predicted without a lease; they are
        not ``no_lease`` skips. ``parked`` lists the parts a higher class
        took, ``robot:path``, kept from the controller until :meth:`resume` or a
        hand-back. ``inputs`` has one row per input bound to a part:
        ``entry``, ``part``, and the samples ``received`` and ``lost`` (seq
        gaps: dropped on the way) since the controller was last bound. An input
        that takes every sample (a window) also logs a warning when it
        loses some, at most every few seconds.
        """
        return cast("RunStats", self._bound().stats())

    @property
    def held(self) -> list[Held]:
        """Every robot held until re-armed by name: ``robot``, ``reason``, ``detail``, ``at_ns``, ``message``."""
        return cast("list[Held]", self._bound().held)

    def events(self) -> list[Event]:
        """Take the events reported so far: ``rate_drift``, ``inference_pending``, ``robot_held``, ``clock_refused``, ``waiting_to_arm``, ``shadowing``, ``commanding``, ``input_lost`` (with ``part``), ``rebound`` (with ``parts``), ``parked`` and ``handed_back`` (with ``part`` and ``by``)."""
        return cast("list[Event]", self._bound().events())

    def close(self) -> None:
        """Release the leases and detach, and stop the environment :meth:`bind` served."""
        try:
            if self._native is not None:
                self._native.close()
        finally:
            self._release()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        _close_leaving(self.close, exc)


class SessionRecorder:
    """An MCAP recording of the session, attached as an observer.

    Records every robot's streams (``/{robot}/{path}``, with the edge's
    ``/{robot}/{path}/_applied``), every action chunk sent to an edge
    (``/{robot}/{path}/_chunks``), the authority and binding changes
    (``/_session/authority``, ``/_session/bindings``) and the host's health
    (``/_session/health``: every link, edge refusal and observer report),
    each envelope as it travelled. It declares no delivery contract: a stream a controller reads at
    ``latest@R`` is recorded at the rate it is published. Use it as a
    context manager, or :meth:`close` to finish the file.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        session: Host | str,
        name: str = "recorder",
        timeout: float = 10.0,
    ) -> None:
        self._native = V2Recorder(_address(session), os.fspath(path), name, timeout)
        self.stats: dict[str, Any] | None = None

    @property
    def path(self) -> str:
        """The MCAP file."""
        return self._native.path

    def close(self) -> dict[str, Any] | None:
        """Finish the file; returns ``messages``, ``channels``, ``bytes`` (also kept in ``stats``)."""
        stats = self._native.close()
        if stats is not None:
            self.stats = stats
        return self.stats

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        _close_leaving(self.close, exc)


def read_recording(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a recording back: messages per topic, time ordering, the lease timeline.

    ``topics`` maps each topic to its ``schema``, ``messages``,
    ``log_time_monotonic``, ``publish_time_monotonic`` and ``undecodable``
    count; ``leases`` lists every lease change (``part``, ``holder``,
    ``priority``, ``token``) in order.
    """
    return V2Recorder.read(os.fspath(path))


class Rate:
    """A fixed-rate loop timer on ``time.monotonic_ns()`` (a robot's control loop).

    :meth:`sleep` waits for the next period with the GIL released; a call
    more than a period late skips the missed periods instead of bursting.
    """

    __slots__ = ("_native",)

    def __init__(self, hz: float) -> None:
        self._native = V2Rate(hz)

    def sleep(self) -> int:
        """Wait for the next period; returns how late this call was, in ns."""
        return self._native.sleep()

    @property
    def missed(self) -> int:
        """Periods skipped so far."""
        return self._native.missed


def drive(
    spec: Mapping[str, Any],
    robot: str | None,
    predict: Predict,
    *,
    session: Host | str,
    name: str = "controller",
    priority: str = "model",
    under: str | None = None,
    at: Mapping[str, str] | None = None,
    names: Mapping[str, str] | None = None,
    allow: Sequence[Conversion] | None = None,
    duration: float | None = None,
    mode: RunMode = RunMode.COMMAND,
    on_step: Callable[[Step], object] | None = None,
    timeout: float | None = 10.0,
    publishes: Mapping[str, Any] | None = None,
    resume: Resume | None = None,
    episodes: int | None = None,
    seed: int | None = None,
    **captures: str,
) -> RunStats:
    """Bind a controller of ``spec`` to ``robot`` (``None``: every robot's view) and drive it with ``predict`` on its clock.

    Shorthand for :class:`Controller` + :meth:`Controller.bind` + :meth:`Controller.run`;
    ``predict`` may take the controller as its second argument, and the run
    takes ``duration`` on the wall clock or ``episodes`` and ``seed`` in
    lockstep, as for :meth:`Controller.run`.
    It keeps no handle: a part a higher class took stays parked for the
    rest of the run unless ``resume=Resume.AUTO``; use :class:`Controller` to
    :meth:`Controller.resume` one.
    """
    with Controller(
        spec,
        session=session,
        name=name,
        priority=priority,
        timeout=timeout,
        publishes=publishes,
    ) as p:
        p.bind(
            robot,
            under=under,
            at=at,
            names=names,
            allow=allow,
            timeout=timeout,
            **captures,
        )
        return p.run(
            predict,
            duration=duration,
            mode=mode,
            on_step=on_step,
            resume=resume,
            episodes=episodes,
            seed=seed,
        )
