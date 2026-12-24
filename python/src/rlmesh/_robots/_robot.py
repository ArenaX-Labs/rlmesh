from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from types import TracebackType
from typing import TYPE_CHECKING, Any, ClassVar, Generic, cast

from .._client._endpoint import redact_address
from .._control import Control
from .._rlmesh import SessionException, V2Due, V2Robot
from .._value_conversion import ValueBridge, identity_bridge
from ..types import EdgeStats, Health, Held
from . import _parts
from ._host import (
    Host,
    _address,  # pyright: ignore[reportPrivateUsage]
    _close_leaving,  # pyright: ignore[reportPrivateUsage]
)
from ._values import (
    ArrayT,
    _Field,  # pyright: ignore[reportPrivateUsage]
    _fields,  # pyright: ignore[reportPrivateUsage]
    _json,  # pyright: ignore[reportPrivateUsage]
    _sample,  # pyright: ignore[reportPrivateUsage]
)

if TYPE_CHECKING:
    from typing_extensions import Self


class Tick(Generic[ArrayT]):
    """One control tick of a commanded part: :attr:`Part.tick`, set by :meth:`Part.due`.

    ``mode`` is ``driving``, ``hold``, ``safe``, ``estop`` or ``idle``. ``value`` is the command to
    apply to ``path`` (one array, or a dict for a multi-field command), after validation and
    clamping; ``None`` when nothing is applied. ``safe`` names the declared safe behaviour to run
    now. ``handover`` is ``(group, from_path, to_path)`` on the tick a handover starts.
    ``lease_token``, ``chunk_seq`` and ``index`` name the chunk and action the command came from,
    ``based_on`` the samples it was computed from (``(path, seq_first, seq_last)``), ``received_ns``
    when the chunk arrived and ``slot_ns`` when this action's slot starts, by the robot's clock.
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

    def __init__(self, native: V2Due, bridge: ValueBridge = identity_bridge) -> None:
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
        self.value: ArrayT | dict[str, ArrayT] | None
        if fields is None:
            self.value = None
        elif len(fields) == 1:
            self.value = cast("ArrayT", bridge.decode(next(iter(fields.values()))))
        else:
            self.value = {
                name: cast("ArrayT", bridge.decode(tensor))
                for name, tensor in fields.items()
            }

    def __repr__(self) -> str:
        return f"Tick(path={self.path!r}, mode={self.mode!r}, value={self.value!r}, safe={self.safe!r})"


class Robot(Generic[ArrayT]):
    """One robot: its parts declared, published and commanded.

    :meth:`add` declares each part, a value from
    :mod:`~rlmesh.parts`, and returns its :class:`Part` handle.
    :meth:`connect` joins the session::

        robot = rlmesh.Robot("gimbal-1", session=host)
        servos = robot.add(
            "servos",
            parts.Joints(
                names=["pan", "tilt"],
                hz=50,
                command=parts.Command.POSITION,
                safe=parts.Safe.HOLD,
            ),
        )
        with robot.connect(), robot.control({"servos": hold_servos}) as ticks:
            for commands in ticks:
                if "servos" in commands:
                    write_servos(commands["servos"])
                servos.publish(read_servos())

    :meth:`control` makes every part safe however the loop ends. The host
    normalises the parts, and every commandable part gets an edge.
    ``on_handover(group, from_path, to_path)`` runs when a command group's
    lease moves between members (switch the device's control mode there, and
    stop the member it leaves); the group dispatches nothing until it
    returns. :meth:`control` makes the old member safe first. In a loop of
    your own its last command stands until the next tick, so give one to a
    group with a velocity or torque member.

    ``session`` is a :class:`Host` or its address. The default, ``""``,
    joins the local session or hosts it, by the hosting rule (:class:`Host`),
    so a program that names the robot alone (``"gimbal-1"``) finds it.

    When the host drops the robot (a network gap past its presence grace)
    it joins again on its own; meanwhile its edge holds, then goes safe.
    The first :meth:`Part.due` after it joined again asks for the safe
    behaviour of a part that was driven, even when a new command waits.
    The host has it wait for :meth:`rearm` unless ``rlmesh host --rearm-robots``.
    When another process joined under its name meanwhile, it does not take the
    name back: each part that was driven asks for its safe behaviour once.
    After that ``publish``, and a ``due`` with nothing to do, raise
    ``SessionException``.

    **Give a velocity or torque motor a hardware watchdog,** or a driver that
    stops it when commands stop: it keeps its last command until something
    gives it another. :meth:`control` says what it cannot stop. A loop of
    your own on :meth:`Part.due` stops nothing when it hangs or ends.

    Commands come out as read-only ``rlmesh.Tensor`` values. To get them as
    NumPy, Torch or JAX arrays, use the ``Robot`` of ``rlmesh.numpy``,
    ``rlmesh.torch`` or ``rlmesh.jax``. :meth:`Part.publish` takes any of
    these arrays, and lists of numbers.
    """

    _bridge: ClassVar[ValueBridge] = identity_bridge

    def __init__(
        self,
        name: str,
        *,
        session: Host | str = "",
        timeout: float = 10.0,
        on_handover: Callable[[str, str, str], None] | None = None,
    ) -> None:
        self._name = name
        self._address = _address(session)
        self._timeout = timeout
        self._on_handover = on_handover
        self._control: Control | None = None
        self._map: dict[str, dict[str, Any]] = {}
        self._native: V2Robot | None = None
        self._fields: dict[str, tuple[_Field, ...]] = {}
        self._kinds: dict[str, str] = {}
        self._commanded: set[str] = set()
        self._jpeg: set[str] = set()

    def add(self, path: str, part: Any) -> Part[ArrayT]:
        """Declare the part at ``path`` and return its handle, before :meth:`connect`.

        ``part`` is a value from :mod:`~rlmesh.parts`, or a mapping in the host's format (a map loaded
        from JSON).
        """
        if self._native is not None:
            raise SessionException(
                f"robot {self._name} is connected: add its parts before connect()"
            )
        if path in self._map:
            raise ValueError(f"{self._name} already has a part {path!r}")
        if isinstance(part, _parts._Part):  # pyright: ignore[reportPrivateUsage]
            entry = part._map()  # pyright: ignore[reportPrivateUsage]
        elif isinstance(part, Mapping):
            entry = dict(cast("Mapping[str, Any]", part))
        else:
            raise TypeError(
                f"{path}: a part from rlmesh.parts or a mapping, not {part!r}"
            )
        if entry.get("command") is not None and entry.get("safe") is None:
            raise ValueError(
                f"{path} takes commands: name its safe behaviour "
                "(safe=Safe.STOP, Safe.HOLD or Safe.custom(...))"
            )
        self._map[path] = entry
        self._kinds[path] = str(entry.get("kind", ""))
        if entry.get("command") is not None:
            self._commanded.add(path)
        return Part(self, path)

    def connect(self) -> Self:
        """Declare the parts and join the session. ``with robot.connect():`` closes it."""
        if self._native is not None:
            raise SessionException(f"robot {self._name} is already connected")
        moving = self._unattended_handovers()
        if moving:
            warnings.warn(
                f"{self._name}: {', '.join(moving)} keeps its last command until the "
                "tick after its group's lease moves to another member; pass on_handover= "
                "to stop it there, or loop with control(), which does",
                stacklevel=2,
            )
        self._native = V2Robot(
            self._address, self._name, _json(self._map), self._timeout
        )
        self._adopt()
        return self

    def _unattended_handovers(self) -> list[str]:
        """The parts of a shared group that keep moving through a handover nobody handles."""
        if self._on_handover is not None:
            return []
        groups = [part.get("group") for part in self._map.values()]
        return [
            path
            for path, part in self._map.items()
            if part.get("command") in ("velocity", "torque", "wrench")
            and part.get("group") is not None
            and groups.count(part["group"]) > 1
        ]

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
        """The robot's name in the session."""
        return self._name

    @property
    def address(self) -> str:
        """The robot's address, with its host's real port (after :meth:`connect`).

        It carries the session's key: a credential, as :attr:`Host.address` says.
        """
        return self._live.address

    def __repr__(self) -> str:
        if self._native is None:
            return f"Robot({self._name!r}, not connected)"
        return f"Robot({self._name!r}, address={redact_address(self.address)!r})"

    @property
    def parts(self) -> dict[str, str]:
        """Each part's kind, by path."""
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
        """Every robot held until it is re-armed by name."""
        return cast("list[Held]", self._live.held)

    def control(self, safe: Mapping[str, Callable[[], object]]) -> Control:
        """Run the robot's control loop, and make its parts safe when commands stop or it ends.

        ::

            with Bus("/dev/ttyACM0") as bus, robot.connect():
                with robot.control({"arm": bus.hold, "gripper": bus.release}) as ticks:
                    for commands in ticks:
                        if "arm" in commands:
                            bus.write_arm(commands["arm"])
                        if "gripper" in commands:
                            bus.write_gripper(commands["gripper"])
                        arm.publish(bus.read_arm())

        The driver's ``with`` goes outside, so that the driver is still open
        when a part has to stop. **What must happen for safety belongs in the
        safe function, not in closing the driver:** once the block has ended, a
        second signal can end the program before the driver has closed.

        Each tick gives the commands that are due, by path, within the parts'
        limits. A part that is not in them has nothing new to do. Ticks come
        at the highest control rate of the commanded parts, and a late one
        skips those it missed. In asyncio, write ``async for`` in the same
        plain ``with``.

        **Use the commands only within their own tick, and write them in the
        loop.** A program that keeps them, copies them or gives them to another
        thread can leave a motor on after an e-stop.

        **Look for each command right before you write it,** as above, or loop
        over ``commands.items()``. A stop may come while an earlier write of the
        same tick is under way. When you then look, the part is no longer there,
        and its safe function has run. Taking its command without looking raises
        ``KeyError``, which ends the block. Once the loop goes on to its next
        tick or ends, the commands of the last one are empty.

        ``safe`` has one function for each commanded part: what does its
        declared ``safe`` behaviour. It runs once each time commands stop (a
        disarm, a lost host), after which the loop goes on, and
        once when the block ends while a command stands, whatever ended it:
        ``break``, an exception, Ctrl-C, SIGTERM, SIGHUP, a cancelled task. The
        exception comes out unchanged afterwards. When another process took
        the robot's name, the loop raises ``SessionException``.
        A part you drove before the block is the block's from the start: if a
        Ctrl-C keeps the block from starting, its safe function runs too.

        An e-stop runs the function of every part, also of one that no command
        moved, and is confirmed for a part once its function has worked. So a
        safe function must be right to call on a part at rest, and more than
        once.

        **When the loop hangs,** for longer than the part's ``hold_max_ms``
        (100 ms by default), its safe function runs while the loop is still
        away, and again after each further ``hold_max_ms``. It runs once more
        when the loop is back, and then commands resume.
        This also happens to a loop that is only slow. So a safe function must
        work while your loop is inside the driver: give the driver a lock that
        no call holds for long, or stop the motor by another way.

        Safe functions run one at a time on a thread of their own, in the
        order you give them, and otherwise the loop waits for them. Put the
        most dangerous part first. Send the stop, and do not wait for the
        motor to stand still: after 1 s a function counts as hung and the next
        one runs. One that raises is called once more. If a part may still be
        moving, the robot is e-stopped, so that nobody can command it, and the
        block raises :class:`rlmesh.UnsafeError`, which names the part. The next
        block of this robot first runs that function again. So it does for a
        part that an earlier program of the robot's name, killed or lost, may
        have left moving.

        SIGTERM and SIGHUP end the program as ``sys.exit`` does, once the parts
        of every open loop are safe, in whichever thread a loop runs. If a
        driver hangs then, the next signal ends the program at once. A handler
        of your own gets its signal instead. So does that of a web server in
        the main thread: end the loop when the server shuts down. Many put the
        old handler back then and raise the signal again. That still waits for
        the parts if the loop was there before the server, and else it ends the
        program with a motor on its last command.

        **A signal handler of your own that ends the program has to end the loop
        too,** or the loop's thread has to be a daemon. Python waits for every
        other thread. If the handler only ends the main thread, as with
        ``sys.exit``, the loop drives on until the next signal. Let one flag end
        both, as the guide "Drive a robot" shows.

        A loop in a daemon thread ends when Python ends the program. Python
        first waits for the workers of a ``ThreadPoolExecutor``, and the loop
        drives until they are done. An exit hook that you register with
        ``atexit`` while a loop drives can run before its motors are stopped.
        Close your driver after the loop, not in an exit hook. RLMesh wakes the
        main thread at the program's end, and that can interrupt a system call
        of the driver's C library there once.

        To drive the robot home at the end, do it after the loop and before the
        program ends, in a ``finally``. A block that an exit hook enters ends at
        once.

        If the program gave SIGINT its default action, as Qt programs often do,
        a Ctrl-C ends it like SIGTERM: the parts are made safe first.

        **Press Ctrl-C once, and wait.** A second signal while the motors are
        being stopped can end the program with a motor on: the loop may be
        inside a write that lands after the stop. A motor that has to stop in
        every case needs a stop of its own, outside this program.

        **A write to the driver that takes longer than 1 s** may still land after
        the last stop when the program ends with its loop in a daemon thread,
        for which Python does not wait. Drive from an ordinary thread, or give
        the driver a shorter timeout.

        **Run the loop in the main thread if you can.** In another one, a
        Ctrl-C ends the loop at once, its parts safe, and the loop raises a
        ``KeyboardInterrupt`` that says so. It does that also when something in
        the main thread catches the one there. Enter ``control()`` again to go
        on, as long as the main thread runs. A thread that opens one block
        after the other by itself, and catches that error, goes on so too.
        To drive through a Ctrl-C, install a SIGINT handler of your own.
        For up to 0.1 s after you change it while a loop runs, a Ctrl-C may
        still miss the loop or end it by the old handler.
        A run of a model on a robot ends in the same way. If the main thread
        waits in one long call such as ``time.sleep``, or in ``asyncio.run``,
        when a SIGTERM comes, it ends as for Ctrl-C.

        **On Windows** there is no SIGTERM or SIGHUP: a program ended from
        outside is gone at once, and stops no motor. With the loop in another
        thread, Ctrl-C does nothing there while the main thread waits in
        ``Thread.join()`` or on a lock without a timeout, or once it is over.
        Let it wait in steps: ``while thread.is_alive(): thread.join(0.1)``.

        Nothing here can stop a motor after SIGKILL, SIGQUIT, ``os._exit``,
        ``os.execv``, a crash in native code or a power loss, while the process
        is frozen, or while a driver written in C hangs holding Python's lock.
        That takes a hardware watchdog. A ``multiprocessing`` child started by
        fork ends like ``os._exit`` up to Python 3.12: end its loop before it
        returns.
        """
        return Control(
            self, safe, self._commanded, lambda due: Tick(due, self._bridge).value
        )

    def arm(self) -> None:
        """DISARMED or SAFE to ARMED, in a fresh epoch; nothing when already armed.

        It clears no robot's hold: see :meth:`rearm`.
        """
        self._live.arm()

    def rearm(self, robot: str) -> None:
        """Let ``robot``, stopped on its own, take leases again.

        A robot that faulted, restarted, woke with its computer from sleep
        (seen on Linux only) or declared commandable parts while the session
        was armed is held until it is re-armed by name. The session must
        already be armed; a robot that is not held is left as it is.
        """
        self._live.rearm(robot)

    def disarm(self) -> None:
        """Back to DISARMED: nobody commands any more, and each part does its safe behaviour.

        A position part first holds its last target for its ``hold_max_ms``.
        This returns once the session's host has disarmed. A robot that hears
        nothing from the host at that moment follows its model until its lease
        runs out, up to 250 ms later by default.
        """
        self._live.disarm()

    def keep(self, label: str = "keep") -> None:
        """Ask the host to keep its recording of the last minutes as an incident named ``label``.

        At most every 5 s; a host that records nothing refuses it.
        """
        self._live.keep(label)

    def estop(self, reason: str = "estop") -> None:
        """Emergency stop, latched here with no network (any thread, a button handler too).

        The next :meth:`Part.due` purges every queue and asks for the safe
        behaviour (mode ``estop``), and the host is told in the background.
        Latched until :meth:`clear_estop`, also when this program joins the
        robot to another session. Then disarm and arm.

        It returns at once. To see that a part's loop has applied it, watch the
        ``estop`` ticks of ``part.edge_stats()["modes"]`` grow: the loop was
        told to make the part safe, and from the second on it came back from it.
        Whoever stops the whole session gets a confirmation. From
        :meth:`control` it means that the part's safe function worked, and from
        a loop of your own on :meth:`Part.due` only that the loop was told and
        came back.
        """
        self._live.estop(reason)

    def clear_estop(self, *, timeout: float = 2.0) -> bool:
        """Clear the e-stop latch here and at the host (after any unsent e-stop); then disarm and arm.

        The latch here clears at once. ``True`` when the host cleared its own
        too, ``False`` when it did not answer within ``timeout`` seconds: it
        may still hold the stop. Raises :class:`SessionRefused` when the host
        refuses, because someone else latched the stop: only they, or a robot
        on the host's own machine, clear it. This waits: a control loop calls
        :meth:`Part.due` first, or passes ``timeout=0`` to only ask.

        A robot that was away from its host waits for a disarm and an arm
        after it is back: one done while it was away does not count.
        """
        return self._live.clear_estop(timeout)

    def report_safe(self, reason: str) -> None:
        """Tell the host the robot fell back on its own (a device watchdog fired)."""
        self._live.report_safe(reason)

    def now_ns(self) -> int:
        """This robot's clock: ``time.monotonic_ns()``."""
        return self._live.now_ns()

    def health(self, *, wait: bool = False, timeout: float | None = None) -> Health:
        """The health of the session's links, as the host last published it (once a second)."""
        return cast(
            "Health",
            self._live.health(wait, self._timeout if timeout is None else timeout),
        )

    def close(self) -> None:
        """Detach from the session. Before :meth:`connect` it does nothing.

        A part that was driven asks for its safe behaviour on its next
        :meth:`Part.due`, for a loop still running in another thread; the
        call after that raises. A loop that has ended runs its safe
        behaviour itself. With :meth:`control`, it returns once every part is
        safe or its function has failed, also when the loop hangs.

        Make every part safe before you close, best with :meth:`control`. The
        host remembers a robot that left while a part may still move, and names
        it to whoever e-stops the session. It counts a part of a loop of your
        own on :meth:`Part.due` as moving when no tick came after its last
        safe tick, also if your program stopped it itself. A program that ends
        without closing its robot counts as lost, with every part that someone
        could command; ``with robot.connect():`` closes it for you.

        The host forgets a part once the robot is back and leaves after the
        part was made safe, which :meth:`control` does when it begins, or when
        the host itself restarts.
        """
        try:
            if self._native is not None:
                self._native.close()
        finally:
            if self._control is not None:
                self._control._robot_closed()  # pyright: ignore[reportPrivateUsage]

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        _close_leaving(self.close, exc)


class Part(Generic[ArrayT]):
    """One part of a :class:`Robot`: what :meth:`Robot.add` returns.

    Its calls work once the robot is connected. One the part cannot take, such as :meth:`due` on a
    part without a ``command``, raises ``TypeError``.
    """

    __slots__ = ("_robot", "path", "tick")

    def __init__(self, robot: Robot[ArrayT], path: str) -> None:
        self._robot = robot
        #: The part's path in its robot's map.
        self.path: str = path
        #: The last :meth:`due` call's tick (``None``: nothing to do, or no
        #: call yet).
        self.tick: Tick[ArrayT] | None = None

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

        The session is disarmed or e-stopped, nothing has driven the part
        for too long, the host was lost, or the robot was closed. A part
        that was driven always asks for it before :meth:`due` answers with
        nothing.
        """
        return self.tick is not None and self.tick.safe is not None

    def due(self) -> ArrayT | dict[str, ArrayT] | None:
        """Tick the part's edge yourself: the command to apply now, or ``None``.

        :meth:`Robot.control` does this for every part, and makes them safe.
        One array, or a dict for a multi-field command, after the edge's
        validation and clamping. Call it once per control tick, at the
        part's control rate: the call is the edge's tick, so its lateness is
        the robot's. With ``None``, :attr:`safe` says whether to run the safe
        behaviour. :attr:`tick` has the mode and timing.

        An e-stop of the session is told as done once you call this a second
        time during it: that says that your loop was told and came back, not
        that a motor stopped. :meth:`Robot.control` knows that, because it runs
        the safe function itself.

        Parts in one command ``group`` share an edge: call it on one of them
        per control tick. A command for another member comes back as
        ``None`` here, and :attr:`tick` names that member (``tick.path``)
        and holds its ``value``.
        """
        robot = self._robot
        native = robot._live  # pyright: ignore[reportPrivateUsage]
        self._commands("due")
        due = native.due(self.path)
        self.tick = None if due is None else Tick(due, robot._bridge)  # pyright: ignore[reportPrivateUsage]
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

        A single-field part takes the value itself (``camera.publish(frame)``), a multi-field part one
        keyword per field (``arm.publish(pos=q, vel=dq)``) or a dict. A value is an array of any
        framework, a buffer, or numbers. It is cast to the declared dtype under NumPy's ``same_kind`` rule
        and must have the declared element count. ``capture_ns`` is ``time.monotonic_ns()`` at capture,
        now by default.

        Returns the sample's seq, or ``None`` when it was coalesced or handed to the image encoder.
        """
        robot = self._robot
        native = robot._live  # pyright: ignore[reportPrivateUsage]
        values = _sample(
            robot.name,
            robot._fields,  # pyright: ignore[reportPrivateUsage]
            self.path,
            value,
            fields,
        )
        encode = robot._bridge.encode  # pyright: ignore[reportPrivateUsage]
        values = [encode(item) for item in values]
        return native.publish(self.path, values, capture_ns)

    def publish_jpeg(
        self, jpeg: bytes | bytearray | memoryview, /, *, capture_ns: int | None = None
    ) -> None:
        """Publish one frame already encoded as JPEG, sent as it is; never blocks on the network.

        For a camera part with ``encoding="jpeg"``. The frame must have the declared width and height.
        """
        robot = self._robot
        native = robot._live  # pyright: ignore[reportPrivateUsage]
        if self.path not in robot._jpeg:  # pyright: ignore[reportPrivateUsage]
            raise TypeError(
                f"{self.path} is not a camera declared encoding='jpeg': publish() its frames"
            )
        native.publish_jpeg(self.path, jpeg, capture_ns)

    def edge_stats(self) -> EdgeStats:
        """What the part's edge counted, as :class:`rlmesh.types.EdgeStats`.

        ``rejected_by`` counts refusals by reason, and ``clock_refused`` is set while a clock's error makes
        the edge refuse chunks. ``lost`` are gaps in the chunks' seqs under one lease, ``late_ms`` counts
        accepted chunks by lateness against their first slot, in buckets of ``[0, 1)``, ``[1, 2)``,
        ``[2, 4)`` ... ``[64, inf)`` ms, and ``gap_max_ms`` is the longest time between two accepted ones.
        """
        native = self._robot._live  # pyright: ignore[reportPrivateUsage]
        self._commands("edge_stats")
        return cast("EdgeStats", native.edge_stats(self.path))

    def _commands(self, call: str) -> None:
        if not self.commanded:
            raise TypeError(
                f"{self.path} takes no commands: {call}() is for a commanded part"
            )

    def __repr__(self) -> str:
        return f"Part({self._robot.name}:{self.path}, {self.kind})"
