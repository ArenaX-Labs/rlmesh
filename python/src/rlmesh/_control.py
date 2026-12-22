"""``Robot.control``: a control loop that leaves no motor on its last command."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from types import FrameType, TracebackType
from typing import TYPE_CHECKING, Any

from ._rlmesh import RLMeshException, SessionException, hold_signals, stop_serves

if TYPE_CHECKING:
    from typing_extensions import Self

    from .realtime._robot import Robot

_log = logging.getLogger("rlmesh")

#: How long a safe function may take.
_LIMIT_S = 1.0
#: How often the guard looks whether the program is over.
_LOOK_S = 0.1


class UnsafeError(RLMeshException):
    """A part's safe function failed, or did not return within 1 s: the part may still be moving.

    The message names the part. The robot is e-stopped, so nobody can
    command it until this program calls ``clear_estop()``.
    """

    __module__ = "rlmesh"


def _outside(function: Callable[..., object], *args: object) -> None:
    """Call what may take long, holding no lock: a signal is not held back meanwhile."""
    function(*args)


def _text(error: Exception) -> str:
    try:
        return str(error) or type(error).__name__
    except Exception:
        return type(error).__name__


class _Signals:
    """Holds a signal back while this module runs, so that it cannot cut a stop short.

    It reaches the program's own handler, or Python's, as soon as this module
    is done. SIGTERM and SIGHUP end the program as ``sys.exit`` does, unless
    the program handles them.
    """

    def __init__(self) -> None:
        #: The blocks open in the main thread, which alone gets signals.
        self._open: list[Control] = []
        #: The program's handlers of each signal, the newest last.
        self._handlers: dict[int, list[Any]] = {}
        self._pending: list[int] = []
        self._running: set[int] = set()

    def take(self, control: Control) -> None:
        """Handle signals for ``control`` too, and heed what handlers the program has by now."""
        if threading.current_thread() is not threading.main_thread():
            return
        if control not in self._open:
            self._open.append(control)
            if len(self._open) == 1:
                hold_signals(True)
        for name in ("SIGINT", "SIGTERM", "SIGHUP"):
            signum = getattr(signal, name, None)
            handler = None if signum is None else signal.getsignal(signum)
            if signum is None or handler == self._on_signal:
                continue
            if callable(handler) or (name != "SIGINT" and handler is signal.SIG_DFL):
                known = self._handlers.setdefault(signum, [])
                if handler in known:
                    known.remove(handler)
                known.append(handler)
                signal.signal(signum, self._on_signal)

    def give_back(self, control: Control) -> None:
        """Handle no more for ``control``, and let through what was held back."""
        if control not in self._open:
            return
        self._open.remove(control)
        if not self._open:
            for signum, handlers in self._handlers.items():
                if signal.getsignal(signum) == self._on_signal:
                    signal.signal(signum, handlers[-1])
            hold_signals(False)
        try:
            self.deliver()
        finally:
            if not self._open:
                # One the program installed in the block may still call this module's.
                for handlers in self._handlers.values():
                    del handlers[1:]

    def deliver(self) -> None:
        """Let through what was held back. What the handlers raise comes out last."""
        raised: BaseException | None = None
        if threading.current_thread() is threading.main_thread():
            while self._pending:
                try:
                    self._forward(self._pending.pop(0), None)
                except BaseException as error:
                    if not isinstance(raised, SystemExit):
                        raised = error
        if raised is not None:
            raise raised

    def _on_signal(self, signum: int, frame: FrameType | None) -> None:
        inside, ending = frame, False
        while inside is not None and inside.f_code is not _outside.__code__:
            if inside.f_code.co_filename == _outside.__code__.co_filename:
                self._pending.append(signum)
                return
            if inside.f_code is _SHUTDOWN:
                # Python is ending, and after this signal it waits for no guard.
                for control in self._open:
                    control._finish(again=False)  # pyright: ignore[reportPrivateUsage]
                ending = True
                break
            inside = inside.f_back
        # Its own handler may call this one, for the handler before it. That is no new signal.
        if signum in self._running and frame is sys._getframe(1):  # pyright: ignore[reportPrivateUsage]
            self._pending.append(signum)
            return
        try:
            self._forward(signum, frame)
        finally:
            if ending:
                self.deliver()

    def _forward(self, signum: int, frame: FrameType | None) -> None:
        handlers = self._handlers[signum]
        handler = handlers.pop() if handlers else signal.SIG_DFL
        self._running.add(signum)
        # A serve in another thread left these to this module. Any other stops it by ending the
        # program, unless the program handles it.
        if signum in (signal.SIGINT, signal.SIGTERM) or not callable(handler):
            stop_serves(signal.Signals(signum).name.lower())
        try:
            if callable(handler):
                _outside(handler, signum, frame)
            elif signum == signal.SIGINT:
                raise KeyboardInterrupt
            else:
                raise SystemExit(128 + signum)
        finally:
            self._running.discard(signum)
            handlers.append(handler)


_signals = _Signals()
_SHUTDOWN = getattr(getattr(threading, "_shutdown", None), "__code__", None)


class Control:
    """What ``Robot.control`` returns: ``with`` it, and loop over it."""

    def __init__(
        self,
        robot: Robot[Any],
        safe: Mapping[str, Callable[[], object]],
        commanded: Iterable[str],
        read: Callable[[Any], Any],
    ) -> None:
        commanded = sorted(commanded)
        if not commanded:
            raise TypeError(f"{robot.name} has no commanded part to control")
        for path in commanded:
            if path not in safe:
                raise TypeError(f"control needs a function that makes {path!r} safe")
        for path, stop in safe.items():
            if path not in commanded:
                raise TypeError(f"{robot.name} has no commanded part {path!r}")
            if not callable(stop):
                raise TypeError(f"{path}: {stop!r} is not a function")
            if inspect.iscoroutinefunction(stop) or inspect.iscoroutinefunction(
                type(stop).__call__
            ):
                raise TypeError(
                    f"{path}: an async function cannot make a part safe, because it must "
                    "also run when the event loop hangs or is over; give a plain function"
                )
        self._robot = robot
        self._safe = dict(safe)
        self._read = read
        #: Held by whichever thread is making parts safe or asking what is due.
        self._turn = threading.Lock()
        self._over: threading.Event | None = None

    def __enter__(self) -> Self:
        robot = self._robot
        other = robot._control  # pyright: ignore[reportPrivateUsage]
        if self._over is not None or (other is not None and not other._ended()):
            raise RuntimeError(f"robot {robot.name} already has a control loop")
        native = self._native = robot._live  # pyright: ignore[reportPrivateUsage]
        commands: dict[str, dict[str, Any]] = {
            part["path"]: part["command"] for part in native.parts() if part["command"]
        }
        self._groups: dict[str, list[str]] = {}
        for path in self._safe:
            group = commands[path]["group"]
            self._groups.setdefault(f"group {group}" if group else path, []).append(
                path
            )
        self._hold = {p: max(c["hold_max_s"], 0.01) for p, c in commands.items()}
        self._period = 1 / max(c["control_hz"] for c in commands.values())
        #: When the next tick starts, and when the loop is expected back.
        self._next = self._expected = time.monotonic()
        #: When the guard last made each part safe since the loop was here.
        self._late: dict[str, float] = {}
        self._unsafe: dict[str, Exception] = {}
        self._told = 0
        #: Safe functions that did not return in time.
        self._hung: dict[str, threading.Thread] = {}
        self._done = False
        self._over = threading.Event()
        self._thread = threading.current_thread()
        robot._control = self  # pyright: ignore[reportPrivateUsage]
        try:
            _signals.take(self)
            # Not a daemon: Python waits for it, so a program that ends some other way is covered.
            threading.Thread(
                target=self._guard,
                args=(self._over,),
                name="rlmesh-guard",
                daemon=False,
            ).start()
            _signals.deliver()
        except BaseException:
            self._over.set()
            _signals.give_back(self)
            raise
        return self

    def __iter__(self) -> Self:
        return self

    def __aiter__(self) -> Self:
        return self

    def __next__(self) -> dict[str, Any]:
        if self._ended():
            raise StopIteration
        _outside(time.sleep, self._wait_s())
        return self._tick()

    async def __anext__(self) -> dict[str, Any]:
        if self._ended():
            raise StopAsyncIteration
        await asyncio.sleep(self._wait_s())
        return self._tick()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        _signals.take(self)
        self._finish()
        try:
            _signals.give_back(self)
        except BaseException as interrupt:
            if len(self._unsafe) == self._told:
                raise
            exc = interrupt
        if len(self._unsafe) > self._told:
            raise self._error() from (exc or next(iter(self._unsafe.values())))

    def _finish(self, *, again: bool = True) -> None:
        """End the loop, and make safe what it left standing. ``again``: also if that was done."""
        assert self._over is not None
        with self._turn:
            # At Python's very end no other thread runs, not even one the driver may need.
            if self._done and (not again or sys.is_finalizing()):
                return
            self._done = True
            self._over.set()
            self._make_safe([*self._native.standing(), *self._unsafe], back=True)

    def _ended(self) -> bool:
        if self._over is None:
            raise TypeError("use it as `with robot.control(...) as ticks:`")
        return self._over.is_set()

    def _wait_s(self) -> float:
        """How long until the next tick. A late one starts now, and the missed ones are skipped."""
        now = time.monotonic()
        if self._late:
            self._next = now
            return 0.0
        self._expected = self._next = max(self._next + self._period, now)
        return self._next - now

    def _tick(self) -> dict[str, Any]:
        commands: dict[str, Any] = {}
        handovers: list[tuple[str, tuple[str, str, str]]] = []
        native = self._native
        with self._turn:
            if self._ended():
                return commands
            standing = native.standing()
            late, away = sorted(self._late), time.monotonic() - self._expected
            if late:
                self._late.clear()
                # What the loop did last, after the guard's stop, may have been a command.
                self._make_safe([*standing, *self._unsafe], back=True)
            for members in self._groups.values() if not self._unsafe else ():
                due = native.due(members[0])
                if due is None:
                    continue
                if due.handover is not None:
                    self._make_safe([due.handover[1]])
                    handovers.append((members[0], due.handover))
                elif due.safe is not None:
                    self._make_safe(path for path in members if path in standing)
                elif due.fields is not None:
                    commands[due.path] = self._read(due)
            self._expected = time.monotonic()
        for member, handover in handovers:
            on_handover = self._robot._on_handover  # pyright: ignore[reportPrivateUsage]
            if on_handover is not None:
                _outside(on_handover, *handover)
            native.handover_done(member)
        if late:
            _outside(
                _log.warning,
                "the control loop is back after %.0f ms, in which %s was made safe",
                away * 1e3,
                ", ".join(late),
            )
        if self._unsafe:
            self._told = len(self._unsafe)
            raise self._error() from next(iter(self._unsafe.values()))
        _signals.deliver()
        if self._late:
            return {}  # A handover took so long that the guard made parts safe meanwhile.
        self._expected = time.monotonic()
        return commands

    def _make_safe(self, paths: Iterable[str], *, back: bool = False) -> None:
        """Run the safe functions of ``paths`` in the order they were given, and failed ones again.

        ``back`` says that the loop does nothing meanwhile. Then one that hung
        may finish first, and runs again: the loop may have undone what it did.
        """
        paths = set(paths)
        stuck = {path for path, thread in self._hung.items() if thread.is_alive()}
        failed = [path for path in self._safe if path in paths]
        errors: dict[str, Exception] = {}
        for last in (False, True):
            errors = {}
            for path in failed:
                patience_s = _LIMIT_S if last and back and path in stuck else 0.0
                if error := self._stop(path, patience_s):
                    errors[path] = error
            failed = list(errors)
        if not errors:
            return
        self._unsafe.update(errors)
        with contextlib.suppress(SessionException):
            self._robot.estop(f"{', '.join(errors)} may still be moving")

    def _stop(self, path: str, patience_s: float) -> Exception | None:
        """Run a safe function on a thread no signal interrupts, and return what went wrong."""
        hung = TimeoutError(f"it has not returned after {_LIMIT_S:g} s")
        if path in self._hung:
            self._hung[path].join(patience_s)
            if self._hung[path].is_alive():
                return hung
        errors: list[Exception] = []

        def run() -> None:
            try:
                if inspect.isawaitable(self._safe[path]()):
                    raise TypeError(
                        "it returned something to await, which nothing awaits"
                    )
            except BaseException as error:
                errors.append(
                    error if isinstance(error, Exception) else RuntimeError(repr(error))
                )

        if sys.is_finalizing():  # No other thread runs any more.
            run()
            return errors[0] if errors else None
        # A daemon, so that one that never returns does not keep the program alive.
        thread = threading.Thread(target=run, name=f"rlmesh-safe-{path}", daemon=True)
        try:
            thread.start()
        except RuntimeError:  # No thread to be had: stopping here is better than not.
            run()
        else:
            thread.join(_LIMIT_S)
        if thread.is_alive():
            self._hung[path] = thread
            return hung
        return errors[0] if errors else None

    def _error(self) -> UnsafeError:
        why = "; ".join(
            f"{path} may still be moving: its safe function failed ({_text(error)})"
            for path, error in self._unsafe.items()
        )
        return UnsafeError(why)

    def _guard(self, over: threading.Event) -> None:
        """Make safe what the loop left standing: when it is not back in time, or is gone."""
        wait = 0.0
        while not over.wait(wait):
            if self._gone():
                over.set()
                # A thread the program leaves behind ends its loop itself, if it comes back.
                self._thread.join(_LOOK_S)
                self._finish()
                self._warn("the program ended inside its control loop")
                return
            known = bool(self._late), len(self._unsafe)
            with self._turn:
                late = [p for p in self._native.standing() if self._overdue_s(p) >= 0]
                if late and not over.is_set():
                    # Again and again: whatever the loop still does may command the part.
                    self._make_safe(late)
                    self._late.update(dict.fromkeys(late, time.monotonic()))
                ahead = [-by for p in self._hold if (by := self._overdue_s(p)) < 0]
            if late and known != (True, len(self._unsafe)):
                self._warn(f"the control loop is late: {', '.join(late)} was made safe")
            wait = min([_LOOK_S, *ahead])

    def _overdue_s(self, path: str) -> float:
        since = max(self._expected, self._late.get(path, 0.0))
        return time.monotonic() - since - self._hold[path]

    def _warn(self, message: str) -> None:
        """Log beside the guard, which a blocked terminal must not stop."""
        if self._unsafe:
            message = f"{message}; {self._error()}"
        with contextlib.suppress(RuntimeError):
            writer = threading.Thread(target=_log.warning, args=(message,), daemon=True)
            writer.start()
            writer.join(_LOOK_S)

    def _gone(self) -> bool:
        """Whether the program is over although nothing left the block."""
        main = threading.main_thread()
        return not self._thread.is_alive() or (
            self._thread.daemon and not main.is_alive()
        )
