"""``Robot.control``: a control loop that leaves no motor on its last command."""

from __future__ import annotations

import _thread
import asyncio
import contextlib
import inspect
import logging
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from functools import partial
from types import FrameType, TracebackType
from typing import TYPE_CHECKING, Any

from ._rlmesh import (
    RLMeshException,
    SessionException,
    ask_thread,
    end_at_next_signal,
    end_by_signal,
    hold_signals,
    raise_at_poll,
    stop_serves,
    take_signal,
    taken_signal,
    waits_for_poll,
)

if TYPE_CHECKING:
    from typing_extensions import Self

    from ._robots._robot import Robot

_log = logging.getLogger("rlmesh")

#: How long a safe function may take.
_LIMIT_S = 1.0
#: How often the guard looks whether the program is over.
_LOOK_S = 0.1
#: How long the end of the program waits for a loop that does not leave its block.
_CLOSE_S = 5.0


class UnsafeError(RLMeshException):
    """A part's safe function failed, or did not return within 1 s: the part may still be moving.

    The message names the part. The robot is e-stopped, so nobody can
    command it until this program calls ``clear_estop()``. Enter
    ``robot.control(...)`` again to retry: the block first runs the part's
    safe function again, and raises this again if it still fails. Until it
    worked, let a person stop the motor by its own switch.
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


_ENDING = [getattr(signal, n) for n in ("SIGTERM", "SIGHUP") if hasattr(signal, n)]
_SIGNALS = [signal.SIGINT, *_ENDING]


class _Signals:
    """Holds a signal back while this module runs, so that it cannot cut a stop short.

    It reaches the program's own handler, or Python's, as soon as this module
    is done. SIGTERM and SIGHUP end the program as ``sys.exit`` does, unless
    the program handles them. Python has no handlers from another thread than
    the main one: the guard of a block there looks for those two signals.
    """

    def __init__(self) -> None:
        #: The blocks open in the main thread, which alone gets signals.
        self._open: list[Control] = []
        #: Those open in any thread.
        self._loops: list[Control] = []
        #: Whether SIGTERM and SIGHUP are held for them.
        self._holds = False
        #: Whether the next one ends the program.
        self._ends = False
        self._lock = threading.Lock()
        #: What the program ends with, and whether the main thread knows.
        self.status: int | None = None
        self.told = threading.Event()
        self._noted = False
        #: The program's handlers of each signal, the newest last.
        self._handlers: dict[int, list[Any]] = {}
        self._pending: list[int] = []
        #: One that came to the main thread for the loops of other threads: a guard acts on it.
        self._kept: int | None = None
        self._running: set[int] = set()

    def take(self, control: Control) -> None:
        """Handle signals for ``control`` too, and heed what handlers the program has by now."""
        main = threading.current_thread() is threading.main_thread()
        with self._lock:
            if control not in self._loops:
                if not self._loops:
                    self._kept = None
                if main and self.told.is_set() and not self._loops:
                    self.status = None
                elif not main and self.status is not None:
                    _log.warning(
                        "no control loop starts: a signal is ending the program"
                    )
                    raise SystemExit(self.status)
                self._loops.append(control)
                if main:
                    self._open.append(control)
                if not self._holds:
                    self._hold(True)
        if not main:
            if not self._noted:
                self._noted = True
                _log.warning(
                    "robot.control() runs outside the main thread: SIGTERM and SIGHUP "
                    "still stop its parts, but Ctrl-C reaches only the main thread, "
                    "which has to end this loop"
                )
            ident = threading.main_thread().ident
            if ident is not None and threading.main_thread().is_alive():
                ask_thread(ident, self._install)
            return
        self._install()

    def _install(self) -> None:
        """Put this module's handler over the program's, in the main thread.

        For a loop in another thread only over Python's own: the program's
        handlers get their signals, and one that is put on and taken off again
        leaves this module's behind.
        """
        if not self._driving():
            return
        for signum in _SIGNALS:
            handler = signal.getsignal(signum)
            over = (
                callable(handler)
                if self._open
                else handler is signal.default_int_handler
            )
            if handler == self._on_signal:
                if self._open:  # A guard may have put the native one over it.
                    signal.signal(signum, handler)
            elif over or (handler is signal.SIG_DFL and signum != signal.SIGINT):
                known = self._handlers.setdefault(signum, [])
                if handler in known:
                    known.remove(handler)
                known.append(handler)
                signal.signal(signum, self._on_signal)

    def _driving(self) -> list[Control]:
        """The loops whose parts a signal still has to make safe."""
        return [control for control in self._loops if not control._stopped]  # pyright: ignore[reportPrivateUsage]

    def _hold(self, held: bool) -> None:
        self._holds, self._ends = held, False
        hold_signals(held)

    def give_back(self, control: Control) -> None:
        """Handle no more for ``control``, and let through what was held back."""
        with self._lock:
            if control not in self._loops:
                return
            self._loops.remove(control)
            if control in self._open:
                self._open.remove(control)
            main = threading.main_thread()
            restores = not self._loops and threading.current_thread() is main
            if restores:
                self._put_back()
            elif not self._loops and main.is_alive() and main.ident is not None:
                ask_thread(main.ident, self._restore)
            if not self._loops:
                if (
                    restores or not self._ends
                ):  # Else `_restore` does, if the program goes on.
                    self._hold(False)
                kept, self._kept = self._kept, None
                if kept is not None:
                    os.kill(os.getpid(), kept)
        try:
            self.deliver()
        finally:
            if restores:
                # One the program installed in the block may still call this module's.
                for handlers in self._handlers.values():
                    del handlers[1:]

    def _is_ours(self, signum: int) -> bool:
        """Whether nothing of the program's waits for ``signum``."""
        handler = signal.getsignal(signum)
        if handler == self._on_signal:
            newest = (self._handlers[signum] or [None])[-1]
            return signum not in self._running and not callable(newest)
        return handler is signal.SIG_DFL

    def _put_again(self, signum: int) -> None:
        signal.signal(signum, signal.getsignal(signum))

    def _put_back(self) -> None:
        for signum, handlers in self._handlers.items():
            if handlers and signal.getsignal(signum) == self._on_signal:
                signal.signal(signum, handlers[-1])

    def _restore(self) -> None:
        """Put the program's handlers back, in the main thread, which may be anywhere.

        Where it cannot, this module's stay and pass on what comes.
        """
        if not self._lock.acquire(blocking=False):
            return
        try:
            if not self._loops and not self._running:
                self._put_back()
                # A serve may have them by now.
                self._hold(False)
        finally:
            self._lock.release()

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
                for control in self._driving():
                    control._finish(again=False)  # pyright: ignore[reportPrivateUsage]
                ending = True
                break
            inside = inside.f_back
        # Its own handler may call this one, for the handler before it. That is no new signal.
        if signum in self._running and frame is sys._getframe(1):  # pyright: ignore[reportPrivateUsage]
            self._pending.append(signum)
            return
        ours = signal.getsignal(signum) == self._on_signal
        if ours and not (
            ending or self._open or callable((self._handlers[signum] or [None])[-1])
        ):
            self._kept = signum
            if not self._driving():
                end_by_signal(signum)
            return
        try:
            self._forward(signum, frame)
        finally:
            if ending or not self._open:
                self.deliver()

    def _forward(self, signum: int, frame: FrameType | None) -> None:
        handlers = self._handlers[signum]
        handler = handlers.pop() if handlers else signal.SIG_DFL
        self._running.add(signum)
        try:
            if not callable(handler):
                self._end_loops(signum)
                self.told.set()
            # A serve in another thread left these to this module. Any other stops it by ending
            # the program, unless the program handles it.
            if signum in (signal.SIGINT, signal.SIGTERM) or not callable(handler):
                stop_serves(signal.Signals(signum).name.lower())
            if callable(handler):
                _outside(handler, signum, frame)
            elif signum == signal.SIGINT:
                raise KeyboardInterrupt
            else:
                raise SystemExit(128 + signum)
        finally:
            self._running.discard(signum)
            handlers.append(handler)

    def _end_loops(self, signum: int) -> None:
        """End the loops outside the main thread, their parts safe, for the program's end."""
        self.told.clear()
        self.status = 128 + signum
        for control in list(self._loops):
            if control not in self._open:
                control._leave()  # pyright: ignore[reportPrivateUsage]

    def look(self) -> None:
        """End the program for a signal nothing else handles, from a guard's thread."""
        main = threading.main_thread()
        interrupt = signal.getsignal(signal.SIGINT)
        ours = interrupt in (signal.default_int_handler, self._on_signal)
        if ours and not main.is_alive():
            take_signal(signal.SIGINT)
        with self._lock:
            if not self._open:
                # Only the main thread runs Python's handlers, and it may be long in one native
                # call. The program may also have put a handler on and taken it off again.
                for signum in filter(self._is_ours, _ENDING):
                    take_signal(signum)
                    if not self._is_ours(signum) and main.ident is not None:
                        # The program put a handler on meanwhile, which lies under it now.
                        ask_thread(main.ident, partial(self._put_again, signum))
            kept, self._kept = self._kept, None
        signum = taken_signal() or kept
        if signum is None:
            return
        self._end_loops(signum)
        with self._lock:
            if not self._driving():
                # A loop may hang in its driver for good, and the main thread anywhere.
                self._holds, self._ends = False, True
                end_at_next_signal()
        ident = main.ident if main.is_alive() else None
        if ident is None:
            self.told.set()
        else:
            # Before the serve ends, which then raises it.
            ask_thread(ident, partial(self._exit, 128 + signum))
        stop_serves(signal.Signals(signum).name.lower())
        if ident is None:
            return
        for _ in range(20):
            time.sleep(0.05)
            if not main.is_alive() or (self.told.is_set() and not waits_for_poll()):
                return
            ask_thread(ident)
        if self.told.is_set():
            ask_thread(ident, partial(sys.exit, 128 + signum))
            return
        # The main thread waits in one call that only a signal of Python's own ends.
        self.told.set()
        if callable(interrupt):
            _thread.interrupt_main()
            ask_thread(ident)
        else:
            end_by_signal(signum)

    def forget(self) -> None:
        """Leave the loops to the parent, in a child it forked: their guards run only there."""
        for control in self._loops:
            control._disown()  # pyright: ignore[reportPrivateUsage]
        for signum in _SIGNALS:
            handler = signal.getsignal(signum)
            if handler == self._on_signal:
                handler = (self._handlers[signum] or [signal.SIG_DFL])[-1]
            elif not self._loops:
                continue
            if handler is not None:
                signal.signal(signum, handler)
        _unsafe.clear()
        handlers = self._handlers
        self.__init__()
        self._handlers = handlers

    def _exit(self, status: int) -> None:
        if self.told.is_set():
            return
        self.told.set()
        frame = sys._getframe(1)  # pyright: ignore[reportPrivateUsage]
        while frame is not None:
            if frame.f_code.co_filename.startswith(_PACKAGE):
                raise_at_poll(SystemExit(status))
                return
            frame = frame.f_back
        raise SystemExit(status)


_signals = _Signals()
if hasattr(os, "register_at_fork"):
    # A child is not to miss a signal that comes before it has forgotten the loops.
    _held = threading.local()

    def _hold() -> None:
        ending = {signal.SIGTERM, signal.SIGHUP}
        _held.mask = signal.pthread_sigmask(signal.SIG_BLOCK, ending)

    def _let_go() -> None:
        signal.pthread_sigmask(signal.SIG_SETMASK, _held.mask)

    def _forget() -> None:
        _signals.forget()
        _let_go()

    os.register_at_fork(before=_hold, after_in_parent=_let_go, after_in_child=_forget)
_PACKAGE = __file__.rpartition("_control")[0]
_SHUTDOWN = getattr(getattr(threading, "_shutdown", None), "__code__", None)


class _Unsafe:
    """What of one robot could not be made safe yet, over every block that this process opens."""

    def __init__(self) -> None:
        self.errors: dict[str, Exception] = {}
        #: Safe functions that did not return in time.
        self.hung: dict[str, threading.Thread] = {}


#: By the robot's name, as its e-stop, so that a new `Robot` of the name knows it too.
_unsafe: dict[str, _Unsafe] = {}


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
        #: What failed in this block.
        self._unsafe: dict[str, Exception] = {}
        self._told = 0
        self._still = _unsafe.setdefault(robot.name, _Unsafe())
        self._stopped = self._idle = False
        self._over = threading.Event()
        #: Set once the loop has left the block.
        self._out = threading.Event()
        self._thread = threading.current_thread()
        robot._control = self  # pyright: ignore[reportPrivateUsage]
        try:
            _signals.take(self)
            # Before anything is asked for, which says that the parts are safe.
            with self._turn:
                # A new block may have a way to the motor that does not hang.
                until = time.monotonic() + _LIMIT_S
                for thread in list(self._still.hung.values()):
                    thread.join(max(until - time.monotonic(), 0))
                self._still.hung.clear()
                native.reports_safe(True)
                self._make_safe([*self._still.errors, *native.owed()], back=True)
            if self._unsafe:
                raise self._error() from next(iter(self._unsafe.values()))
            # Not a daemon: Python waits for it, so a program that ends some other way is covered.
            threading.Thread(
                target=self._guard,
                args=(self._over,),
                name="rlmesh-guard",
                daemon=False,
            ).start()
            _signals.deliver()
        except BaseException:
            native.reports_safe(False)
            self._over.set()
            self._out.set()
            _signals.give_back(self)
            raise
        return self

    def __iter__(self) -> Self:
        return self

    def __aiter__(self) -> Self:
        return self

    def __next__(self) -> dict[str, Any]:
        if self._ended():
            self._exit()
            raise StopIteration
        _outside(time.sleep, self._wait_s())
        return self._tick()

    async def __anext__(self) -> dict[str, Any]:
        if self._ended():
            self._exit()
            raise StopAsyncIteration
        await asyncio.sleep(self._wait_s())
        return self._tick()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        main = threading.current_thread() is threading.main_thread()
        if main:
            _signals.take(self)
        try:
            self._finish(again=not self._idle)
        finally:
            # Does nothing, unless something was raised into the first.
            self._finish(again=False)
        self._out.set()
        if not main:
            _signals.look()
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
            if self._stopped and (not again or sys.is_finalizing()):
                return
            self._over.set()
            # Not for a block that came after this one.
            last = self._back() and self._robot._control is self  # pyright: ignore[reportPrivateUsage]
            standing = self._native.owed() if last else self._native.standing()
            self._make_safe([*standing, *self._unsafe], back=True)
            if last:
                self._native.reports_safe(False)
            self._stopped = True

    def _disown(self) -> None:
        """Make this block do nothing more, in a forked child: a lock may be held for ever there."""
        self._turn = threading.Lock()
        self._over, self._out = threading.Event(), threading.Event()
        self._over.set()
        self._stopped = self._idle = True

    def _leave(self) -> None:
        """End the loop from another thread. It makes its parts safe itself, if it comes back."""
        assert self._over is not None
        self._over.set()
        self._out.wait(_LOOK_S)
        self._finish(again=False)

    def _exit(self) -> None:
        """End the loop's own thread too, when a signal ended the loop."""
        status = _signals.status
        if self in _signals._open or status is None:  # pyright: ignore[reportPrivateUsage]
            return
        self._out.set()
        # Again, if the guard was first: this loop may have commanded a part since.
        self._finish()
        self._idle = True
        # The main thread may wait for this one, and would go on.
        _signals.told.wait(_LIMIT_S)
        raise SystemExit(status)

    def _back(self) -> bool:
        """Whether the loop has nothing under way: a write that hangs may still land after a stop."""
        return (
            self._out.is_set()
            or self._thread is threading.current_thread()
            or self._thread not in threading.enumerate()
        )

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
                    # An e-stop is for every part, also one that no command moved.
                    stop = {*standing, *native.standing()}
                    self._make_safe(path for path in members if path in stop)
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
        hung = self._still.hung
        stuck = {path for path, thread in hung.items() if thread.is_alive()}
        failed = [path for path in self._safe if path in paths]
        errors: dict[str, Exception] = {}
        for last in (False, True):
            errors = {}
            for path in failed:
                patience_s = _LIMIT_S if last and back and path in stuck else 0.0
                if error := self._stop(path, patience_s):
                    errors[path] = error
            failed = list(errors)
        for path in paths & self._safe.keys():
            if path in errors or self._back():
                self._native.made_safe(path, path not in errors)
            if path not in errors:
                self._still.errors.pop(path, None)
        if not errors:
            return
        self._unsafe.update(errors)
        self._still.errors.update(errors)
        with contextlib.suppress(SessionException):
            self._robot.estop(f"{', '.join(errors)} may still be moving")

    def _stop(self, path: str, patience_s: float) -> Exception | None:
        """Run a safe function on a thread no signal interrupts, and return what went wrong."""
        hung = TimeoutError(f"it has not returned after {_LIMIT_S:g} s")
        if before := self._still.hung.get(path):
            before.join(patience_s)
            if before.is_alive():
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
            self._still.hung[path] = thread
            return hung
        return errors[0] if errors else None

    def _error(self) -> UnsafeError:
        why = "; ".join(
            f"{path} may still be moving: its safe function failed ({_text(error)})"
            for path, error in self._unsafe.items()
        )
        return UnsafeError(why)

    def _guard(self, over: threading.Event) -> None:
        self._watch(over)
        main = threading.main_thread()
        began, warned = time.monotonic(), False
        # The program ends, and the loop's thread may still be closing its drivers. Python does not
        # wait for it: up to 3.12 it takes a thread for over once a `join` of it was interrupted.
        while (
            self._thread is not main
            and not self._thread.daemon
            and self._thread in threading.enumerate()
            and (
                _signals.status is not None
                or not (main.is_alive() and self._thread.is_alive())
            )
            and (self._out.is_set() or time.monotonic() < began + _CLOSE_S)
        ):
            if not (warned or self._out.is_set()) and time.monotonic() > began + 1:
                warned = True
                self._warn(
                    f"the program ends, and waits up to {_CLOSE_S:g} s for its control loop, "
                    "which does not come back"
                )
            if not self._out.is_set():
                with self._turn:
                    self._stop_late()
            time.sleep(0.01)

    def _watch(self, over: threading.Event) -> None:
        """Make safe what the loop left standing: when it is not back in time, or is gone."""
        wait = 0.0
        while not over.wait(wait):
            if self._gone():
                self._leave()
                _signals.look()
                _signals.give_back(self)
                self._warn("the program ended inside its control loop")
                return
            _signals.look()
            known = bool(self._late), len(self._unsafe)
            with self._turn:
                late = [] if over.is_set() else self._stop_late()
                ahead = [-by for p in self._hold if (by := self._overdue_s(p)) < 0]
            if late and known != (True, len(self._unsafe)):
                self._warn(f"the control loop is late: {', '.join(late)} was made safe")
            wait = min([_LOOK_S, *ahead])

    def _stop_late(self) -> list[str]:
        """Stop what the loop has left alone for too long, and say which parts."""
        late = [p for p in self._native.standing() if self._overdue_s(p) >= 0]
        if late:
            # Again and again: whatever the loop still does may command the part.
            self._make_safe(late)
            self._late.update(dict.fromkeys(late, time.monotonic()))
        return late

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
