"""``Robot.control``: a control loop that leaves no motor on its last command."""

from __future__ import annotations

import _thread
import asyncio
import atexit
import contextlib
import inspect
import logging
import math
import os
import signal
import sys
import threading
import time
from collections.abc import (
    Callable,
    ItemsView,
    Iterable,
    Iterator,
    KeysView,
    Mapping,
    Sequence,
    ValuesView,
)
from functools import partial
from types import CodeType, FrameType, TracebackType
from typing import TYPE_CHECKING, Any

from ._exit import raise_after_hook, say, say_nothing_of_the_end
from ._rlmesh import (
    RLMeshException,
    SessionException,
    ask_thread,
    default_signal,
    end_at_next_signal,
    end_by_signal,
    hold_signals,
    keep_the_native,
    note_interrupts,
    raise_at_poll,
    stop_serves,
    take_signal,
    taken_signal,
    wait_for_the_robots,
    waits_for_poll,
)

if TYPE_CHECKING:
    from typing_extensions import Self

    from ._robots._robot import Robot

_log = logging.getLogger("rlmesh")

#: How long a safe function may take.
_LIMIT_S = 1.0
#: How long the program may take from `in` to the lookup: a thread that waits for Python's lock does.
_FOUND_S = 0.02
_GUARD = "rlmesh-guard"
#: How often the guard looks whether the program is over.
_LOOK_S = 0.1
#: How long the end of the program waits for a loop that does not leave its block.
_CLOSE_S = 5.0
#: How long it waits for the guards, whatever holds them up.
_EXIT_S = 60.0


class UnsafeError(RLMeshException):
    """A part's safe function failed, or did not return within 1 s: the part may still be moving.

    The message names the part. The robot is e-stopped, so nobody can
    command it until this program calls ``clear_estop()``. Enter
    ``robot.control(...)`` again to retry: the block first runs the part's
    safe function again, and raises this again if it still fails. Until it
    worked, let a person stop the motor by its own switch. When a Ctrl-C, a
    SIGTERM or a SIGHUP came too, the next block raises that and does not start.
    """

    __module__ = "rlmesh"


def _outside(function: Callable[..., object], *args: object) -> None:
    """Call what may take long, holding no lock: a signal is not held back meanwhile."""
    function(*args)


def _handled(handler: Callable[..., object], *args: object) -> None:
    """Call a handler of the program's: its signals are not held back either, once it runs."""
    handler(*args)


def _in_a_call(frame: FrameType | None) -> bool:
    """Whether that is in an RLMesh call which keeps the errors of its callbacks: a robot's keep none."""
    while frame is not None:
        file = frame.f_code.co_filename
        if file.startswith(_PACKAGE) and not file.startswith(_ROBOTS):
            return True
        frame = frame.f_back
    return False


def _run_handlers() -> None:
    """Run the handler of every signal that came.

    Python drops one whose handler is the default by the time it gets to it, and
    within a handler it gets to no other until a further signal comes.
    """

    def nothing(signum: int, frame: FrameType | None) -> None:
        pass

    before = signal.signal(signal.SIGURG, nothing)
    try:
        signal.raise_signal(signal.SIGURG)
    finally:
        # One of those handlers may have put its own on, for what it has yet to raise.
        if signal.getsignal(signal.SIGURG) is nothing:
            signal.signal(signal.SIGURG, signal.SIG_DFL if before is None else before)


def _is_inside(frame: FrameType | None, code: CodeType | None) -> bool:
    while frame is not None and frame.f_code is not code:
        frame = frame.f_back
    return frame is not None


def _text(error: Exception) -> str:
    try:
        return str(error) or type(error).__name__
    except Exception:
        return type(error).__name__


def _is_pythons(handler: object) -> bool:
    """Whether that handler of SIGINT is none that the program chose: Python's, asyncio's or ours."""
    handler = getattr(handler, "func", handler)  # asyncio's is a `partial`.
    module = getattr(handler, "__module__", None)
    return handler is signal.default_int_handler or module in (
        "asyncio.runners",
        "rlmesh._server",
    )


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
        #: Whether the program's exit has begun, and whether it has done all it can for the loops.
        self.exits = self.ended = False
        self._noted = False
        #: The program's handlers of each signal, the newest last.
        self._handlers: dict[int, list[Any]] = {}
        self._pending: list[int] = []
        #: What the main thread raises once nothing is held back any more.
        self._raised: BaseException | None = None
        #: The last uncaught error before a Ctrl-C that Python's own handler took.
        self.error_before: tuple[BaseException | None] | None = None
        #: When the last of them came, and when a guard last acted on one.
        self._ctrl_c_at = self._guard_acted = self._woken_at = 0.0
        #: Whether the last look at the note found no handler of the program's own.
        self._was_pythons = False
        #: Held from taking the note of one until `_ctrl_c_at` tells of it.
        self._noting = threading.RLock()
        #: What an `UnsafeError` came out in place of: the next block raises it.
        self.unheeded: BaseException | None = None
        #: One that came to the main thread for the loops of other threads: a guard acts on it.
        self._kept: int | None = None
        #: The program's handlers that run just now.
        self._running: dict[int, Any] = {}

    def take(self, control: Control) -> None:
        """Handle signals for ``control`` too, and heed what handlers the program has by now."""
        main = threading.current_thread() is threading.main_thread()
        with self._lock:
            if control not in self._loops:
                if not self._loops:
                    self._kept, self._was_pythons = None, False
                self._refuse("no control loop starts")
                if main and control not in self._open:
                    # First, or a signal in between would have no loop to hand it on.
                    self._open.append(control)
                self._loops.append(control)
                if not self._holds:
                    self._hold(True)
        if not main:
            if not self._noted:
                self._noted = True
                _log.warning(
                    "robot.control() runs outside the main thread: Ctrl-C, SIGTERM and "
                    "SIGHUP end this loop too, unless the program has a handler of its own. "
                    "Such a handler has to end this loop as well, or its thread has to be a daemon"
                )
            # The main thread may wait in one call for long, and `_install` with it.
            self._heed_the_note()
            ident = threading.main_thread().ident
            if ident is not None and threading.main_thread().is_alive():
                ask_thread(ident, partial(self._asked, self._install))
            return
        self._install()

    def _refuse(self, what: str | None) -> None:
        """Start nothing that moves a robot once a signal is ending the program.

        In the main thread it is not: whatever comes there goes on on purpose.
        """
        main = threading.main_thread()
        if threading.current_thread() is main:
            self.error_before = None
            # An `unheeded` one still ends it.
            if self.told.is_set() and not self._loops and self.unheeded is None:
                self.status = None
            return
        if self.exits and what is not None:
            _log.warning("%s: the program is ending", what)
            raise SystemExit
        status = self.status
        # What began after a Ctrl-C that the program caught goes on when the main thread returns.
        starts = what is not None
        ctrl_c = (starts and self.error_before is not None) or _was_interrupted()
        if status is None and not main.is_alive() and ctrl_c:
            status = 128 + signal.SIGINT
        if status is None:
            return
        if what is not None:
            name = signal.Signals(status - 128).name
            _log.warning("%s: %s is ending the program", what, name)
        raise SystemExit(status)

    def look_of_a_run(self) -> Callable[..., None]:
        """What a run on a robot calls as it ``starts``, while it goes on, and once it has ended.

        It raises when the run is to end. A signal that comes before the run is
        set up finds nothing yet that it could stop.
        """
        main = threading.current_thread() is threading.main_thread()
        began = time.monotonic()

        def look(starts: bool, interrupted: bool = False) -> None:
            if not main:
                self._heed_the_note(for_a_run=True)
                self.wake_the_exit()
            if starts:
                with self._lock:
                    self._refuse("no run on a robot starts")
                _come_first_at_exit()
                if main:
                    self.heed()
            elif not main:
                if self.exits:
                    raise SystemExit
                self._refuse(None)
                if interrupted or self.came_since(began):
                    raise KeyboardInterrupt

        return look

    def _install(self, *, over_any: bool = False) -> None:
        """Put this module's handler over the program's, in the main thread.

        For a loop in another thread only over Python's own, or ``over_any``:
        the program's handlers get their signals, and one that is put on and
        taken off again leaves this module's behind.
        """
        if not self._driving():
            return
        for signum in _SIGNALS:
            handler = signal.getsignal(signum)
            over = (
                callable(handler)
                if self._open or over_any
                else signum == signal.SIGINT and _is_pythons(handler)
            )
            if handler == self._on_signal:
                if self._open:  # A guard may have put the native one over it.
                    self._put(signum, handler)
            elif over or handler is signal.SIG_DFL:
                known = self._handlers.setdefault(signum, [])
                if handler in known:
                    known.remove(handler)
                known.append(handler)
                self._put(signum, self._on_signal)

    def _put(self, signum: int, handler: Any) -> Any:
        """Set a handler, and keep a library's native one, which `signal.signal` would take off."""
        if signum == signal.SIGINT and callable(handler):
            return keep_the_native(partial(signal.signal, signum, handler))
        return signal.signal(signum, handler)

    def _driving(self) -> list[Control]:
        """The loops whose parts a signal still has to make safe."""
        return [control for control in self._loops if not control._stopped]  # pyright: ignore[reportPrivateUsage]

    def _hold(self, held: bool) -> None:
        self._holds, self._ends = held, False
        hold_signals(held)

    def _uncut(self, do: Callable[..., object], *args: object) -> None:
        """Do what no signal may cut, in the main thread, and then call `_let_through`."""
        try:
            do(*args)
        except BaseException as error:
            self._raised = _what_ends(self._raised, error)

    def _let_through(self, act: Callable[[int], object]) -> None:
        """Act on what was held back, and raise what that raised."""
        while self._pending:
            self._uncut(self._act_on_next, act)
        raised, self._raised = self._raised, None
        if raised is not None:
            raise raised

    def _come_out_of(
        self, do: Callable[[], None], act: Callable[[int], object]
    ) -> None:
        """Both of them, where SIGINT may be the program's again in the end, and raise anywhere."""
        try:
            self._uncut(do)
            self._let_through(act)
        except BaseException as error:
            raised, self._raised = self._raised, None
            if isinstance(raised, SystemExit) and not isinstance(error, SystemExit):
                raise raised from error
            raise

    def _act_on_next(self, act: Callable[[int], object]) -> None:
        act(self._pending.pop(0))

    def _asked(self, do: Callable[[], None]) -> None:
        """Do what another thread asked of the main one, wherever that is."""
        self._uncut(do)
        if not self._delivers(sys._getframe().f_back):  # pyright: ignore[reportPrivateUsage]
            self._let_through(self._act_on)

    def closing(self, finish: Callable[[], None]) -> None:
        """Do ``finish``, which waits for a loop in another thread, and let no signal cut it."""
        if threading.current_thread() is not threading.main_thread():
            finish()
            return
        # As `sys.exit` does: the program may have drivers of its own to close here.
        self._come_out_of(partial(self._install_and, finish), self._forward)

    def _install_and(self, finish: Callable[[], None]) -> None:
        try:
            self._install(over_any=True)
        finally:
            finish()

    def give_back(self, control: Control) -> None:
        """Handle no more for ``control``, and let through what was held back."""
        main = threading.main_thread()
        if threading.current_thread() is main:
            self._come_out_of(partial(self._leave_block, control), self._forward)
        elif self._forget_loop(control) and main.is_alive() and main.ident is not None:
            restore = partial(self._hand_back, wait=False)
            ask_thread(main.ident, partial(self._asked, restore))

    def _leave_block(self, control: Control) -> None:
        if self._forget_loop(control):
            self._hand_back(wait=True)
            # One the program installed in the block may still call this module's.
            for handlers in self._handlers.values():
                del handlers[1:]

    def _forget_loop(self, control: Control) -> bool:
        """Whether that was the last one."""
        with self._lock:
            if control in self._open:
                self._open.remove(control)
            if control not in self._loops:
                return False
            self._loops.remove(control)
            if self._loops:
                return False
            # Else `_hand_back` does, if the program goes on.
            main = threading.current_thread() is threading.main_thread()
            if not main and not self._ends:
                self._hold(False)
            kept, self._kept = self._kept, None
            if kept is not None:
                os.kill(os.getpid(), kept)
        return True

    def _hand_back(self, *, wait: bool) -> None:
        """Put the program's handlers back, in the main thread, which may be anywhere.

        Where it cannot without a ``wait``, this module's stay and pass on
        what comes.
        """
        # SIGINT last: from then on it may raise anywhere here, and nothing else is held back.
        for signums in (_ENDING, [signal.SIGINT]):
            if not self._lock.acquire(blocking=wait):
                return
            try:
                if self._loops or (self._running and not wait):
                    return
                self._put_back(signums)
            finally:
                self._lock.release()
            act = self._forward if wait else self._end_the_call
            while self._pending:
                self._uncut(self._act_on_next, act)

    def _end_the_call(self, signum: int) -> None:
        """Act on a signal wherever the main thread is, with no loop left.

        In an RLMesh call it may be in a callback, whose errors the call keeps.
        """
        called = _in_a_call(sys._getframe())  # pyright: ignore[reportPrivateUsage]
        if not called or callable((self._handlers[signum] or [None])[-1]):
            self._forward(signum)
            return
        self.status = 128 + signum
        self.told.set()
        stop_serves(signal.Signals(signum).name.lower())
        raise_at_poll(SystemExit(self.status))

    def _is_ours(self, signum: int) -> bool:
        """Whether nothing of the program's waits for ``signum``."""
        handler = signal.getsignal(signum)
        if handler == self._on_signal:
            newest = (self._handlers[signum] or [None])[-1]
            return signum not in self._running and not callable(newest)
        return handler is signal.SIG_DFL

    def _put_again(self, signum: int) -> None:
        signal.signal(signum, signal.getsignal(signum))

    def _put_back(self, signums: Sequence[int]) -> None:
        try:
            before = {
                signum: handlers[-1]
                for signum in signums
                if (handlers := self._handlers.get(signum))
                and signal.getsignal(signum) == self._on_signal
            }
            default = [n for n, handler in before.items() if handler == signal.SIG_DFL]
            for signum in default:
                default_signal(signum)
            if default:
                _run_handlers()
            for signum, handler in before.items():
                self._put(signum, handler)
        finally:
            if signal.SIGINT in signums:
                # A serve may have them by now. No call in between, for a Ctrl-C may cut it.
                self._holds = self._ends = False
                hold_signals(False)

    def deliver(self) -> None:
        """Let through what was held back. What the handlers raise comes out last."""
        if threading.current_thread() is threading.main_thread():
            self._let_through(self._act_on)

    def _delivers(self, frame: FrameType | None) -> bool:
        """Whether the main thread, at ``frame``, is not to be cut short and calls `deliver` after.

        In this module that is so inside a block of its own, at its next tick
        or its end, and in what `_uncut` does.
        """
        uncut = in_block = False
        if frame is not None and frame.f_code is _handled.__code__:
            frame = frame.f_back  # The handler does not run yet, or no more.
        others = (_outside.__code__, _handled.__code__)
        while frame is not None and frame.f_code not in others:
            if frame.f_code.co_filename == _outside.__code__.co_filename:
                # What another thread asked may run anywhere, also outside of the block's code.
                in_block = frame.f_code is not _Signals._asked.__code__
                uncut = uncut or frame.f_code is _Signals._uncut.__code__
            frame = frame.f_back
        return uncut or (in_block and bool(self._open))

    def _on_signal(self, signum: int, frame: FrameType | None) -> None:
        """Act on a signal, or keep it for `deliver` where that is sure to follow."""
        # Its own handler may call this one, for the handler before it. That is no new signal.
        again = signum in self._running and frame is sys._getframe().f_back  # pyright: ignore[reportPrivateUsage]
        if again or self._delivers(frame):
            self._pending.append(signum)
            return
        self._uncut(self._act_now, signum, frame)
        self._let_through(self._act_on)

    def _act_now(self, signum: int, frame: FrameType | None) -> None:
        if not _is_inside(frame, _SHUTDOWN):
            self._act_on(signum, frame)
            return
        # Python is ending, and after this signal it waits for no guard.
        for control in self._driving():
            control._finish(again=False)  # pyright: ignore[reportPrivateUsage]
        self._forward(signum, frame)

    def _act_on(self, signum: int, frame: FrameType | None = None) -> None:
        ours = signal.getsignal(signum) == self._on_signal
        if (
            ours
            and not self._open
            and not callable((self._handlers[signum] or [None])[-1])
        ):
            self._kept = signum
            if self._driving():
                return
            if self.status != 128 + signum:
                end_by_signal(signum)
                return
            # A guard has ended the loops by it, and asked the main thread to end.
            self._kept = None
        self._forward(signum, frame)

    def _forward(self, signum: int, frame: FrameType | None = None) -> None:
        handlers = self._handlers.setdefault(signum, [])
        handler = handlers.pop() if handlers else signal.SIG_DFL
        outer = self._running.get(signum)
        self._running[signum] = handler
        aside, self._raised = self._raised, None
        try:
            if not callable(handler):
                self._end_loops(signum)
                self.told.set()
            if signum == signal.SIGINT and _is_pythons(handler):
                ago = self._noted_ago()
                # Else a guard may have been first, and acted on this one.
                if ago is not None or time.monotonic() > self._guard_acted + _LIMIT_S:
                    self.ctrl_c(ago or 0.0)
            # A serve in another thread left these to this module. Any other stops it by ending
            # the program, unless the program handles it.
            if signum in (signal.SIGINT, signal.SIGTERM) or not callable(handler):
                stop_serves(signal.Signals(signum).name.lower())
            if callable(handler):
                _handled(handler, signum, frame)
            else:
                raise SystemExit(128 + signum)
        finally:
            self._raised = aside or self._raised
            if outer is None:
                self._running.pop(signum, None)
            else:
                self._running[signum] = outer
            handlers.append(handler)

    def ctrl_c(self, ago: float = 0.0) -> None:
        """End the loops and the runs on a robot in other threads that began before it came.

        For a Ctrl-C that the program has no handler for: whatever becomes of
        the `KeyboardInterrupt` in the main thread, the robot stops, its parts
        safe.
        """
        at = time.monotonic() - ago
        self.error_before = (getattr(sys, "last_value", None),)
        self._ctrl_c_at = max(self._ctrl_c_at, at)
        for control in list(self._loops):
            if control not in self._open and control._since < at:  # pyright: ignore[reportPrivateUsage]
                control._interrupted = True  # pyright: ignore[reportPrivateUsage]
                control._leave()  # pyright: ignore[reportPrivateUsage]
        wait_for_the_robots(0.0, ago)

    def wake_the_main_thread(self) -> None:
        """For a Ctrl-C that a run in this thread had first and sent on.

        The system may give it to any thread, and Python's handler runs only in
        the main one, which may sleep.
        """
        main = threading.main_thread()
        if threading.current_thread() is not main and main.is_alive():
            ask_thread(main.ident or 0)

    def wake_the_exit(self) -> None:
        """Have the main thread hear of a signal while it waits for threads at the program's end.

        The system may give one to any thread, and Python's handler runs only in the main one,
        which would sleep on.
        """
        ident = threading.main_thread().ident or 0
        waits = _is_inside(sys._current_frames().get(ident), _SHUTDOWN)  # pyright: ignore[reportPrivateUsage]
        now = time.monotonic()
        if waits and now > self._woken_at + _LOOK_S and os.name == "posix":
            self._woken_at = now
            if signal.getsignal(signal.SIGURG) in (signal.SIG_DFL, None):
                ask_thread(ident)

    def came_since(self, began: float) -> bool:
        """Whether such a Ctrl-C came after that time."""
        with self._noting:
            return self._ctrl_c_at > began

    def _noted_ago(self) -> float | None:
        with self._noting:
            ago = note_interrupts()
            if ago is not None:
                self._ctrl_c_at = max(self._ctrl_c_at, time.monotonic() - ago)
            return ago

    def goes_over(self, handler: Callable[[int, FrameType | None], None]) -> Any:
        """Put a serve's handler of SIGINT on, under this module's where a loop drives."""
        before = self._put(signal.SIGINT, handler)
        self._install()
        return before

    def comes_first(
        self,
        handler: Callable[[int, FrameType | None], None],
        signum: int,
        frame: FrameType | None,
    ) -> bool:
        """What that handler asks as it begins: whether this module has acted, and called it.

        A loop may have begun since, and this module's is not over it yet, or
        only since Python chose which handler to call. No signal may cut the
        stops, nor wait for them in the middle of them.
        """
        if self._running.get(signum) == handler:
            return False
        self._install()
        if signal.getsignal(signum) == handler:
            self.ctrl_c()
            return False
        self._on_signal(signum, frame)
        return True

    def goes_off(self, handler: object, before: Any) -> None:
        known = self._handlers.get(signal.SIGINT, [])
        if handler in known:
            known.remove(handler)
        self._put(signal.SIGINT, before)
        self._install()

    def _end_loops(self, signum: int) -> None:
        """End the loops outside the main thread, their parts safe, for the program's end."""
        self.told.clear()
        self.status = 128 + signum
        for control in list(self._loops):
            if control not in self._open:
                control._leave()  # pyright: ignore[reportPrivateUsage]

    def heed(self) -> None:
        """Raise what an `UnsafeError` came out in place of: no loop drives on after it."""
        unheeded, self.unheeded = self.unheeded, None
        if unheeded is not None:
            raise unheeded

    def _programs_interrupt(self) -> Any:
        """The handler of SIGINT that lies under this module's, if that is on."""
        handler = signal.getsignal(signal.SIGINT)
        if handler != self._on_signal:
            return handler
        known = (self._handlers[signal.SIGINT] or [None])[-1]
        # While it runs, `_forward` has it off the list.
        return self._running.get(signal.SIGINT, known)

    def _heed_the_note(self, *, for_a_run: bool = False) -> None:
        """Have every Ctrl-C noted, and act on one that the main thread may never tell of.

        It may be over by now, if the program caught the Ctrl-C and returned.
        """
        others = for_a_run or any(control not in self._open for control in self._loops)
        if not others:
            return
        handler = self._programs_interrupt()
        # The program may have set its own only after the Ctrl-C.
        now = handler is None or _is_pythons(handler)
        pythons, self._was_pythons = now or self._was_pythons, now
        if not pythons:
            if note_interrupts() is not None:
                # The system may have given it to any thread, and the main one sleeps on.
                ask_thread(threading.main_thread().ident or 0)
        elif (ago := self._noted_ago()) is not None:
            self._guard_acted = time.monotonic()
            self.ctrl_c(ago)

    def main_lives(self) -> bool:
        """Whether the main thread is at the program. A signal can cut the exit short that marks it as over."""
        return threading.main_thread().is_alive() and not self.exits

    def look(self) -> None:
        """End the program for a signal nothing else handles, from a guard's thread."""
        self.wake_the_exit()
        main = threading.main_thread()
        interrupt = signal.getsignal(signal.SIGINT)
        self._heed_the_note()
        ours = interrupt in (signal.default_int_handler, self._on_signal)
        if ours and not main.is_alive():
            take_signal(signal.SIGINT)
        with self._lock:
            if not self._open:
                # Only the main thread runs Python's handlers, and it may be long in one native
                # call. The program may also have put a handler on and taken it off again.
                for signum in filter(self._is_ours, _SIGNALS):
                    take_signal(signum)
                    if not self._is_ours(signum) and main.ident is not None:
                        # The program put a handler on meanwhile, which lies under it now.
                        again = partial(self._put_again, signum)
                        ask_thread(main.ident, partial(self._asked, again))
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
        # Past the program's end too: Python waits there for every thread that is no daemon.
        ident = None if self.exits else main.ident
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
        if _is_pythons(self._programs_interrupt()):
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
                known = self._handlers[signum] or [signal.SIG_DFL]
                handler = self._running.get(signum, known[-1])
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
        frame = sys._getframe().f_back  # pyright: ignore[reportPrivateUsage]
        if self._delivers(frame):
            self._pending.append(status - 128)
        elif _in_a_call(frame):
            raise_at_poll(SystemExit(status))
        else:
            raise SystemExit(status)


_signals = _Signals()
if hasattr(os, "register_at_fork"):
    # A child is not to miss a signal that comes before it has forgotten the loops.
    _held = threading.local()

    def _hold() -> None:
        ending = {signal.SIGTERM, signal.SIGHUP}
        _held.mask = signal.pthread_sigmask(signal.SIG_BLOCK, ending)

    def _let_go() -> None:
        try:
            signal.pthread_sigmask(signal.SIG_SETMASK, _held.mask)
        except BaseException as raised:
            # What a handler raised, for one that came during the fork.
            raise_after_hook(raised)

    def _forget() -> None:
        _signals.forget()
        _let_go()

    os.register_at_fork(before=_hold, after_in_parent=_let_go, after_in_child=_forget)
_PACKAGE = __file__.rpartition("_control")[0]
_ROBOTS = (__file__, f"{_PACKAGE}_robots")
_SHUTDOWN = getattr(getattr(threading, "_shutdown", None), "__code__", None)


class _Unsafe:
    """What of one robot could not be made safe yet, over every block that this process opens."""

    def __init__(self) -> None:
        self.errors: dict[str, Exception] = {}
        #: Safe functions that did not return in time.
        self.hung: dict[str, threading.Thread] = {}


#: Set in a thread while it runs a safe function.
_stopping = threading.local()

#: By the robot's name, as its e-stop, so that a new `Robot` of the name knows it too.
_unsafe: dict[str, _Unsafe] = {}


class _Commands(dict[str, Any]):
    """The commands of one tick, each checked again as the program takes it.

    Another part's driver may have been at work since the tick, and a stop has
    come. Such a command is gone, and its part is safe.
    """

    def __init__(self, control: Control, commands: dict[str, Any]) -> None:
        super().__init__(commands)
        self._control = control
        self._given = frozenset(commands)
        #: When each was found to count, until one is taken: a yes holds for the lookup after it.
        self._found = dict.fromkeys(commands, time.monotonic())
        self.taken: set[str] = set()

    def lose(self, path: str) -> None:
        super().pop(path, None)

    def renew(self, commands: dict[str, Any]) -> None:
        super().update(commands)

    def __contains__(self, path: object) -> bool:
        if not super().__contains__(path):
            return False
        self._control._check(self, str(path))  # pyright: ignore[reportPrivateUsage]
        found = super().__contains__(path)
        if found:
            self._found[str(path)] = time.monotonic()
        return found

    def __getitem__(self, path: str) -> Any:
        if time.monotonic() - self._found.get(path, -1.0) > _FOUND_S:
            _ = path in self
        value = super().get(path, self)
        if value is self and path in self._given:
            raise KeyError(
                f"the command for {path} no longer counts: its part was stopped and is safe, "
                f'or the loop has gone on. Ask with `if "{path}" in commands` or '
                f'`commands.get("{path}")` right before each write'
            )
        self._found.clear()
        self.taken.add(path)
        return super().__getitem__(path) if value is self else value

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __iter__(self) -> Iterator[str]:
        return (path for path in [*super().__iter__()] if path in self)

    def get(self, path: str, default: Any = None) -> Any:
        return self[path] if path in self else default

    def __reversed__(self) -> Iterator[str]:
        return (path for path in [*super().__reversed__()] if path in self)

    def setdefault(self, path: str, default: Any = None) -> Any:
        return self[path] if path in self else super().setdefault(path, default)

    def pop(self, path: str, *default: Any) -> Any:
        if path in self:
            _ = self[path]
        return super().pop(path, *default)

    def popitem(self) -> tuple[str, Any]:
        for path in self:
            return path, self.pop(path)
        raise KeyError("no command is left in this tick")

    def copy(self) -> dict[str, Any]:
        return dict(self.items())

    def __or__(self, other: Any) -> Any:
        return self.copy() | other

    def __ror__(self, other: Any) -> Any:
        return other | self.copy()

    def keys(self) -> Any:
        return KeysView(self)

    def items(self) -> Any:
        return ItemsView(self)

    def values(self) -> Any:
        return ValuesView(self)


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
        #: What failed in this block.
        self._unsafe: dict[str, Exception] = {}
        self._told = 0
        self._still = _unsafe.setdefault(robot.name, _Unsafe())
        self._stopped = self._idle = False
        self._stopped_at = math.inf
        self._period = 0.0
        #: The last tick's commands, and which there were.
        self._handed: _Commands | None = None
        self._given: tuple[str, ...] = ()
        self._handovers: list[tuple[str, tuple[str, str, str]]] = []
        #: Whether a Ctrl-C came meanwhile that the program has no handler for.
        self._interrupted = False
        #: Whether what stood on a command from before is safe, or failed to be.
        self._began = False
        #: Set once the loop has left the block.
        self._out = threading.Event()
        self._thread = threading.current_thread()
        self._since = time.monotonic()
        self._over = threading.Event()
        try:
            _signals.take(self)
            _signals.heed()
            commands: dict[str, dict[str, Any]] = {
                part["path"]: part["command"]
                for part in native.parts()
                if part["command"]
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
            robot._control = self  # pyright: ignore[reportPrivateUsage]
            # Before anything is asked for, which says that the parts are safe.
            with self._turn:
                # A new block may have a way to the motor that does not hang.
                until = time.monotonic() + _LIMIT_S
                for thread in list(self._still.hung.values()):
                    thread.join(max(until - time.monotonic(), 0))
                self._still.hung.clear()
                native.reports_safe(True)
                self._make_safe([*self._still.errors, *native.owed()], back=True)
                self._began = True
            if self._unsafe:
                raise self._error() from next(iter(self._unsafe.values()))
            _come_first_at_exit()
            # Not a daemon: Python waits for it, so a program that ends some other way is covered.
            threading.Thread(
                target=self._guard,
                args=(self._over,),
                name=_GUARD,
                daemon=False,
            ).start()
            _signals.deliver()
        except BaseException as error:
            self._let_go(error)
            raise
        return self

    def _let_go(self, error: BaseException) -> None:
        """Stop what stood on a command from before, though the block is not entered.

        At once, for the program may close its drivers when it has the error.
        """
        try:
            if self._thread is threading.main_thread():
                _signals.take(self)
        finally:
            try:
                self._stop_standing()
            finally:
                # Does nothing, unless something was raised into the first.
                self._stop_standing()
                self._out.set()
                out = self._give_back(error)
        if out is None or (out is error and isinstance(error, UnsafeError)):
            return
        if self._unsafe:
            self._raise_unsafe(out)
        if out is not error:
            raise out

    def _give_back(self, error: BaseException | None) -> BaseException | None:
        """Let the signals through, and say what is to come out of the block, which had ``error``."""
        try:
            _signals.give_back(self)
        except BaseException as interrupt:
            return _what_ends(error, interrupt)
        return error

    def _stop_standing(self) -> None:
        assert self._over is not None
        other = self._robot._control  # pyright: ignore[reportPrivateUsage]
        if other is not None and other is not self and not other._ended():
            self._mark_stopped()  # What stands is that block's.
        else:
            self._robot._control = self  # pyright: ignore[reportPrivateUsage]
        with self._turn:
            if not self._stopped:
                if not self._began:
                    standing = {*self._native.owed(), *self._still.errors}
                    self._make_safe(standing - self._unsafe.keys())
                self._native.reports_safe(False)
                self._mark_stopped()
            # Last: until then no other block of this robot begins, whose parts this would stop.
            self._over.set()

    def __iter__(self) -> Self:
        return self

    def __aiter__(self) -> Self:
        return self

    def __next__(self) -> dict[str, Any]:
        if self._ended():
            self._exit()
            raise StopIteration
        _outside(time.sleep, self._wait_s())
        self._look()
        return self._tick()

    async def __anext__(self) -> dict[str, Any]:
        if self._ended():
            self._exit()
            raise StopAsyncIteration
        await asyncio.sleep(self._wait_s())
        self._look()
        return self._tick()

    def _look(self) -> None:
        """Look for a noted Ctrl-C at each tick, so that a new handler hides one no longer than that."""
        if self._thread is not threading.main_thread():
            _signals._heed_the_note()  # pyright: ignore[reportPrivateUsage]

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        main = threading.current_thread() is threading.main_thread()
        self._end_tick()
        if main:
            _signals.take(self)
        came = exc
        try:
            try:
                self._finish(again=not self._idle)
            finally:
                # Does nothing, unless something was raised into the first.
                self._finish(again=False)
        except BaseException as raised:
            came = _what_ends(exc, raised)
        finally:
            self._out.set()
        if not main:
            _signals.look()
        out = self._give_back(came)
        # One that came during the stops: no tick follows that would tell of it.
        late = not main and _signals.came_since(self._since)
        if late and not isinstance(out, (KeyboardInterrupt, SystemExit)):
            out = self._interrupt()
        if len(self._unsafe) > self._told:
            self._raise_unsafe(out or next(iter(self._unsafe.values())))
        if out is not exc and out is not None:
            raise out

    def _raise_unsafe(self, cause: BaseException) -> None:
        ends = isinstance(cause, SystemExit) and cause.code == _signals.status
        interrupts = ends or isinstance(cause, KeyboardInterrupt)
        if interrupts and self._thread is threading.main_thread():
            _signals.unheeded = cause
        raise self._error() from cause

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
            self._mark_stopped()

    def _mark_stopped(self) -> None:
        if not self._stopped:
            self._stopped, self._stopped_at = True, time.monotonic()

    def _lives(self) -> bool:
        """Whether the loop's thread runs. Up to Python 3.12 an interrupted ``join`` of it hides that."""
        if self._thread is threading.main_thread():
            return _signals.main_lives()
        return self._thread in threading.enumerate()

    def _may_still_write(self) -> bool:
        """Whether a write that was under way as the parts stopped may land after that.

        A loop that is not back in time may never be.
        """
        away = self._lives() and not self._out.is_set()
        return away and time.monotonic() < self._stopped_at + _LIMIT_S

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
        if self._thread is not threading.current_thread():
            self._out.wait(_LOOK_S)
        self._finish(again=False)

    def _robot_closed(self) -> None:
        """For whoever closed the robot: return once each part is safe, or failed to be."""
        here = threading.current_thread() is self._thread
        if not here and not getattr(_stopping, "here", False):
            _signals.closing(self._see_the_loop_out)

    def _see_the_loop_out(self) -> None:
        # The loop hears of it at its next tick, and leaves its block at the one after.
        comes_back = not self._lives() or self._out.wait(_LIMIT_S + 2 * self._period)
        self._finish(again=False)
        if not comes_back:
            self._warn("the robot was closed, and its control loop does not come back")

    def _exit(self) -> None:
        """End the loop's own thread too, when a signal ended the loop."""
        status = _signals.status
        if self in _signals._open or (status is None and not self._interrupted):  # pyright: ignore[reportPrivateUsage]
            return
        # Again, if the guard was first: this loop may have commanded a part since.
        self._finish()
        self._out.set()
        self._idle = True
        if status is None:
            raise self._interrupt()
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

    def _interrupt(self) -> KeyboardInterrupt:
        return KeyboardInterrupt(
            f"Ctrl-C ended the control loop of {self._robot.name}, and its parts are safe. "
            "Enter robot.control() again to go on. A SIGINT handler of the program's own "
            "keeps the loop running."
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
        native = self._native
        self._end_tick()
        with self._turn:
            if self._ended():
                return commands
            late, away = sorted(self._late), time.monotonic() - self._expected
            if late:
                self._late.clear()
                # What the loop did last, after the guard's stop, may have been a command.
                self._make_safe([*native.standing(), *self._unsafe], back=True)
            if not self._unsafe:
                self._ask([*self._groups.values()], commands)
            handovers, self._handovers = self._handovers, []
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
        self._given = tuple(commands)
        self._handed = _Commands(self, commands)
        return self._handed

    def _end_tick(self) -> None:
        """Empty the last tick's commands: whoever kept them, in any thread, has nothing to write."""
        handed, self._handed = self._handed, None
        if handed is not None:
            handed.clear()

    def _ask(self, groups: list[list[str]], commands: dict[str, Any]) -> None:
        """Put into ``commands`` what ``groups`` are to do now, and make safe what is to stop.

        A stop may come after one of them has answered with a command. That one
        is asked again before any safe function runs, so that they keep their order.
        """
        native, stops = self._native, set[str]()
        while groups:
            standing = native.standing()
            for members in groups:
                for path in members:
                    commands.pop(path, None)
                due = native.due(members[0])
                if due is None:
                    continue
                if due.handover is not None:
                    stops.add(due.handover[1])
                    self._handovers.append((members[0], due.handover))
                elif due.safe is not None:
                    # An e-stop is for every part, also one that no command moved.
                    stop = {*standing, *native.standing()}
                    stops.update(path for path in members if path in stop)
                elif due.fields is not None:
                    commands[due.path] = self._read(due)
            groups = self._outdated(commands) if stops else []
            for members in groups:
                native.take_back(members[0])
        if stops:
            self._make_safe(stops)

    def _outdated(self, commands: Iterable[str]) -> list[list[str]]:
        """The groups of those ``commands`` that no longer count."""
        gone = {path for path in commands if not self._native.counts(path)}
        return [g for g in self._groups.values() if not gone.isdisjoint(g)]

    def _check(self, commands: _Commands, path: str) -> None:
        """Take ``path`` out of ``commands`` if it no longer counts, and make safe what has to stop."""
        if commands is not self._handed:
            commands.lose(path)
        if commands is not self._handed or getattr(_stopping, "here", False):
            return
        native = self._native
        with self._turn:
            if self._ended() or self._unsafe or path in self._late:
                commands.lose(path)
            elif not native.counts(path):
                now = dict.fromkeys(self._given)
                outdated = self._outdated(now)
                for members in outdated:
                    if commands.taken.isdisjoint(members):
                        native.take_back(members[0])
                self._ask(outdated, now)
                commands.lose(path)
                commands.renew({p: now[p] for p in now if now[p] is not None})
        if _signals._pending:  # pyright: ignore[reportPrivateUsage]
            _signals.deliver()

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
            _stopping.here = True
            try:
                if inspect.isawaitable(self._safe[path]()):
                    raise TypeError(
                        "it returned something to await, which nothing awaits"
                    )
            except BaseException as error:
                errors.append(
                    error if isinstance(error, Exception) else RuntimeError(repr(error))
                )
            finally:
                _stopping.here = False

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
                or self._interrupted
                or not (_signals.main_lives() and self._thread.is_alive())
            )
            and (
                (self._out.is_set() and not _signals.exits)
                or time.monotonic() < began + _CLOSE_S
            )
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
            _signals.wake_the_exit()
            time.sleep(0.01)

    def _watch(self, over: threading.Event) -> None:
        """Make safe what the loop left standing: when it is not back in time, or is gone."""
        wait, alone_since, told = 0.0, math.inf, False
        while not over.wait(wait):
            if self._gone():
                self._leave()
                self._see_it_back()
                if self._lives():
                    self._stop_once_more()
                _signals.look()
                _signals.give_back(self)
                self._warn("the program ended inside its control loop")
                return
            wait = self._look_after(over)
            if not (told or _signals.main_lives()):
                alone_since = min(alone_since, time.monotonic())
                if time.monotonic() > alone_since + _LIMIT_S:
                    told = True
                    self._warn(
                        f"the main thread is over, and the control loop of {self._robot.name} "
                        "drives on until it ends by itself or the next signal comes"
                    )
        # The loop may still be at its stops, and Python waits for no daemon thread.
        self._leave()
        wait = 0.0
        # A loop that somebody else ended still holds the signals, and may command a part, until
        # it is back.
        while _signals.main_lives() and self._lives():
            if self._out.wait(wait):
                break
            wait = self._look_after(self._out)
        self._see_it_back()
        if not self._out.is_set():
            self._stop_once_more()
            _signals.look()
            _signals.give_back(self)
        if self._unsafe and self._thread.daemon and not _signals.main_lives():
            self._warn("the program ended with its control loop", _LIMIT_S)

    def _see_it_back(self) -> None:
        """Hold the program up for a loop that is away: Python waits for no daemon thread.

        One that comes back stops its parts once more itself.
        """
        while self._may_still_write() and not self._out.wait(0.01):
            pass

    def _stop_once_more(self) -> None:
        with self._turn:
            if not self._out.is_set():
                self._make_safe(self._native.standing())

    def _look_after(self, over: threading.Event) -> float:
        """Make safe what the loop left alone for too long, unless it is over, and say when to look again."""
        _signals.look()
        known = bool(self._late), len(self._unsafe)
        with self._turn:
            late = [] if over.is_set() else self._stop_late()
            ahead = [-by for p in self._hold if (by := self._overdue_s(p)) < 0]
        if late and known != (True, len(self._unsafe)):
            self._warn(f"the control loop is late: {', '.join(late)} was made safe")
        return min([_LOOK_S, *ahead])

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

    def _warn(self, message: str, patience_s: float = _LOOK_S) -> None:
        """Log beside the guard, which a blocked terminal must not stop."""
        if self._unsafe:
            message = f"{message}; {self._error()}"
        _beside(_log.warning, message, patience_s)

    def _gone(self) -> bool:
        """Whether the program is over although nothing left the block."""
        if _signals.main_lives():
            return not self._lives()
        # Until its exit Python waits for a thread that is no daemon, but whoever pressed Ctrl-C means
        # the loop too.
        ends = _signals.exits or self._interrupted or _was_interrupted()
        return self._thread.daemon or ends or not self._thread.is_alive()


def _end_the_loops_and_runs() -> None:
    """Make every robot safe at the program's exit: Python waits for no thread any more.

    The motors first. No loop gets a command after this has begun.
    """
    if _signals.ended:
        return
    say_nothing_of_the_end()
    _signals.exits = True
    # A run may not have looked yet since a Ctrl-C that the program caught.
    _signals._heed_the_note(for_a_run=True)  # pyright: ignore[reportPrivateUsage]
    for control in _signals._driving():  # pyright: ignore[reportPrivateUsage]
        control._leave()  # pyright: ignore[reportPrivateUsage]
    wait_for_the_robots(2.0, 0.0)
    began, late, told = time.monotonic(), False, False
    # A guard stops the parts once more after a write that lands late.
    while any(thread.name == _GUARD for thread in threading.enumerate()):
        waited = time.monotonic() - began
        if waited > _EXIT_S:
            break
        left = list(_signals._loops)  # pyright: ignore[reportPrivateUsage]
        if waited > 2 * _LIMIT_S and not late:
            late = True
            for control in left:
                control._stop_once_more()  # pyright: ignore[reportPrivateUsage]
        if waited > _CLOSE_S + _LIMIT_S and not told:
            told = True
            names = ", ".join(control._robot.name for control in left)  # pyright: ignore[reportPrivateUsage]
            _beside(
                say,
                f"waiting up to {_EXIT_S:.0f} s for the control loop of {names or 'a robot'} "
                "before the program ends; its parts were made safe",
            )
        time.sleep(0.01)
    _signals.ended = True


# For good: up to Python 3.12 a hook that is registered while the exit hooks run is not called.
atexit.register(_end_the_loops_and_runs)


def _end_them_first() -> None:
    _end_the_loops_and_runs()


def _come_first_at_exit() -> None:
    """Before the program's own exit hooks, which may take long or close a driver."""
    if not _signals.exits:
        atexit.unregister(_end_them_first)
        atexit.register(_end_them_first)


def _beside(
    write: Callable[[str], None], message: str, patience_s: float = 0.1
) -> None:
    """Write it in a thread of its own, for the output may be blocked."""
    with contextlib.suppress(RuntimeError):
        writer = threading.Thread(target=write, args=(message,), daemon=True)
        writer.start()
        writer.join(patience_s)


def _what_ends(first: BaseException | None, later: BaseException) -> BaseException:
    """What of two comes out: a SystemExit stays, for the program may catch a Ctrl-C and go on."""
    return first if isinstance(first, SystemExit) else later


def _was_interrupted() -> bool:
    """Whether a Ctrl-C ended the main thread, also when closing something then failed."""
    error: BaseException | None = getattr(sys, "last_value", None)
    before = _signals.error_before
    if before is not None and error is not None and error is not before[0]:
        # Whatever it was that came out in the end.
        return True
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, KeyboardInterrupt):
            return True
        seen.add(id(error))
        error = error.__cause__ or error.__context__
    return False
