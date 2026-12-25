"""What rlmesh does when the interpreter exits, while Python is still whole.

Before 3.14 Python ends a thread that runs on past this point by unwinding its stack, which
aborts the process when native code called into the thread's Python. Windows ends threads
without unwinding them, so nothing waits there. From 3.14 on Python stops the threads that are in a
user's code itself, and the exit only keeps new ones out.

The exit gives a ``step`` up that takes longer than 5 s, or that waits for other threads of
rlmesh, as one that starts a run of its own does. The program may then still abort. So it may when
an older exit hook takes longer than 1 s: rlmesh's threads go on then, as it may wait for them.
And so it may, on 3.14 too, when a Ctrl-C ends the exit's wait.
"""

from __future__ import annotations

import _thread
import atexit
import contextlib
import itertools
import os
import signal
import sys
import threading
import time
import weakref
from typing import TYPE_CHECKING, Any, Generic, TypeVar

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ._models._binding import Binding
    from ._models.base import ModelBase
    from ._server import EnvServer

T = TypeVar("T")


class Living(Generic[T]):
    """What lives of what was added, held weakly.

    ``weakref``'s own containers run Python code as an object dies, and Python only prints what a
    signal raises there.
    """

    def __init__(self) -> None:
        self._refs: dict[int, weakref.ref[T]] = {}
        self._keys = itertools.count()

    def add(self, one: T) -> None:
        for key, ref in list(self._refs.items()):
            if ref() is None:
                self._refs.pop(key, None)
        self._refs[next(self._keys)] = weakref.ref(one)

    def clear(self) -> None:
        self._refs.clear()

    def __iter__(self) -> Iterator[T]:
        living = [ref() for ref in list(self._refs.values())]
        return iter([one for one in living if one is not None])

    def __len__(self) -> int:
        return len(list(iter(self)))


#: Of this process.
living_models: Living[ModelBase[Any, Any]] = Living()
serving_models: Living[ModelBase[Any, Any]] = Living()
bindings: Living[Binding[Any, Any]] = Living()
env_servers: Living[EnvServer] = Living()

#: For the bindings' close and for the threads in a user's code, together.
_LIMIT_S = 5.0
_TELL_S = 1.0
#: At least, also when the bindings used up the limit: such a thread only needs Python's lock.
_ARRIVE_S = 1.0
_IMPORTS_S = 2.0
_PYTHON_STOPS_THREADS = sys.version_info >= (3, 14)
#: What a call says that the exit closes something under.
_CLOSED_UNDER_IT = (
    "the env stopped serving",
    "zenoh: session closed",
    "the model is closed",
    "a binding operation is already in progress",
    "Python is shutting down",
)


def _at_exit() -> None:
    say_nothing_of_the_end()
    left = _LIMIT_S
    try:
        # A Ctrl-C or an env's own exit ends one of these waits, and the next thing still closes.
        # A binding may drive a model or an env that this process serves.
        with contextlib.suppress(BaseException):
            left = _close_bindings(left)
        for model in serving_models:
            with contextlib.suppress(BaseException):
                model._call_gate.close_within(left)  # pyright: ignore[reportPrivateUsage]
                model.close()
                if model._call_gate.gave_up:  # pyright: ignore[reportPrivateUsage]
                    say("a model is still in a predict; the program ends without it")
        for server in env_servers:
            # Called through `detach`, as `weakref` ends its finalizers in an exit hook of its own.
            held = server._finalizer.detach()  # pyright: ignore[reportPrivateUsage]
            if held is not None:
                with contextlib.suppress(BaseException):
                    held[1](*held[2], at_exit=True)
    finally:
        native = sys.modules.get("rlmesh._rlmesh")
        if os.name == "posix" and native is not None:
            try:
                with contextlib.suppress(BaseException):
                    _leave_python(native, left)
            finally:
                native.close_gate(sealed=True, last=True)


def say_nothing_of_the_end() -> None:
    # Python aborts when it shuts down while a thread prints its traceback.
    before = threading.excepthook or threading.__excepthook__  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]
    texts = _CLOSED_UNDER_IT
    if len(serving_models) or any(
        server._finalizer.alive  # pyright: ignore[reportPrivateUsage]
        for server in env_servers
    ):
        # Of a server elsewhere that is lost, a call says the same.
        texts += ("went away before it answered",)

    def says(ended: threading.ExceptHookArgs) -> None:
        if not _is_of_the_end(ended.exc_value, texts):
            before(ended)

    threading.excepthook = says


def _is_of_the_end(error: BaseException | None, texts: tuple[str, ...]) -> bool:
    frame = error and error.__traceback__
    while frame and frame.tb_next:
        frame = frame.tb_next
    if not frame or not _is_ours(frame.tb_frame.f_globals.get("__name__")):
        return False
    # A run on a robot that the exit stops says why it was stopped.
    if type(error).__name__ == "Interrupted":
        return True
    said = str(error)
    return any(text in said for text in texts)


def _close_bindings(limit: float) -> float:
    """Close every binding still open, and return what is left of ``limit``.

    The traceback of an uncaught error keeps a function's bindings until Python ends the threads
    their close needs, and then the close never returns.
    """
    ends = time.monotonic() + limit
    closed = [
        binding._native.close_at_exit(max(0.0, ends - time.monotonic()))  # pyright: ignore[reportPrivateUsage]
        for binding in bindings
    ]
    if not all(closed):
        say(f"a binding did not close within {limit:g} s; the program ends without it")
    return max(0.0, ends - time.monotonic())


def _leave_python(native: Any, limit: float) -> bool:
    """Keep rlmesh's threads out of Python from here on, once those in a user's code are out."""
    native.close_gate(sealed=_PYTHON_STOPS_THREADS)
    if _PYTHON_STOPS_THREADS:
        limit = max(limit, _ARRIVE_S)
    began = time.monotonic()
    told = False
    while threads := native.threads_inside(arriving=_PYTHON_STOPS_THREADS):
        waited = time.monotonic() - began
        if waited > limit:
            return False
        if waited > _TELL_S and not told and (what := _what_runs(threads)):
            told = True
            say(
                f"waiting up to {limit:.0f} s for {what} to return "
                "before Python exits; Ctrl-C ends the wait"
            )
        time.sleep(0.001)
    return True


def say(text: str) -> None:
    with contextlib.suppress(Exception):
        print(f"rlmesh: {text}", file=sys.stderr, flush=True)


def _what_runs(threads: list[int]) -> str:
    frames = sys._current_frames()  # pyright: ignore[reportPrivateUsage]
    return ", ".join(
        f"{frame.f_code.co_name} ({os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno})"
        for thread in threads
        if (frame := frames.get(thread)) is not None
    )


_ = atexit.register(_at_exit)


#: What the program's signal handlers raised in the main thread while its fork waited.
_raised: list[BaseException] = []


def _before_fork() -> None:
    for _ in range(2):  # The second signal ends the wait.
        try:
            return _finish_imports()
        except BaseException as raised:
            if threading.current_thread() is not threading.main_thread():
                raise
            _raised.append(raised)


def _after_fork() -> None:
    if _raised and threading.current_thread() is threading.main_thread():
        exits = [raised for raised in _raised if isinstance(raised, SystemExit)]
        first = (exits or _raised)[0]
        _raised.clear()
        raise_after_hook(first)


def raise_after_hook(raised: BaseException) -> None:
    """Raise it in the main thread once a hook of Python's that runs there, and calls this, is over.

    Python only prints what a fork's hook or a finalizer raises.
    """
    main = threading.main_thread().ident or 0
    caller = sys._getframe(2)  # pyright: ignore[reportPrivateUsage]
    while caller.f_code.co_filename == weakref.__file__ and caller.f_back is not None:
        caller = caller.f_back
    at = caller.f_lasti

    def in_the_hook() -> bool:
        frame = sys._current_frames().get(main)  # pyright: ignore[reportPrivateUsage]
        if frame is caller or caller.f_lasti != at:
            return False
        while frame is not None and frame is not caller:
            frame = frame.f_back
        return frame is not None

    over, told = threading.Event(), threading.Event()

    def tell(*_: object) -> None:
        # Another thread of ours may send the same signal, also while the hook still runs.
        if not over.is_set() or told.is_set():
            return
        told.set()
        if urgent is not None and signal.getsignal(urgent) is tell:
            signal.signal(urgent, before)
        raise raised

    def ask() -> None:
        while in_the_hook():
            time.sleep(0.001)
        over.set()
        for _ in range(50):
            if urgent is None:
                break
            signal.pthread_kill(main, urgent)
            if told.wait(0.02):
                return
        # The program may have put a handler of its own in place.
        sys.modules["rlmesh._rlmesh"].ask_thread(main, tell)

    # A signal also ends a call that the main thread waits in. Windows has none to spare.
    urgent = getattr(signal, "SIGURG", None)
    if urgent is not None:
        before = signal.getsignal(urgent) or signal.SIG_DFL
        signal.signal(urgent, tell)
    threading.Thread(target=ask, daemon=True).start()


def _finish_imports() -> None:
    """Wait for the modules of ours that another thread is importing, as a first run does.

    A forked child would wait for that thread for ever. The wait has an end, as that thread may need
    a lock that this one holds.
    """
    locks = getattr(sys.modules.get("importlib._bootstrap"), "_module_locks", {})
    ends, here = time.monotonic() + _IMPORTS_S, _thread.get_ident()
    while time.monotonic() < ends:
        held = [lock() for name, lock in list(locks.items()) if _is_ours(name)]
        if all(lock is None or lock.owner in (None, here) for lock in held):
            return
        time.sleep(0.001)


def _is_ours(name: object) -> bool:
    return isinstance(name, str) and name.startswith("rlmesh.")


def _forget() -> None:
    _raised.clear()
    # They run on the parent's threads, which a forked child does not have.
    bindings.clear()
    serving_models.clear()
    env_servers.clear()
    for model in living_models:
        model._renew_in_child()  # pyright: ignore[reportPrivateUsage]


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork, after_in_parent=_after_fork, after_in_child=_forget
    )
