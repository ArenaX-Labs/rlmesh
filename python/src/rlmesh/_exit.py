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
import os
import sys
import threading
import time
import weakref
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._models._binding import Binding
    from ._models.base import ModelBase
    from ._server import EnvServer

#: Every model of this process, by ``id``, held weakly: one may not be hashable.
living_models: weakref.WeakValueDictionary[int, ModelBase[Any, Any]] = (
    weakref.WeakValueDictionary()
)
#: Models serving in this process, by ``id``, held weakly.
serving_models: weakref.WeakValueDictionary[int, ModelBase[Any, Any]] = (
    weakref.WeakValueDictionary()
)
#: The bindings and the env servers of this process.
bindings: weakref.WeakSet[Binding[Any, Any]] = weakref.WeakSet()
env_servers: weakref.WeakSet[EnvServer] = weakref.WeakSet()

#: For the bindings' close and for the threads in a user's code, together.
_LIMIT_S = 5.0
_TELL_S = 1.0
#: At least, also when the bindings used up the limit: such a thread only needs Python's lock.
_ARRIVE_S = 1.0
_IMPORTS_S = 2.0
_PACKAGE = os.path.dirname(__file__)
_PYTHON_STOPS_THREADS = sys.version_info >= (3, 14)


def _at_exit() -> None:
    left = _LIMIT_S
    try:
        # A Ctrl-C ends one of these waits, and the next thing still closes.
        # A binding may drive a model or an env that this process serves.
        with contextlib.suppress(KeyboardInterrupt):
            left = _close_bindings(left)
        for model in list(serving_models.values()):
            with contextlib.suppress(Exception, KeyboardInterrupt):
                model.close()
        for server in list(env_servers):
            # Called through `detach`, as `weakref` ends its finalizers in an exit hook of its own.
            held = server._finalizer.detach()  # pyright: ignore[reportPrivateUsage]
            if held is not None:
                with contextlib.suppress(Exception, KeyboardInterrupt):
                    held[1](*held[2])
    finally:
        native = sys.modules.get("rlmesh._rlmesh")
        if os.name == "posix" and native is not None:
            try:
                with contextlib.suppress(KeyboardInterrupt):
                    _leave_python(native, left)
            finally:
                native.close_gate(sealed=True, last=True)


def _close_bindings(limit: float) -> float:
    """Close every binding still open, and return what is left of ``limit``.

    The traceback of an uncaught error keeps a function's bindings until Python ends the threads
    their close needs, and then the close never returns.
    """
    ends = time.monotonic() + limit
    closed = [
        binding._native.close_at_exit(max(0.0, ends - time.monotonic()))  # pyright: ignore[reportPrivateUsage]
        for binding in list(bindings)
    ]
    if not all(closed):
        _say(f"a binding did not close within {limit:g} s; the program ends without it")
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
            _say(
                f"waiting up to {limit:.0f} s for {what} to return "
                "before Python exits; Ctrl-C ends the wait"
            )
        time.sleep(0.001)
    return True


def _say(text: str) -> None:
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
    if threading.current_thread() is threading.main_thread():
        while _raised:
            raise_after_fork(_raised.pop(0))


def raise_after_fork(raised: BaseException) -> None:
    """Raise it in the main thread once that is out of the fork's hooks, one of which calls this.

    Python only prints what such a hook raises.
    """
    native = sys.modules.get("rlmesh._rlmesh")
    if native is None:
        raise raised
    main, hook = threading.main_thread(), sys._getframe(1)  # pyright: ignore[reportPrivateUsage]
    while hook.f_back is not None and hook.f_code.co_filename.startswith(_PACKAGE):
        hook = hook.f_back
    forks, at = hook, hook.f_lasti

    def in_a_hook() -> bool:
        frame = sys._current_frames().get(main.ident or 0)  # pyright: ignore[reportPrivateUsage]
        if frame is forks or forks.f_lasti != at:
            return False
        while frame is not None and frame is not forks:
            frame = frame.f_back
        return frame is not None

    def ask() -> None:
        while in_a_hook():
            time.sleep(0.001)
        native.ask_thread(main.ident, tell)

    def tell() -> None:
        raise raised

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
    for model in list(living_models.values()):
        model._renew_in_child()  # pyright: ignore[reportPrivateUsage]


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork, after_in_parent=_after_fork, after_in_child=_forget
    )
