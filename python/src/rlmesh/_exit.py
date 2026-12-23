"""What rlmesh does when the interpreter exits, while Python is still whole.

Before 3.14 Python ends a thread that runs on past this point by unwinding its stack, which
aborts the process when native code called into the thread's Python. Windows ends threads
without unwinding them, so nothing waits there.

A thread whose code waits for other threads of rlmesh, a ``step`` that starts a run of its own
for example, cannot finish then. The exit gives it up after 5 s, and the program may still abort.
"""

from __future__ import annotations

import atexit
import contextlib
import os
import sys
import time
import weakref
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._models._binding import Binding
    from ._models.base import ModelBase
    from ._server import EnvServer

#: Models serving in this process, by ``id``, held weakly.
serving_models: weakref.WeakValueDictionary[int, ModelBase[Any, Any]] = (
    weakref.WeakValueDictionary()
)
#: The bindings and the env servers of this process.
bindings: weakref.WeakSet[Binding[Any, Any]] = weakref.WeakSet()
env_servers: weakref.WeakSet[EnvServer] = weakref.WeakSet()

_LIMIT_S = 5.0
_TELL_S = 1.0


def _close_bindings() -> None:
    """Close every binding still open.

    The traceback of an uncaught error keeps a function's bindings until Python ends the threads
    their close needs, and then the close never returns. An env or a hook that is stuck gets
    ``_LIMIT_S`` for all of them.
    """
    ends = time.monotonic() + _LIMIT_S
    closed = [
        binding._native.close_at_exit(max(0.0, ends - time.monotonic()))  # pyright: ignore[reportPrivateUsage]
        for binding in list(bindings)
    ]
    if not all(closed):
        print(
            f"rlmesh: a binding did not close within {_LIMIT_S:g} s; "
            "the program ends without it",
            file=sys.stderr,
            flush=True,
        )


def _at_exit() -> None:
    _close_bindings()
    for model in list(serving_models.values()):
        with contextlib.suppress(Exception):
            model.close()
    for server in list(env_servers):
        with contextlib.suppress(Exception):
            server._finalizer()  # pyright: ignore[reportPrivateUsage]
    if sys.version_info < (3, 14) and os.name == "posix":
        native = sys.modules.get("rlmesh._rlmesh")
        if native is not None:
            with contextlib.suppress(KeyboardInterrupt):
                _leave_python(native)
            native.close_gate(sealed=True)


def _leave_python(native: Any) -> bool:
    """Keep rlmesh's threads out of Python from here on, once those in a user's code are out."""
    native.close_gate()
    began = time.monotonic()
    told = False
    while threads := native.threads_inside():
        waited = time.monotonic() - began
        if waited > _LIMIT_S:
            return False
        if waited > _TELL_S and not told:
            told = True
            print(
                f"rlmesh: waiting up to {_LIMIT_S:g} s for {_what_runs(threads)} to return "
                "before Python exits; Ctrl-C ends the wait",
                file=sys.stderr,
                flush=True,
            )
        time.sleep(0.001)
    return True


def _what_runs(threads: list[int]) -> str:
    frames = sys._current_frames()  # pyright: ignore[reportPrivateUsage]
    return ", ".join(
        f"{frame.f_code.co_name} ({os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno})"
        for thread in threads
        if (frame := frames.get(thread)) is not None
    )


_ = atexit.register(_at_exit)


def _forget() -> None:
    # They serve on the parent's threads, which a forked child does not have.
    serving_models.clear()
    env_servers.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget)
