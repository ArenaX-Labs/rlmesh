"""What this process has open, closed when the interpreter exits."""

from __future__ import annotations

import atexit
import contextlib
import os
import sys
import time
import weakref
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._binding import Binding
    from .base import ModelBase

#: Models serving in this process, by ``id``, held weakly.
_serving_models: weakref.WeakValueDictionary[int, ModelBase[Any, Any]] = (
    weakref.WeakValueDictionary()
)
#: The bindings of this process.
_bindings: weakref.WeakSet[Binding[Any, Any]] = weakref.WeakSet()

_LIMIT_S = 5.0


def _close_bindings() -> None:
    """Close every binding still open when the interpreter exits.

    The traceback of an uncaught error keeps a function's bindings until Python ends the threads
    their close needs, and then the close never returns. An env or a hook that is stuck gets
    ``_LIMIT_S`` for all of them.
    """
    ends = time.monotonic() + _LIMIT_S
    closed = [
        binding._native.close_at_exit(max(0.0, ends - time.monotonic()))  # pyright: ignore[reportPrivateUsage]
        for binding in list(_bindings)
    ]
    if not all(closed):
        print(
            f"rlmesh: a binding did not close within {_LIMIT_S:g} s; "
            "the program ends without it",
            file=sys.stderr,
            flush=True,
        )


def _close_serving_models() -> None:
    """Close every model still serving when the interpreter exits.

    A serve left running (typically on a daemon thread) keeps native threads
    calling into Python, and one that does so once finalization has begun
    kills the process with a signal. ``atexit`` runs while the interpreter is
    still whole, and ``close()`` is how a serve is stopped: it drains the serve,
    waits for in-flight calls and fires the close hook, as the serve's own end
    would. A model already closed is a no-op.
    """
    for model in list(_serving_models.values()):
        with contextlib.suppress(Exception):
            model.close()


_ = atexit.register(_close_serving_models)
_ = atexit.register(_close_bindings)
if hasattr(os, "register_at_fork"):
    # They serve on the parent's threads, which a forked child does not have.
    os.register_at_fork(after_in_child=_serving_models.clear)
