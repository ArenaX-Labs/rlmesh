"""The models serving in this process, closed when the interpreter exits."""

from __future__ import annotations

import atexit
import contextlib
import os
import weakref
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .base import ModelBase

#: Models serving in this process, by ``id``, held weakly.
_serving_models: weakref.WeakValueDictionary[int, ModelBase[Any, Any]] = (
    weakref.WeakValueDictionary()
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
if hasattr(os, "register_at_fork"):
    # They serve on the parent's threads, which a forked child does not have.
    os.register_at_fork(after_in_child=_serving_models.clear)
