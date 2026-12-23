"""The models serving in this process, closed when the interpreter exits."""

from __future__ import annotations

import atexit
import contextlib
import os
import weakref
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .base import ModelBase

_serving_models: weakref.WeakValueDictionary[int, ModelBase[Any, Any]] = (
    weakref.WeakValueDictionary()
)


def _close_serving_models() -> None:
    """A serve still running at finalization calls into Python from native threads, which kills the process."""
    for model in list(_serving_models.values()):
        with contextlib.suppress(Exception):
            model.close()


_ = atexit.register(_close_serving_models)
if hasattr(os, "register_at_fork"):
    # They serve on the parent's threads, which a forked child does not have.
    os.register_at_fork(after_in_child=_serving_models.clear)
