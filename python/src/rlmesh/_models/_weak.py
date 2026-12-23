"""What a model keeps that points back at it, held so that it does not keep the model alive.

A model stores its own corners and hands them to its native worker. Held as bound methods they
would be reference cycles, and the model's weights would stay until a garbage collection, long
after the last name for the model is gone.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import weakref
from collections.abc import Callable
from typing import Any, TypeVar

from ._concurrency import is_async

_T = TypeVar("_T")


def weak_self(owner: _T) -> Callable[[], _T]:
    """A call that returns ``owner`` for as long as something else keeps it."""
    ref = weakref.ref(owner)

    def alive() -> _T:
        found = ref()
        if found is None:
            raise ReferenceError(
                "the model is gone: keep a reference to it while its callbacks are in use"
            )
        return found

    return alive


def weakly(owner: object, method: Callable[..., Any]) -> Callable[..., Any]:
    """``method`` with ``owner``, when it is bound to it, held weakly.

    It keeps the method's signature and whether it is ``async``, which decide how it is called.
    """
    if not (inspect.ismethod(method) and method.__self__ is owner):
        return method
    function = method.__func__
    alive = weak_self(owner)
    call: Callable[..., Any]
    if is_async(method):

        async def call_async(*args: Any, **kwargs: Any) -> Any:
            return await function(alive(), *args, **kwargs)

        call = call_async
    else:

        def call_sync(*args: Any, **kwargs: Any) -> Any:
            return function(alive(), *args, **kwargs)

        call = call_sync
    functools.update_wrapper(call, function)
    with contextlib.suppress(TypeError, ValueError):
        call.__signature__ = inspect.signature(method)  # type: ignore[attr-defined]
    return call
