from __future__ import annotations

import contextlib
import contextvars
import inspect
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base import LifecycleCallback


def _random_only(observation: object) -> object:  # pyright: ignore[reportUnusedFunction]
    _ = observation
    raise TypeError(
        "RANDOM_SAMPLE samples the env's action space: run or bind it to an env"
    )


def accepts_episode_id(callback: LifecycleCallback) -> bool:
    try:
        params = list(inspect.signature(callback).parameters.values())
    except (TypeError, ValueError):
        return False
    if any(p.kind is p.VAR_POSITIONAL for p in params):
        return True
    return any(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params)


def _episode_end_hook(  # pyright: ignore[reportUnusedFunction]
    callback: LifecycleCallback | None,
) -> Callable[[str], None] | None:
    if callback is None:
        return None
    if accepts_episode_id(callback):
        return callback

    def without_id(_episode_id: str) -> None:
        callback()

    return without_id


_suppress_autoload: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "rlmesh_suppress_model_autoload", default=False
)


@contextlib.contextmanager
def suppress_autoload() -> Iterator[None]:
    """Build a model without its automatic ``load()``, for a caller that loads it with a binding."""
    token = _suppress_autoload.set(True)
    try:
        yield
    finally:
        _suppress_autoload.reset(token)
