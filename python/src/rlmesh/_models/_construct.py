"""Building a model besides its corners: the episode-end hook's forms, the random baseline's predict, and the autoload switch."""

from __future__ import annotations

import contextlib
import contextvars
import inspect
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base import LifecycleCallback


def _random_only(observation: object) -> object:  # pyright: ignore[reportUnusedFunction]
    """``Model(RANDOM_SAMPLE)``'s predict: the baseline acts only in a run or binding."""
    _ = observation
    raise TypeError(
        "RANDOM_SAMPLE samples the env's action space: run or bind it to an env"
    )


def accepts_episode_id(callback: LifecycleCallback) -> bool:
    """Whether an episode-end hook wants the ended episode's id.

    ``Model.on_episode_end(self, episode_id="")`` is the full form;
    ``on_episode_end(self)`` stays a valid override (and a bare
    ``on_episode_end=lambda: ...`` stays valid too), so the id is passed only when
    the callback has somewhere to put it.
    """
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
    """Normalize an episode-end hook to the ``(episode_id)`` form the store calls."""
    if callback is None:
        return None
    if accepts_episode_id(callback):
        return callback

    def without_id(_episode_id: str) -> None:
        callback()

    return without_id


# Suppresses the __init__ auto-load on the served path, where load(**binding) runs
# once with resolved params.
_suppress_autoload: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "rlmesh_suppress_model_autoload", default=False
)


@contextlib.contextmanager
def suppress_autoload() -> Iterator[None]:
    """Suppress ``ModelBase``'s ``__init__`` auto-load within the block.

    The served-construction seam: build the worker without loading weights, then
    apply the resolved binding via ``load(**binding)`` once (see
    :func:`rlmesh._bootstrap.loaders.construct_authored_model`).
    """
    token = _suppress_autoload.set(True)
    try:
        yield
    finally:
        _suppress_autoload.reset(token)
