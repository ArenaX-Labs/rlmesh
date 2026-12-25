"""0.1 call shapes 0.2 removed: each raises an error naming its replacement."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import NoReturn, ParamSpec, TypeVar

_P = ParamSpec("_P")
_R = TypeVar("_R")


def removed(old: str, new: str) -> NoReturn:
    raise TypeError(f"{old} is gone in rlmesh 0.2: {new}")


def removed_keyword(
    old: str, new: str
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    return misplaced_keyword(old, f"is gone in rlmesh 0.2: {new}")


def misplaced_keyword(
    old: str, why: str
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """``call(old=...)`` is a ``TypeError`` that goes on with ``why``."""

    def decorate(call: Callable[_P, _R]) -> Callable[_P, _R]:
        @functools.wraps(call)
        def refusing(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            if old in kwargs:
                raise TypeError(f"{call.__name__}({old}=...) {why}")
            return call(*args, **kwargs)

        return refusing

    return decorate


PREFETCH_LEAD = (
    "clock=rlmesh.Clock.stepped(latency=...), the simulated latency in ticks: "
    "prefetch_lead=n is latency=n + 1, and a late chunk now drops the actions "
    "whose ticks have passed"
)


CLOCK_SETTINGS = {
    name: f"is a setting of the clock: pass clock=rlmesh.Clock.stepped({name}=...)"
    for name in ("replan_every", "latency")
}
BIND_HAS_NO_CLOCK = (
    "is not for a binding, whose env waits for the model: pass replan_every=..., the one "
    "setting of a clock that it takes"
)


def Session(*args: object, **kwargs: object) -> NoReturn:  # noqa: N802
    """Removed in 0.2: use ``model.bind(target)``."""
    _ = args, kwargs
    removed(
        "Session",
        "model.bind(target) returns a Binding you step by hand "
        "(reset(), step(), step(action))",
    )


def session(*args: object, **kwargs: object) -> NoReturn:
    """Removed in 0.2: use ``model.bind(target)``."""
    _ = args, kwargs
    removed(
        "rlmesh.session(model, env)",
        "model.bind(target) returns a Binding you step by hand; "
        "rlmesh.session(address) is reserved for the session as a place",
    )


def model_session(self: object, *args: object, **kwargs: object) -> NoReturn:
    """Removed in 0.2: use ``model.bind(target)``."""
    _ = self, args, kwargs
    removed(
        "Model.session(env)",
        "model.bind(target) returns a Binding you step by hand "
        "(reset(), step(), step(action))",
    )


def RemoteModel(*args: object, **kwargs: object) -> NoReturn:  # noqa: N802
    """Removed in 0.2: use ``Model(address)``."""
    _ = args, kwargs
    removed(
        "RemoteModel(...)",
        'Model("host:port/name") wraps the model served there (Model.serve(address, '
        "name=...))",
    )


__all__ = [
    "BIND_HAS_NO_CLOCK",
    "CLOCK_SETTINGS",
    "PREFETCH_LEAD",
    "RemoteModel",
    "Session",
    "misplaced_keyword",
    "model_session",
    "removed",
    "removed_keyword",
    "session",
]
