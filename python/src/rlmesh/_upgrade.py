"""0.1 call shapes 0.2 removed: each raises an error naming its replacement."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import NoReturn, ParamSpec, TypeVar

_P = ParamSpec("_P")
_R = TypeVar("_R")


def refuse_v1_address(where: str, address: str) -> None:
    """Callers expand a bare ``host:port`` first, which is an env's address."""
    from ._client._endpoint import redact_address
    from ._rlmesh import is_v2_address

    scheme, separator, _ = address.strip().partition("://")
    legacy_scheme = bool(separator) and scheme not in {"rlmesh", "lockstep"}
    if not legacy_scheme and is_v2_address(address):
        return
    port = address.strip()
    if port.isascii() and port.isdigit():
        raise ValueError(
            f'{where}({port!r}): "{port}" is a bare port, which names no host: write '
            f'":{port}" for this machine\'s port {port} (or "host:{port}")'
        )
    raise ValueError(
        f"{where}({redact_address(address)!r}): v1 endpoints need RLMesh 0.1; "
        "serve with rlmesh.serve / pass the session address"
    )


def removed(old: str, new: str) -> NoReturn:
    raise TypeError(f"{old} is gone in rlmesh 0.2: {new}")


def removed_keyword(
    old: str, new: str
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    def decorate(call: Callable[_P, _R]) -> Callable[_P, _R]:
        @functools.wraps(call)
        def refusing(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            if old in kwargs:
                removed(f"{call.__name__}({old}=...)", new)
            return call(*args, **kwargs)

        return refusing

    return decorate


PREFETCH_LEAD = (
    "clock=rlmesh.Clock.stepped(latency=...), the simulated latency in ticks: "
    "prefetch_lead=n is latency=n + 1, and a late chunk now drops the actions "
    "whose ticks have passed"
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
    "PREFETCH_LEAD",
    "RemoteModel",
    "Session",
    "model_session",
    "refuse_v1_address",
    "removed",
    "removed_keyword",
    "session",
]
