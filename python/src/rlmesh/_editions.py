"""Where a workflow edition is declared, and which declaration wins."""

from __future__ import annotations

import contextlib
import contextvars
import re
from typing import TYPE_CHECKING, cast

from ._load_native import load_native

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = [
    "WorkflowEditionWarning",
    "current_workflow_edition",
    "edition_declared_by",
    "resolve_workflow_edition",
]


class WorkflowEditionWarning(UserWarning):
    """The category of rlmesh's workflow-edition warnings: filter by it, not by message."""


def current_workflow_edition() -> str:
    """The newest ``YYYY.MM`` edition this build knows: the value to declare.

    A class that declares none runs at the oldest one, so a new edition never moves it.
    """
    return str(load_native("current_workflow_edition")())


def validate_workflow_edition(edition: str) -> str:
    return str(load_native("validate_workflow_edition")(edition))


def edition_declared_by(source: object) -> str | None:
    """The nearest declaration: the instance, each class in turn, the env inside a Gymnasium wrapper.

    On a type that is not rlmesh's, ``edition`` counts only in the ``YYYY.MM`` shape: such a type may
    use the name for something else.
    """
    cls = source if isinstance(source, type) else type(source)
    owned = _is_rlmesh_type(cls)
    holders: list[object] = [] if isinstance(source, type) else [source]
    holders.extend(cls.__mro__)
    for holder in holders:
        declared = declared_on(holder, owned=owned)
        if declared is not None:
            return declared
    wrapped = getattr(source, "__dict__", {}).get("env")
    if wrapped is not None and hasattr(cls, "unwrapped"):
        return edition_declared_by(wrapped)
    return None


def declared_on(holder: object, *, owned: bool = True) -> str | None:
    """The edition ``holder`` itself sets, ignoring what it inherits."""
    attrs = cast("dict[str, object]", getattr(holder, "__dict__", {}))
    edition = attrs.get("edition")
    name = (
        holder.__qualname__
        if isinstance(holder, type)
        else f"this {type(holder).__qualname__}"
    )
    if "workflow_edition" in attrs:
        raise ValueError(f"{name} sets workflow_edition, which is now called edition")
    if owned and edition is not None and not isinstance(edition, str):
        raise TypeError(
            f"{name} sets edition = {edition!r}; it is a string, such as "
            f'edition = "{current_workflow_edition()}"'
        )
    if not isinstance(edition, str) or not edition.strip():
        return None
    return edition if owned or _EDITION_SHAPE.fullmatch(edition) else None


_EDITION_SHAPE = re.compile(r"\s*\d{4}\.\d{2}\s*")


def _is_rlmesh_type(cls: type) -> bool:
    from ._authoring import EnvFactory
    from ._models.base import ModelBase

    return issubclass(cls, (EnvFactory, ModelBase))


def resolve_workflow_edition(declared: str | None = None) -> str:
    return str(load_native("resolve_workflow_edition")(declared))


_UNSAID = object()
_declared: contextvars.ContextVar[object] = contextvars.ContextVar(
    "rlmesh_declared_workflow_edition", default=_UNSAID
)


@contextlib.contextmanager
def declaring(declared: object) -> Iterator[None]:
    """Make ``declared`` the edition an :class:`~rlmesh.EnvServer` built inside declares."""
    token = _declared.set(declared if isinstance(declared, str) else None)
    try:
        yield
    finally:
        _declared.reset(token)


def declared_edition(env: object = None) -> str | None:
    """What a server of ``env`` declares: as :func:`declaring` says, else as the env does."""
    declared = _declared.get()
    if declared is _UNSAID:
        return edition_declared_by(env)
    return cast("str | None", declared)
