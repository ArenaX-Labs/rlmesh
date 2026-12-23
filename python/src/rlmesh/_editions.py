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
    """The nearest declaration: the instance, then each class in method resolution order.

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
    return None


def declared_on(holder: object, *, owned: bool = True) -> str | None:
    """The edition ``holder`` itself sets, ignoring what it inherits."""
    attrs = cast("dict[str, object]", getattr(holder, "__dict__", {}))
    edition = _set_value(attrs.get("edition"))
    if edition is not None and not owned and not _EDITION_SHAPE.fullmatch(edition):
        edition = None
    other = _set_value(attrs.get("workflow_edition"))
    if edition is not None and other is not None and edition.strip() != other.strip():
        name = (
            holder.__qualname__
            if isinstance(holder, type)
            else f"this {type(holder).__qualname__}"
        )
        raise ValueError(
            f"{name} sets edition = {edition!r} and workflow_edition = {other!r}, "
            "which declare different editions; set one"
        )
    return edition if edition is not None else other


_EDITION_SHAPE = re.compile(r"\s*\d{4}\.\d{2}\s*")


def _set_value(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _is_rlmesh_type(cls: type) -> bool:
    from ._authoring import EnvFactory
    from ._models.base import ModelBase

    return issubclass(cls, (EnvFactory, ModelBase))


def resolve_workflow_edition(declared: str | None = None) -> str:
    return str(load_native("resolve_workflow_edition")(declared))


_declared: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "rlmesh_declared_workflow_edition", default=None
)


@contextlib.contextmanager
def declaring(declared: object) -> Iterator[None]:
    """Make ``declared`` the edition an :class:`~rlmesh.EnvServer` built inside declares."""
    token = _declared.set(declared if isinstance(declared, str) else None)
    try:
        yield
    finally:
        _declared.reset(token)


def declared_edition() -> str | None:
    return _declared.get()
