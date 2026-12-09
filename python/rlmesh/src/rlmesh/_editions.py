"""Where a workflow edition is declared, and which declaration wins."""

from __future__ import annotations

import contextlib
import contextvars
from typing import TYPE_CHECKING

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
    """The category of rlmesh's workflow-edition warnings.

    Filter it by category (``warnings.filterwarnings("ignore",
    category=rlmesh.WorkflowEditionWarning)``) rather than by message.
    """


def current_workflow_edition() -> str:
    """The newest ``YYYY.MM`` edition this build knows.

    The value to paste into a declaration (``"2026.12"``), the same on a release,
    prerelease and source build. A participant that declares none runs at the
    oldest edition this build knows instead, so a new edition never moves it.
    """
    return str(load_native("current_workflow_edition")())


def validate_workflow_edition(edition: str) -> str:
    """Return ``edition`` trimmed, or raise :class:`ValueError` for one this build does not know."""
    return str(load_native("validate_workflow_edition")(edition))


def edition_declared_by(source: object) -> str | None:
    """The edition ``source`` declares as ``edition``, or under the older name ``workflow_edition``.

    Raises:
        ValueError: If both are set to different editions.
    """

    def named(name: str) -> str | None:
        value = getattr(source, name, None)
        return value if isinstance(value, str) and value.strip() else None

    edition, older = named("edition"), named("workflow_edition")
    if edition is not None and older is not None and edition.strip() != older.strip():
        raise ValueError(
            f"edition = {edition!r} and workflow_edition = {older!r} declare different "
            "editions; declare one, as edition"
        )
    return edition if edition is not None else older


def resolve_workflow_edition(declared: str | None = None) -> str:
    """The workflow edition a participant runs at.

    Args:
        declared: The in-source declaration (``EnvFactory.edition`` /
            ``Model.edition``; see :func:`edition_declared_by`).

    Returns:
        ``declared``, else the oldest edition this build knows; validated
        and trimmed.

    Raises:
        ValueError: If the winner names an edition this build does not know.
    """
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
    """The edition the innermost :func:`declaring` names, if any."""
    return _declared.get()
