from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

__all__ = ["Variant"]


class Variant:
    """One named environment in an :class:`~rlmesh.EnvFactory`'s catalog, such as one task of a benchmark.

    Args:
        id: Unique within the factory. Take the benchmark's own name, not an index, which points
            elsewhere once the benchmark reorders.
        params: The ``make`` arguments that tell it apart; leave the free ones out.
        metadata: Shown with it. ``name`` is its title.
    """

    __slots__ = ("id", "metadata", "params")

    def __init__(self, id: str, params: Mapping[str, Any], /, **metadata: Any) -> None:
        if not isinstance(cast("object", params), Mapping):
            raise ValueError(
                f"Variant params must be a mapping of make() kwargs; got "
                f"{type(params).__name__}"
            )
        self.id = id
        self.params = dict(params)
        self.metadata = metadata

    def __repr__(self) -> str:
        return (
            f"Variant(id={self.id!r}, params={self.params!r}, "
            f"metadata={self.metadata!r})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Variant):
            return NotImplemented
        return (
            self.id == other.id
            and self.params == other.params
            and self.metadata == other.metadata
        )
