"""Box space wrapper."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast, final

from .._rlmesh import box_space_spec
from ..specs import SpaceSpec
from ..types import Value
from ._base import Space
from ._internals import dtype_name, require_float, require_spec_kind, spec_details
from ._internals import shape as normalize_shape
from ._literals import Bound, FloatDTypeLike


def _bound(value: Bound | None, name: str) -> float:
    """An ``int`` stays exact."""
    if isinstance(value, int):
        return value
    return require_float(value, name)


@final
class Box(Space[Value]):
    """Numbers within bounds.

    Args:
        low: Lower bound, or a native spec.
        high: Upper bound.
        shape: The shape of a value.
        dtype: Element dtype.
    """

    __slots__ = ("bounds_kind", "high", "low")
    bounds_kind: str | None
    low: object
    high: object

    def __init__(
        self,
        low: Bound | SpaceSpec,
        high: Bound | None = None,
        shape: Sequence[int] | None = None,
        dtype: FloatDTypeLike = "float32",
    ) -> None:
        spec = (
            require_spec_kind(low, "box")
            if isinstance(low, SpaceSpec)
            else box_space_spec(
                _bound(low, "low"),
                _bound(high, "high"),
                normalize_shape(shape),
                dtype_name(dtype),
            )
        )
        super().__init__(spec)
        details = spec_details(spec)
        self.bounds_kind = cast(str | None, details.get("bounds_kind"))
        self.low = details.get("low")
        self.high = details.get("high")
