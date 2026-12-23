"""A custom rotation encoding layered on a known base encoding."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

from ..._rlmesh import ROTATION_DIMS
from .vocabularies import RotationEncoding

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from ...numpy import NumpyArray

RotationTransform: TypeAlias = Callable[["NumpyArray"], "ArrayLike"]

# Stands for a callable that stayed in its process; a spec with it cannot be run.
LOCAL_ARM = "<local>"


@dataclass(frozen=True)
class CustomEncoding:
    """A rotation packing layered on a native ``base`` encoding.

    The field resolves as its ``base``, and the arms repack it in the process that
    holds them. The packing keeps the base's width.

    Attributes:
        base: The native encoding the field resolves as.
        from_base: ``base -> custom``, for a model state part. A callable, or a
            ``"module:callable"`` string that only describes it and cannot be
            run yet. A callable is published as the marker ``<local>``.
        to_base: ``custom -> base``, for an action component, in the same forms.
        name: Display name shown by :meth:`Adapter.explain`.
    """

    base: RotationEncoding
    from_base: RotationTransform | str | None = None
    to_base: RotationTransform | str | None = None
    name: str = "custom"

    def __post_init__(self) -> None:
        if self.base not in ROTATION_DIMS:
            raise ValueError(
                "CustomEncoding.base must be a native rotation encoding "
                f"{sorted(ROTATION_DIMS)}, got {self.base!r}"
            )
        if self.from_base is None and self.to_base is None:
            raise ValueError(
                "CustomEncoding needs at least one of from_base (observation "
                "side) or to_base (action side)"
            )
        arms = [arm for arm in (self.from_base, self.to_base) if arm is not None]
        if any(isinstance(arm, str) for arm in arms) and any(
            not isinstance(arm, str) for arm in arms
        ):
            raise ValueError(
                "CustomEncoding arms must agree: both in-process callables or "
                "both 'module:callable' entrypoint strings, not a mix"
            )

    @property
    def is_entrypoint(self) -> bool:
        """Whether the arms are ``module:callable`` strings (serializable)."""
        return isinstance(self.from_base, str) or isinstance(self.to_base, str)

    @property
    def width(self) -> int:
        """Element width of the base (and therefore custom) encoding."""
        return int(ROTATION_DIMS[self.base])


__all__ = ["LOCAL_ARM", "CustomEncoding", "RotationTransform"]
