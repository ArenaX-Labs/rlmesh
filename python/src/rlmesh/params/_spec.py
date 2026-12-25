from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

ExtraPolicy = Literal["forbid", "passthrough"]


@dataclass(frozen=True)
class Vector:
    """A :class:`Param` type: ``dim`` finite floats, given and passed on as a tuple.

    ``unit`` requires length 1, for a direction or a quaternion.
    """

    dim: int
    unit: bool = False

    def __post_init__(self) -> None:
        if self.dim < 1:
            raise ValueError(f"Vector dim must be >= 1, got {self.dim}")


@dataclass(frozen=True)
class Param:
    """One declared parameter: its values are checked and offered for a sweep.

    The default stays in the signature; a parameter without one is required.

    Args:
        name: The parameter's name in ``make`` or ``load``.
        type: ``int``, ``float``, ``str``, ``bool`` or its name, ``"enum"`` for ``choices`` alone, or
            a :class:`Vector`.
        choices: The values it may take.
        description: Help text.
        group: A heading to show it under.
    """

    name: str
    type: type | str | Vector = "str"
    choices: tuple[Any, ...] | None = None
    description: str = ""
    group: str | None = None


@dataclass(frozen=True)
class ParamSpec:
    """The declared parameters of a factory or a model.

    An argument that neither this nor the signature has is refused before anything is built.
    ``extra="passthrough"`` passes it to the method's own ``**kwargs``.
    """

    params: tuple[Param, ...] = ()
    extra: ExtraPolicy = "forbid"

    def __init__(
        self,
        *params: Param,
        extra: ExtraPolicy = "forbid",
    ) -> None:
        seen: set[str] = set()
        for param in params:
            if param.name in seen:
                raise ValueError(
                    f"ParamSpec declares parameter {param.name!r} more than once"
                )
            seen.add(param.name)
        object.__setattr__(self, "params", tuple(params))
        object.__setattr__(self, "extra", extra)


__all__ = ["Param", "ParamSpec", "Vector"]
