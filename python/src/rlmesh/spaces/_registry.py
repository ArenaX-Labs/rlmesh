from __future__ import annotations

from typing import Any, cast, overload

from .._rlmesh import space_spec_from_gym_space
from .._value_conversion import ValueBridge, identity_bridge
from ..specs import SpaceSpec
from ..types import Value
from ._base import OutputT, Space
from .box import Box
from .dict import Dict
from .discrete import Discrete
from .multi_binary import MultiBinary
from .multi_discrete import MultiDiscrete
from .text import Text
from .tuple import Tuple

_SPACE_BY_KIND: dict[str, type[Space[Any]]] = {
    "box": Box,
    "discrete": Discrete,
    "multi_binary": MultiBinary,
    "multi_discrete": MultiDiscrete,
    "text": Text,
    "dict": Dict,
    "tuple": Tuple,
}


@overload
def space_from_spec(spec: SpaceSpec, *, bridge: None = None) -> Space[Value]: ...


@overload
def space_from_spec(spec: SpaceSpec, *, bridge: ValueBridge) -> Space[OutputT]: ...


def space_from_spec(
    spec: SpaceSpec,
    *,
    bridge: ValueBridge | None = None,
) -> Space[OutputT] | Space[Value]:
    """The space of a native spec, with values in ``bridge``'s framework."""
    kind = spec.kind
    cls = _SPACE_BY_KIND.get(kind)
    if cls is None:
        raise ValueError(f"unsupported RLMesh space kind: {kind}")
    space = cast(Any, cls(spec))
    if bridge is None:
        return cast(Space[Value], space._with_bridge(identity_bridge))
    return cast(Space[OutputT], space._with_bridge(bridge))


def from_gymnasium_space(space: object) -> Space[Value]:
    """Convert a Gymnasium or Gym space."""
    return space_from_spec(space_spec_from_gym_space(space))


def to_gymnasium_space(space: Space[Any] | SpaceSpec) -> object:
    """Convert a space or a native spec into a Gymnasium space.

    A ``Text`` of Gymnasium's default characters, letters and digits, comes back with every printable
    ASCII character: RLMesh reads the default as "any text", since an instruction such as "pick the
    cube" has spaces.
    """
    return (space.spec if isinstance(space, Space) else space).to_gym_space()
