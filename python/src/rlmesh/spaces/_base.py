from __future__ import annotations

from typing import ClassVar, Generic, TypeVar, cast

from .._rlmesh import Space as _SpaceHandle
from .._value_conversion import ValueBridge, identity_bridge
from ..specs import SpaceSpec
from ..types import Value
from ._internals import spec_to_dict

OutputT = TypeVar("OutputT")
NewOutputT = TypeVar("NewOutputT")


class Space(Generic[OutputT]):
    """Base of every space."""

    __slots__: ClassVar[tuple[str, ...]] = ("_bridge", "_native", "_spec")

    def __init__(self, spec: SpaceSpec) -> None:
        self._spec: SpaceSpec = spec
        self._native: _SpaceHandle | None = None
        self._bridge: ValueBridge = identity_bridge

    @property
    def spec(self) -> SpaceSpec:
        """The native spec behind it."""
        return self._spec

    @property
    def kind(self) -> str:
        """Its kind, such as ``box``."""
        return self._spec.kind

    @property
    def shape(self) -> list[int]:
        """The shape of a value, for a space of tensors."""
        return self._spec.shape

    @property
    def dtype(self) -> str:
        """The element dtype."""
        return self._spec.dtype

    def seed(self, seed: int | None = None) -> int:
        """Restart the samples from ``seed``, or from a fresh one, which is returned."""
        return self._native_space().seed(seed)

    def sample(self) -> OutputT:
        """Draw a value."""
        return cast(
            OutputT, self._bridge.decode(cast("Value", self._native_space().sample()))
        )

    def contains(self, value: object) -> bool:
        """Whether ``value`` belongs to this space."""
        return self._native_space().contains(self._bridge.encode(value))

    def to_gymnasium_space(self) -> object:
        """This space as a Gymnasium space."""
        from ._conversion import to_gymnasium_space

        return to_gymnasium_space(self)

    def _native_space(self) -> _SpaceHandle:
        native = self._native
        if native is None:
            native = self._spec.to_space()
            self._native = native
        return native

    def _with_bridge(self, bridge: ValueBridge) -> Space[NewOutputT]:
        space = cast(Space[NewOutputT], self)
        space._bridge = bridge
        return space

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Space):
            return NotImplemented
        return spec_to_dict(self._spec) == spec_to_dict(other._spec)

    def __repr__(self) -> str:
        return repr(self._spec)

    def __getattr__(self, name: str) -> object:
        # copy, pickle and inspect probe for these.
        if name.startswith("_"):
            raise AttributeError(name)
        raise AttributeError(
            f"{self.__class__.__name__!s} has no attribute {name!r}. "
            + "For Gymnasium compatibility, convert this space with "
            + "`rlmesh.spaces.to_gymnasium_space(...)`."
        )


def native_space(spec: SpaceSpec) -> Space[Value]:
    # The registry imports the kinds that hold children.
    from ._registry import space_from_spec

    return space_from_spec(spec)
