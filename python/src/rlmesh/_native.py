from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, TypeVar, final

from ._client import RemoteEnvBase, RemoteVectorEnvBase
from ._models.base import ModelBase
from ._sandbox import SandboxEnvBase, SandboxVectorEnvBase
from ._sandbox._model import SandboxModel
from ._upgrade import RemoteModel
from ._value_conversion import ValueBridge, identity_bridge
from .types import Value

if TYPE_CHECKING:
    from typing_extensions import TypeVar as _DefaultTypeVar

    _ObsT = _DefaultTypeVar("_ObsT", default=Value)
    _ActT = _DefaultTypeVar("_ActT", default=Value)
else:
    _ObsT = TypeVar("_ObsT")
    _ActT = TypeVar("_ActT")


@final
class RemoteEnv(RemoteEnvBase[Value, Value]):
    """Client for one environment, in RLMesh's own values; :class:`rlmesh.numpy.RemoteEnv` gives NumPy."""

    _bridge: ClassVar[ValueBridge] = identity_bridge


@final
class RemoteVectorEnv(RemoteVectorEnvBase[Value, Value]):
    """Client for a vector environment, in RLMesh's own values.

    :class:`rlmesh.numpy.RemoteVectorEnv` gives NumPy.
    """

    _bridge: ClassVar[ValueBridge] = identity_bridge


class Model(ModelBase[_ObsT, _ActT]):
    """Model over RLMesh's own values: wrap a predict callable, or subclass it."""

    _bridge: ClassVar[ValueBridge] = identity_bridge


@final
class SandboxEnv(SandboxEnvBase[Value, Value]):
    """One environment in a Docker container of its own, stopped on close (experimental)."""

    _bridge: ClassVar[ValueBridge] = identity_bridge


@final
class SandboxVectorEnv(SandboxVectorEnvBase[Value, Value]):
    """A vector environment in a Docker container of its own, stopped on close (experimental)."""

    _bridge: ClassVar[ValueBridge] = identity_bridge


__all__ = [
    "Model",
    "RemoteEnv",
    "RemoteModel",
    "RemoteVectorEnv",
    "SandboxEnv",
    "SandboxModel",
    "SandboxVectorEnv",
]
