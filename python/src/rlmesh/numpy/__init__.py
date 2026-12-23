"""NumPy-backed RLMesh clients and tensor helpers."""

from __future__ import annotations

import importlib
from abc import ABC
from typing import TYPE_CHECKING, Any, ClassVar, TypeAlias, TypeVar, cast, final

from .._authoring import EnvFactory as _EnvFactory
from .._client import RemoteEnvBase, RemoteVectorEnvBase
from .._client._gym import GymEnv, GymVectorEnv
from .._models.base import ModelBase
from .._rlmesh import Tensor
from .._robots._robot import Robot as _Robot
from .._sandbox import (
    SandboxBuild,
    SandboxEnvBase,
    SandboxInfo,
    SandboxRuntime,
    SandboxVectorEnvBase,
)
from .._sandbox._model import SandboxModel
from .._upgrade import RemoteModel
from .._value_conversion import UNHANDLED, FrameworkBridge, ValueBridge
from ..spaces import Space
from ..spaces import space_from_spec as _space_from_spec
from ..specs import SpaceSpec
from ..types import PrimitiveValue, Value

if TYPE_CHECKING:
    import numpy as np
    from typing_extensions import TypeVar as _DefaultTypeVar

    NumpyArray: TypeAlias = np.ndarray[Any, Any]
    NumpyValue: TypeAlias = (
        PrimitiveValue
        | NumpyArray
        | list["NumpyValue"]
        | tuple["NumpyValue", ...]
        | dict[str, "NumpyValue"]
    )
    _ObsT = _DefaultTypeVar("_ObsT", default=NumpyValue)
    _ActT = _DefaultTypeVar("_ActT", default=NumpyValue)
else:
    NumpyArray: TypeAlias = object
    NumpyValue: TypeAlias = (
        PrimitiveValue
        | NumpyArray
        | list["NumpyValue"]
        | tuple["NumpyValue", ...]
        | dict[str, "NumpyValue"]
    )
    _ObsT = TypeVar("_ObsT")
    _ActT = TypeVar("_ActT")


def ensure_available() -> None:
    """Raise if NumPy is not installed."""
    try:
        _ = importlib.import_module("numpy")
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "rlmesh.numpy requires numpy. Install rlmesh[numpy]."
        ) from exc


def asarray(tensor: Tensor | bool | int | float) -> NumpyArray:
    """A writable NumPy array copied from an RLMesh tensor; a number becomes a 0-d array.

    For a read-only view that copies nothing, use ``numpy.from_dlpack(tensor)``.
    """
    ensure_available()
    import numpy as np

    if not isinstance(tensor, Tensor):
        return cast(NumpyArray, np.asarray(tensor))
    shape = tuple(tensor.shape)
    dtype = np.dtype(tensor.dtype)
    view = cast("Any", np.frombuffer(cast("Any", tensor), dtype=dtype))
    return cast(NumpyArray, view.reshape(shape if shape else ()).copy())


def from_array(array: object) -> Tensor | PrimitiveValue:
    """A NumPy array as an RLMesh tensor, a scalar as a Python number."""
    ensure_available()
    import numpy as np

    if isinstance(array, np.generic):
        return cast(PrimitiveValue, array.item())
    if not isinstance(array, np.ndarray):
        raise TypeError("from_array() expects a numpy.ndarray or numpy scalar")
    ndarray = cast(NumpyArray, array)
    if ndarray.ndim == 0:
        return cast(PrimitiveValue, ndarray.item())
    if str(ndarray.dtype) == "bfloat16":
        raise ValueError("bfloat16 is not supported on the wire; cast to float32 first")
    contiguous = cast(NumpyArray, np.ascontiguousarray(ndarray))
    return Tensor(
        _element_bytes(contiguous), list(contiguous.shape), str(contiguous.dtype)
    )


def _element_bytes(contiguous: NumpyArray) -> object:
    try:
        return memoryview(cast("Any", contiguous)).cast("B")
    except (BufferError, TypeError, ValueError):
        return contiguous.tobytes(order="C")


def _encode_leaf(value: object) -> object:
    import numpy as np

    if isinstance(value, np.generic | np.ndarray):
        return from_array(cast(NumpyArray, value))
    return UNHANDLED


def _stack_leaf(values: list[object]) -> object:
    import numpy as np

    # A None leaf would silently become an object array.
    if any(v is None for v in values):
        raise ValueError(
            f"cannot fuse a None observation leaf across {len(values)} lanes; a "
            "batched predict needs every lane to return a value for every leaf"
        )
    if isinstance(values[0], (str, bytes)):
        return list(values)
    try:
        return np.stack([np.asarray(v) for v in values])
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"cannot fuse a ragged observation leaf across {len(values)} lanes "
            "(per-lane shapes differ); a batched predict needs every non-text leaf "
            "to stack into [N, ...]"
        ) from exc


def _unstack_leaf(value: object, n: int) -> list[object]:
    import numpy as np

    if isinstance(value, np.ndarray):
        arr = cast(Any, value)
        if arr.ndim >= 1 and arr.shape[0] == n:
            return list(arr)
        raise ValueError(
            f"a batched predict corner must return leaves with leading batch axis "
            f"{n}; got a numpy array of shape {arr.shape}"
        )
    seq = cast("list[object] | tuple[object, ...]", value)
    if isinstance(value, (list, tuple)) and len(seq) == n:
        return list(seq)
    raise ValueError(
        f"cannot split a batched action leaf of type "
        f"{type(cast(object, value)).__name__} into "
        f"{n} lanes; return one batched value (leaves [{n}, ...]) or a "
        f"per-lane list of {n} actions"
    )


_numpy_bridge: ValueBridge = FrameworkBridge(
    name="numpy",
    ensure_available=ensure_available,
    decode_leaf=asarray,
    encode_leaf=_encode_leaf,
    stack_leaf=_stack_leaf,
    unstack_leaf=_unstack_leaf,
)


def space_from_spec(spec: SpaceSpec) -> Space[NumpyValue]:
    """The space of a native spec, with NumPy values."""
    return _space_from_spec(spec, bridge=_numpy_bridge)


@final
class RemoteEnv(RemoteEnvBase[NumpyValue, NumpyValue], GymEnv):  # pyright: ignore[reportIncompatibleMethodOverride, reportIncompatibleVariableOverride]
    """NumPy client for one environment: arrays come and go as NumPy arrays.

    An action may also be a list or a number; it is cast to the space's dtype, and an integer that
    does not fit is refused. With Gymnasium installed it is a ``gymnasium.Env`` with the env's own spaces.

    Args:
        address: The env's address: ``"127.0.0.1:5555"`` (short for ``"127.0.0.1:5555/env"``),
            ``"lab:7447/cartpole"``, or the one an ``EnvServer`` reports.
        connect_timeout_seconds: Optional dial timeout.
        request_timeout_seconds: Optional timeout per call; ``None`` waits for as long as it takes.

    Examples:
        >>> from rlmesh.numpy import RemoteEnv
        >>> env = RemoteEnv("127.0.0.1:5555")
        >>> observation, info = env.reset(seed=42)
        >>> observation, reward, terminated, truncated, info = env.step(0)
        >>> env.close()
    """

    _bridge: ClassVar[ValueBridge] = _numpy_bridge
    _gym: ClassVar[bool] = True


@final
class RemoteVectorEnv(RemoteVectorEnvBase[NumpyValue, NumpyValue], GymVectorEnv):  # pyright: ignore[reportIncompatibleMethodOverride, reportIncompatibleVariableOverride]
    """NumPy client for a vectorized environment: batches come and go as NumPy arrays.

    With Gymnasium installed it is a ``gymnasium.vector.VectorEnv``.

    Args:
        address: The env's address, as for :class:`RemoteEnv`.
        connect_timeout_seconds: Optional dial timeout.
        request_timeout_seconds: Optional timeout per call; ``None`` waits for as long as it takes.

    Examples:
        >>> from rlmesh.numpy import RemoteVectorEnv
        >>> envs = RemoteVectorEnv("127.0.0.1:5555")
        >>> observations, infos = envs.reset(seed=42)
        >>> actions = [envs.single_action_space.sample() for _ in range(envs.num_envs)]
        >>> observations, rewards, terminations, truncations, infos = envs.step(actions)
        >>> envs.close()
    """

    _bridge: ClassVar[ValueBridge] = _numpy_bridge
    _gym: ClassVar[bool] = True


class Model(ModelBase[_ObsT, _ActT]):
    """Model whose ``predict`` works in NumPy arrays: wrap a callable, or subclass it.

    The types of an annotated callable carry over to the model; else they are ``NumpyValue``.

    Examples:
        >>> from rlmesh.numpy import Model
        >>> Model(lambda observation: 0).run(
        ...     "127.0.0.1:5555", seeds=[0]
        ... ).mean_reward  # doctest: +SKIP
        0.0
    """

    _bridge: ClassVar[ValueBridge] = _numpy_bridge


@final
class SandboxEnv(SandboxEnvBase[NumpyValue, NumpyValue]):
    """One environment in a Docker container of its own, stopped on close, in NumPy.

    Args:
        source: A Gymnasium id, ``gym://`` or ``hf://`` to build an image, or an image that serves
            an env (``docker://img``, ``img:tag``).
        build: A :class:`SandboxBuild`: how to build; ignored for an image.
        runtime: A :class:`SandboxRuntime`: how to run an image.
        **params: The arguments of the env's ``make``.

    Examples:
        >>> from rlmesh.numpy import SandboxEnv, SandboxBuild
        >>> env = SandboxEnv(
        ...     "CartPole-v1", build=SandboxBuild(packages=["gymnasium==1.3.0"])
        ... )
        >>> observation, info = env.reset(seed=42)
        >>> env.close()
    """

    _bridge: ClassVar[ValueBridge] = _numpy_bridge


@final
class SandboxVectorEnv(SandboxVectorEnvBase[NumpyValue, NumpyValue]):
    """A vector environment in a Docker container of its own, stopped on close, in NumPy.

    Args:
        source: As for :class:`SandboxEnv`.
        num_envs: How many lanes.
        vectorization_mode: ``"sync"`` or ``"async"``; ``None`` lets the container choose.
        build: A :class:`SandboxBuild`: how to build; ignored for an image.
        runtime: A :class:`SandboxRuntime`: how to run an image.
        **params: The arguments of the env's ``make``.

    Examples:
        >>> from rlmesh.numpy import SandboxVectorEnv
        >>> envs = SandboxVectorEnv("CartPole-v1", num_envs=2)
        >>> observations, infos = envs.reset(seed=42)
        >>> envs.close()
    """

    _bridge: ClassVar[ValueBridge] = _numpy_bridge


def _robot_view(tensor: Tensor) -> NumpyArray:
    import numpy as np

    return cast("NumpyArray", np.asarray(tensor))


def _robot_encode_leaf(value: object) -> object:
    dtype = getattr(value, "dtype", None)
    if dtype is not None and not getattr(dtype, "isnative", True):
        return cast("NumpyArray", value).astype(dtype.newbyteorder("="))
    return UNHANDLED


class _RobotBridge(FrameworkBridge):
    _ndarray: type | None = None

    def encode(self, value: object) -> Value:
        ndarray = self._ndarray
        if ndarray is None:
            self.ensure_available()
            import numpy as np

            ndarray = self._ndarray = np.ndarray
        # The extension reads a native-order array over the buffer protocol: skip the tree walk.
        if type(value) is ndarray and cast("NumpyArray", value).dtype.isnative:
            return cast("Value", value)
        return super().encode(value)


_robot_bridge: ValueBridge = _RobotBridge(
    name="numpy",
    ensure_available=ensure_available,
    decode_leaf=_robot_view,
    encode_leaf=_robot_encode_leaf,
    stack_leaf=_stack_leaf,
    unstack_leaf=_unstack_leaf,
)


class Robot(_Robot[NumpyArray]):
    """A :class:`rlmesh.Robot` whose commands are NumPy arrays.

    Each is a read-only view of the runtime's buffer: ``copy()`` it before you write to it.
    """

    _bridge: ClassVar[ValueBridge] = _robot_bridge


class EnvFactory(_EnvFactory, ABC):
    """The same as :class:`rlmesh.EnvFactory`, whose default is NumPy."""

    _bridge: ClassVar[ValueBridge | None] = _numpy_bridge


__all__ = [
    "EnvFactory",
    "Model",
    "NumpyValue",
    "RemoteEnv",
    "RemoteModel",
    "RemoteVectorEnv",
    "Robot",
    "SandboxBuild",
    "SandboxEnv",
    "SandboxInfo",
    "SandboxModel",
    "SandboxRuntime",
    "SandboxVectorEnv",
    "asarray",
    "ensure_available",
    "from_array",
    "space_from_spec",
]
