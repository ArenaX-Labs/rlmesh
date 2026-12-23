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
    """Return a writable NumPy array copied from an RLMesh tensor.

    Always copies: the returned array owns a fresh buffer (exactly one copy of
    the tensor bytes, taken through a zero-copy buffer-protocol view), so it is
    writable, never aliases the wire buffer, and matches Gymnasium, where
    ``reset``/``step`` observations are writable (idioms such as
    ``obs /= 255.0`` work). Scalar primitives (``bool``/``int``/``float``) are
    accepted for symmetry with :func:`rlmesh.torch.as_tensor` and become 0-d
    arrays. For an opt-in zero-copy view that shares the tensor buffer, use the
    buffer protocol or DLPack directly (for example
    ``numpy.from_dlpack(tensor)``), treating the result as read-only.

    Args:
        tensor: RLMesh tensor or scalar primitive to convert.

    Returns:
        A writable NumPy array owning a copy of the tensor data.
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
    """Encode a NumPy array or scalar as an RLMesh value.

    Args:
        array: NumPy array or scalar to encode.

    Returns:
        Tensor for non-scalar arrays, or a primitive for scalar values.
    """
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

    # A ragged leaf cannot fuse, and a None leaf would silently become an object array; both raise.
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
    """Create a NumPy-adapted space wrapper for a native space spec."""
    return _space_from_spec(spec, bridge=_numpy_bridge)


@final
class RemoteEnv(RemoteEnvBase[NumpyValue, NumpyValue], GymEnv):  # pyright: ignore[reportIncompatibleMethodOverride, reportIncompatibleVariableOverride]
    """NumPy-backed remote client for a single RLMesh environment.

    Observations, rewards, and actions are decoded into Python primitives,
    NumPy arrays, or nested containers of those values. Use this client when a
    model or notebook expects NumPy values at the environment boundary.

    With gymnasium installed it is a ``gymnasium.Env``: its spaces are the
    env's own Gymnasium spaces (bounds and dtypes included), a ``Discrete``
    observation is a NumPy integer, and an action may be a plain array, list
    or scalar, cast to the space's dtype when the kind allows. ``address``
    may also be a robot's participant address in a v2 session
    (``"cartpole"``, ``"lab:7447/bench-3/cartpole"``; an ``EnvServer``
    prints its own).

    Args:
        address: The env's session address: ``"127.0.0.1:5555"`` (short for
            ``"127.0.0.1:5555/env"``), a named participant such as
            ``"lab:7447/cartpole"``, or the address an ``EnvServer`` reports.
        connect_timeout_seconds: Optional dial timeout in seconds; ``None``
            uses the native default.
        request_timeout_seconds: Optional per-request (reset/step/render)
            timeout in seconds; ``None`` waits indefinitely.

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
    """NumPy-backed remote client for a vectorized RLMesh environment.

    A vector client connects one model process to an endpoint that owns
    multiple environment instances. Batched observations, rewards,
    terminations, and truncations decode into NumPy-compatible values.

    With gymnasium installed it is a ``gymnasium.vector.VectorEnv``:
    ``observation_space`` and ``action_space`` are batched, the
    ``single_*`` spaces are the env's own, and a batched action is cast leaf
    by leaf as :class:`RemoteEnv` casts one.

    Args:
        address: The env's session address: ``"127.0.0.1:5555"`` (short for
            ``"127.0.0.1:5555/env"``), a named participant such as
            ``"lab:7447/cartpole"``, or the address an ``EnvServer`` reports.
        connect_timeout_seconds: Optional dial timeout in seconds; ``None``
            uses the native default.
        request_timeout_seconds: Optional per-request (reset/step/render)
            timeout in seconds; ``None`` waits indefinitely.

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
    """NumPy-backed model: ``predict`` works in NumPy values.

    The NumPy-typed :class:`~rlmesh._models.base.ModelBase`: wrap a predict callable
    (``Model(fn, spec=...)``) or subclass and override ``predict``; ``run(env,
    seeds=[...])`` returns a typed ``RunResult``. See :class:`~rlmesh._models.base.ModelBase`.

    Generic over the observation/action types, defaulting to ``NumpyValue``:
    wrapping an annotated predict callable infers them (``Model(predict)`` with
    ``def predict(obs: X) -> Y`` is a ``Model[X, Y]``, and its ``bind`` a
    ``Binding[X, Y]``); subclasses and unannotated sources bind ``NumpyValue``.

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
    """Owned NumPy-backed sandbox session for one environment.

    The sandbox starts an isolated environment process, connects a NumPy remote
    client to it, and stops the owned container when closed.

    Args:
        source: A gym id / ``gym://`` / ``hf://`` source built from source, or a
            prebuilt rlmesh-serving image (``docker://img`` / bare ``img:tag``).
        build: Optional :class:`SandboxBuild` -- build-from-source infrastructure
            (base image, packages, rlmesh pin, ...); ignored for a prebuilt image.
        runtime: Optional :class:`SandboxRuntime` -- ``docker run`` settings
            (``gpus`` / ``devices`` / ``volumes``); prebuilt-image source only.
        **params: Environment construction params -- the binding forwarded to the
            factory's ``make`` (validated in the container before construction).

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
    """Owned NumPy-backed sandbox session for vectorized environments.

    The sandbox starts multiple isolated environment instances and exposes them
    through the same vector client interface as a separately served endpoint.

    Args:
        source: A gym id / ``gym://`` / ``hf://`` source built from source, or a
            prebuilt rlmesh-serving image (``docker://img`` / bare ``img:tag``).
        num_envs: Number of environment instances to create.
        vectorization_mode: Vectorization mode requested inside the sandbox.
        build: Optional :class:`SandboxBuild` -- build-from-source infrastructure;
            ignored for a prebuilt image.
        runtime: Optional :class:`SandboxRuntime` -- ``docker run`` settings
            (``gpus`` / ``devices`` / ``volumes``); prebuilt-image source only.
        **params: Environment construction params -- the binding forwarded to the
            factory's ``make`` (validated in the container before construction).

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
    """A robot's values: views out, and arrays in as the extension reads them."""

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

    Each array is a read-only view of the runtime's buffer, so nothing is
    copied. Call ``copy()`` on an array before you write to it.
    """

    _bridge: ClassVar[ValueBridge] = _robot_bridge


class EnvFactory(_EnvFactory, ABC):
    """NumPy-backed :class:`~rlmesh.EnvFactory` -- the default, named for symmetry.

    Equivalent to subclassing :class:`rlmesh.EnvFactory`; the served env's
    obs/action seam stays on the default numpy/Auto path. Provided so ``rlmesh.numpy``
    carries the env-author class next to :class:`Model`, matching ``rlmesh.torch`` /
    ``rlmesh.jax``.
    """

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
