"""JAX clients, models and tensor helpers (Experimental).

They work and are tested, but may change in a minor release; ``rlmesh.numpy`` is stable.
"""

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
from ..types import PrimitiveValue

if TYPE_CHECKING:
    import jax
    from typing_extensions import TypeVar as _DefaultTypeVar

    JaxArray: TypeAlias = jax.Array
    JaxValue: TypeAlias = (
        PrimitiveValue
        | JaxArray
        | list["JaxValue"]
        | tuple["JaxValue", ...]
        | dict[str, "JaxValue"]
    )
    _ObsT = _DefaultTypeVar("_ObsT", default=JaxValue)
    _ActT = _DefaultTypeVar("_ActT", default=JaxValue)
else:
    JaxArray: TypeAlias = object
    JaxValue: TypeAlias = (
        PrimitiveValue
        | JaxArray
        | list["JaxValue"]
        | tuple["JaxValue", ...]
        | dict[str, "JaxValue"]
    )
    _ObsT = TypeVar("_ObsT")
    _ActT = TypeVar("_ActT")

_MINIMUM_JAX = (0, 4, 24)


def ensure_available() -> None:
    """Raise if JAX is not installed or is older than the supported floor."""
    try:
        jax = importlib.import_module("jax")
    except ImportError as exc:  # pragma: no cover
        raise ImportError("rlmesh.jax requires jax. Install rlmesh[jax].") from exc
    if _version_tuple(cast(str, jax.__version__)) < _MINIMUM_JAX:
        raise ImportError(
            f"rlmesh.jax requires jax >= 0.4.24 for DLPack bool support; "
            f"found jax {jax.__version__}. Install rlmesh[jax]."
        )


def _version_tuple(version: str) -> tuple[int, ...]:
    parts: list[int] = []
    for part in version.split(".")[:3]:
        digits = ""
        for char in part:
            if not char.isdigit():
                break
            digits += char
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def asarray(tensor: Tensor | bool | int | float) -> JaxArray:
    """A JAX array of an RLMesh tensor or a number.

    It shares the tensor's memory when XLA can, and copies it otherwise.
    """
    ensure_available()
    import jax.numpy as jnp

    if not isinstance(tensor, Tensor):
        return cast(JaxArray, cast(Any, jnp).asarray(tensor))
    return cast(JaxArray, cast(Any, jnp).from_dlpack(tensor))


def from_array(array: object) -> Tensor | PrimitiveValue:
    """A JAX array as an RLMesh tensor, a 0-d one as a Python number."""
    ensure_available()
    import jax

    if not isinstance(array, jax.Array):
        raise TypeError("from_array() expects a jax.Array")
    jax_any = cast(Any, jax)
    jax_array = cast(Any, array)
    if jax_array.ndim == 0:
        return cast(PrimitiveValue, jax_array.item())
    if str(jax_array.dtype) == "bfloat16":
        raise ValueError("bfloat16 is not supported on the wire; cast to float32 first")
    device = next(iter(jax_array.devices()))
    if device.platform != "cpu":
        jax_array = jax_any.device_put(jax_array, jax_any.devices("cpu")[0])
    jax_array = jax_array.block_until_ready()
    return Tensor.from_dlpack(cast(object, jax_array))


def _encode_leaf(value: object) -> object:
    import jax

    if isinstance(value, jax.Array):
        return from_array(value)
    return UNHANDLED


def _stack_leaf(values: list[object]) -> object:
    import jax.numpy as jnp

    if any(v is None for v in values):
        raise ValueError(
            f"cannot fuse a None observation leaf across {len(values)} lanes; a "
            "batched predict needs every lane to return a value for every leaf"
        )
    if isinstance(values[0], (str, bytes)):
        return list(values)
    try:
        return cast(Any, jnp).stack([cast(Any, jnp).asarray(v) for v in values])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"cannot fuse a ragged observation leaf across {len(values)} lanes "
            "(per-lane shapes differ); a batched predict needs every non-text leaf "
            "to stack into [N, ...]"
        ) from exc


def _unstack_leaf(value: object, n: int) -> list[object]:
    import jax

    if isinstance(value, jax.Array):
        shape = cast(Any, value).shape
        if len(shape) >= 1 and shape[0] == n:
            return [cast(Any, value)[i] for i in range(n)]
        raise ValueError(
            f"a batched predict corner must return leaves with leading batch axis "
            f"{n}; got a jax array of shape {tuple(shape)}"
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


def _as_jax_device(device: object) -> object:
    """``device_put`` rejects strings."""
    if not isinstance(device, str):
        return device
    import jax

    platform, _, index = device.partition(":")
    platform = "gpu" if platform == "cuda" else platform
    return cast(Any, jax).devices(platform)[int(index) if index else 0]


def _to_device_leaf(value: object, device: object) -> object:
    import jax

    if isinstance(value, jax.Array):
        return cast(Any, jax).device_put(value, _as_jax_device(device))
    return value


def _to_host_leaf(value: object) -> object:
    import jax

    if isinstance(value, jax.Array):
        return cast(Any, jax).device_get(value).tolist()
    return value


_jax_bridge: ValueBridge = FrameworkBridge(
    name="jax",
    ensure_available=ensure_available,
    decode_leaf=asarray,
    encode_leaf=_encode_leaf,
    stack_leaf=_stack_leaf,
    unstack_leaf=_unstack_leaf,
    to_device_leaf=_to_device_leaf,
    to_host_leaf=_to_host_leaf,
)


def space_from_spec(spec: SpaceSpec) -> Space[JaxValue]:
    """The space of a native spec, with JAX values."""
    return _space_from_spec(spec, bridge=_jax_bridge)


@final
class RemoteEnv(RemoteEnvBase[JaxValue, JaxValue], GymEnv):  # pyright: ignore[reportIncompatibleMethodOverride, reportIncompatibleVariableOverride]
    """Experimental JAX client for one environment: arrays come and go as JAX arrays.

    With Gymnasium installed it is a ``gymnasium.Env`` with the env's own spaces.

    Args:
        address: The env's address: ``"127.0.0.1:5555"`` (short for ``"127.0.0.1:5555/env"``),
            ``"lab:7447/cartpole"``, or the one an ``EnvServer`` reports.
        connect_timeout_seconds: Optional dial timeout.
        request_timeout_seconds: Optional timeout per call; ``None`` waits for as long as it takes.

    Examples:
        >>> from rlmesh.jax import RemoteEnv
        >>> env = RemoteEnv("127.0.0.1:5555")  # doctest: +SKIP
        >>> observation, info = env.reset(seed=42)  # doctest: +SKIP
        >>> observation, reward, terminated, truncated, info = env.step(
        ...     0
        ... )  # doctest: +SKIP
        >>> env.close()  # doctest: +SKIP
    """

    _bridge: ClassVar[ValueBridge] = _jax_bridge
    _gym: ClassVar[bool] = True


@final
class RemoteVectorEnv(RemoteVectorEnvBase[JaxValue, JaxValue], GymVectorEnv):  # pyright: ignore[reportIncompatibleMethodOverride, reportIncompatibleVariableOverride]
    """Experimental JAX client for a vectorized environment: batches come and go as JAX arrays.

    With Gymnasium installed it is a ``gymnasium.vector.VectorEnv``.

    Args:
        address: The env's address, as for :class:`RemoteEnv`.
        connect_timeout_seconds: Optional dial timeout.
        request_timeout_seconds: Optional timeout per call; ``None`` waits for as long as it takes.

    Examples:
        >>> from rlmesh.jax import RemoteVectorEnv
        >>> envs = RemoteVectorEnv("127.0.0.1:5555")  # doctest: +SKIP
        >>> observations, infos = envs.reset(seed=42)  # doctest: +SKIP
        >>> envs.close()  # doctest: +SKIP
    """

    _bridge: ClassVar[ValueBridge] = _jax_bridge
    _gym: ClassVar[bool] = True


class Model(ModelBase[_ObsT, _ActT]):
    """Experimental model whose ``predict`` works in JAX arrays: wrap a callable, or subclass it.

    The types of an annotated callable carry over to the model; else they are ``JaxValue``.

    Examples:
        >>> from rlmesh.jax import Model
        >>> Model(lambda observation: 0).run(
        ...     "127.0.0.1:5555", seeds=[0]
        ... ).mean_reward  # doctest: +SKIP
        0.0
    """

    _bridge: ClassVar[ValueBridge] = _jax_bridge


@final
class SandboxEnv(SandboxEnvBase[JaxValue, JaxValue]):
    """Experimental: one environment in a Docker container of its own, stopped on close, in JAX.

    Args:
        source: A Gymnasium id, ``gym://`` or ``hf://`` to build an image, or an image that serves
            an env (``docker://img``, ``img:tag``).
        build: A :class:`SandboxBuild`: how to build; ignored for an image.
        runtime: A :class:`SandboxRuntime`: how to run an image.
        **params: The arguments of the env's ``make``.

    Examples:
        >>> from rlmesh.jax import SandboxEnv, SandboxBuild
        >>> env = SandboxEnv(
        ...     "CartPole-v1", build=SandboxBuild(packages=["gymnasium==1.3.0"])
        ... )  # doctest: +SKIP
        >>> observation, info = env.reset(seed=42)  # doctest: +SKIP
        >>> env.close()  # doctest: +SKIP
    """

    _bridge: ClassVar[ValueBridge] = _jax_bridge


@final
class SandboxVectorEnv(SandboxVectorEnvBase[JaxValue, JaxValue]):
    """Experimental: a vector environment in a Docker container of its own, stopped on close, in JAX.

    Args:
        source: As for :class:`SandboxEnv`.
        num_envs: How many lanes.
        vectorization_mode: ``"sync"`` or ``"async"``; ``None`` lets the container choose.
        build: A :class:`SandboxBuild`: how to build; ignored for an image.
        runtime: A :class:`SandboxRuntime`: how to run an image.
        **params: The arguments of the env's ``make``.

    Examples:
        >>> from rlmesh.jax import SandboxVectorEnv
        >>> envs = SandboxVectorEnv("CartPole-v1", num_envs=2)  # doctest: +SKIP
        >>> observations, infos = envs.reset(seed=42)  # doctest: +SKIP
        >>> envs.close()  # doctest: +SKIP
    """

    _bridge: ClassVar[ValueBridge] = _jax_bridge


def _robot_encode_leaf(value: object) -> object:
    import jax

    # `from_array` hands a 0-d array back as a Python number, which would lose its dtype.
    if isinstance(value, jax.Array) and value.ndim == 0:
        return cast("Tensor", from_array(cast("Any", value).reshape(1))).reshape([])
    return _encode_leaf(value)


_robot_bridge: ValueBridge = FrameworkBridge(
    name="jax",
    ensure_available=ensure_available,
    decode_leaf=asarray,
    encode_leaf=_robot_encode_leaf,
    stack_leaf=_stack_leaf,
    unstack_leaf=_unstack_leaf,
)


class Robot(_Robot[JaxArray]):
    """A :class:`rlmesh.Robot` whose commands are JAX arrays.

    ``publish`` takes arrays on any device.
    """

    _bridge: ClassVar[ValueBridge] = _robot_bridge


class EnvFactory(_EnvFactory, ABC):
    """A :class:`~rlmesh.EnvFactory` whose envs take and give JAX arrays, however they are served.

    For an env you already have, use ``rlmesh.EnvServer(env, framework="jax")``.
    """

    _bridge: ClassVar[ValueBridge | None] = _jax_bridge


__all__ = [
    "EnvFactory",
    "JaxValue",
    "Model",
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
