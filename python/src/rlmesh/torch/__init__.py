"""Torch clients, models and tensor helpers (Experimental).

They work and are tested, but may change in a minor release; ``rlmesh.numpy`` is stable.
"""

from __future__ import annotations

import importlib
import warnings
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
    import torch
    from typing_extensions import TypeVar as _DefaultTypeVar

    TorchTensor: TypeAlias = torch.Tensor
    TorchValue: TypeAlias = (
        PrimitiveValue
        | TorchTensor
        | list["TorchValue"]
        | tuple["TorchValue", ...]
        | dict[str, "TorchValue"]
    )
    _ObsT = _DefaultTypeVar("_ObsT", default=TorchValue)
    _ActT = _DefaultTypeVar("_ActT", default=TorchValue)
else:
    TorchTensor: TypeAlias = object
    TorchValue: TypeAlias = (
        PrimitiveValue
        | TorchTensor
        | list["TorchValue"]
        | tuple["TorchValue", ...]
        | dict[str, "TorchValue"]
    )
    _ObsT = TypeVar("_ObsT")
    _ActT = TypeVar("_ActT")


def ensure_available() -> None:
    """Raise if Torch is not installed."""
    try:
        _ = importlib.import_module("torch")
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "rlmesh.torch requires torch. Install rlmesh[torch]."
        ) from exc


def as_tensor(
    tensor: Tensor | bool | int | float, *, copy: bool = False
) -> TorchTensor:
    """A Torch tensor that shares an RLMesh tensor's memory, or owns it with ``copy=True``.

    Warning:
        Torch lets you write to a shared tensor, and that changes the RLMesh tensor for every other
        reader. Pass ``copy=True`` for one you will change.
    """
    ensure_available()
    import torch
    import torch.utils.dlpack

    if not isinstance(tensor, Tensor):
        return torch.tensor(tensor) if copy else torch.as_tensor(tensor)

    if copy:
        return _frombuffer_view(tensor, writable_copy=True)
    if tensor.dtype == "bool" and not _bool_dlpack_supported():
        return _frombuffer_view(tensor, writable_copy=False)
    return torch.utils.dlpack.from_dlpack(tensor)


def from_tensor(tensor: object) -> Tensor | bool | int | float:
    """A Torch tensor as an RLMesh tensor, a 0-d one as a Python number."""
    ensure_available()
    import torch

    if not isinstance(tensor, torch.Tensor):
        raise TypeError("from_tensor() expects a torch.Tensor")
    cpu_tensor = tensor.detach().cpu().contiguous()
    if cpu_tensor.ndim == 0:
        return cpu_tensor.item()
    if cpu_tensor.dtype == torch.bfloat16:
        raise ValueError("bfloat16 is not supported on the wire; cast to float32 first")
    if cpu_tensor.dtype == torch.bool and not _bool_dlpack_supported():
        raw = Tensor.from_dlpack(cpu_tensor.to(torch.uint8))
        return Tensor(raw, list(raw.shape), "bool")
    return Tensor.from_dlpack(cpu_tensor)


def _frombuffer_view(tensor: Tensor, *, writable_copy: bool) -> TorchTensor:
    import torch

    dtype = cast("torch.dtype", _torch_dtype(tensor.dtype))
    shape = tuple(tensor.shape)
    if any(dim == 0 for dim in shape):
        return torch.empty(shape, dtype=dtype)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The given buffer is not writable.*",
            category=UserWarning,
        )
        view = torch.frombuffer(tensor, dtype=dtype)
    reshaped = view.reshape(shape if shape else ())
    return reshaped.clone() if writable_copy else reshaped


_bool_dlpack: bool | None = None


def _bool_dlpack_supported() -> bool:
    global _bool_dlpack
    if _bool_dlpack is None:
        import torch.utils.dlpack

        try:
            _ = cast(
                object, torch.utils.dlpack.from_dlpack(Tensor(b"\x00", [1], "bool"))
            )
            _bool_dlpack = True
        except (RuntimeError, TypeError, BufferError, ValueError):
            _bool_dlpack = False
    return _bool_dlpack


def _torch_dtype(dtype: str) -> object:
    import torch

    mapping: dict[str, object] = {
        "bool": torch.bool,
        "uint8": torch.uint8,
        "int8": torch.int8,
        "int16": torch.int16,
        "int32": torch.int32,
        "int64": torch.int64,
        "float16": torch.float16,
        "float32": torch.float32,
        "float64": torch.float64,
    }
    if dtype in mapping:
        return mapping[dtype]
    if dtype in ("uint16", "uint32", "uint64"):
        torch_dtype = getattr(torch, dtype, None)
        if torch_dtype is None:
            raise ValueError(
                f"dtype {dtype!r} requires torch >= 2.3 "
                f"(running torch {torch.__version__})"
            )
        return torch_dtype
    raise ValueError(f"unsupported tensor dtype {dtype!r}")


def _encode_leaf(value: object) -> object:
    import torch

    if isinstance(value, torch.Tensor):
        return from_tensor(value)
    return UNHANDLED


def _stack_leaf(values: list[object]) -> object:
    import torch

    if any(v is None for v in values):
        raise ValueError(
            f"cannot fuse a None observation leaf across {len(values)} lanes; a "
            "batched predict needs every lane to return a value for every leaf"
        )
    if isinstance(values[0], (str, bytes)):
        return list(values)
    try:
        if isinstance(values[0], torch.Tensor):
            return torch.stack(cast("list[TorchTensor]", values))
        return torch.as_tensor(values)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(
            f"cannot fuse a ragged observation leaf across {len(values)} lanes "
            "(per-lane shapes differ); a batched predict needs every non-text leaf "
            "to stack into [N, ...]"
        ) from exc


def _unstack_leaf(value: object, n: int) -> list[object]:
    import torch

    if isinstance(value, torch.Tensor):
        if value.dim() >= 1 and value.shape[0] == n:
            return list(torch.unbind(value, dim=0))
        raise ValueError(
            f"a batched predict corner must return leaves with leading batch axis "
            f"{n}; got a torch tensor of shape {tuple(value.shape)}"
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


def _decode_owned(tensor: Tensor) -> TorchTensor:
    return as_tensor(tensor, copy=True)


def _to_device_leaf(value: object, device: object) -> object:
    import torch

    if isinstance(value, torch.Tensor):
        return value.to(cast("torch.device | str", device))
    return value


def _to_host_leaf(value: object) -> object:
    import torch

    if isinstance(value, torch.Tensor):
        return cast("object", cast("Any", value.detach().cpu()).tolist())
    return value


_torch_bridge: ValueBridge = FrameworkBridge(
    name="torch",
    ensure_available=ensure_available,
    decode_leaf=_decode_owned,
    encode_leaf=_encode_leaf,
    stack_leaf=_stack_leaf,
    unstack_leaf=_unstack_leaf,
    to_device_leaf=_to_device_leaf,
    to_host_leaf=_to_host_leaf,
)


def space_from_spec(spec: SpaceSpec) -> Space[TorchValue]:
    """The space of a native spec, with Torch values."""
    return _space_from_spec(spec, bridge=_torch_bridge)


@final
class RemoteEnv(RemoteEnvBase[TorchValue, TorchValue], GymEnv):  # pyright: ignore[reportIncompatibleMethodOverride, reportIncompatibleVariableOverride]
    """Experimental Torch client for one environment: arrays come and go as Torch tensors.

    Observations are copies you may write to. With Gymnasium installed it is a ``gymnasium.Env`` with the env's own spaces.

    Args:
        address: The env's address: ``"127.0.0.1:5555"`` (short for ``"127.0.0.1:5555/env"``),
            ``"lab:7447/cartpole"``, or the one an ``EnvServer`` reports.
        connect_timeout_seconds: Optional dial timeout.
        request_timeout_seconds: Optional timeout per call; ``None`` waits for as long as it takes.

    Examples:
        >>> from rlmesh.torch import RemoteEnv
        >>> env = RemoteEnv("127.0.0.1:5555")  # doctest: +SKIP
        >>> observation, info = env.reset(seed=42)  # doctest: +SKIP
        >>> observation, reward, terminated, truncated, info = env.step(
        ...     0
        ... )  # doctest: +SKIP
        >>> env.close()  # doctest: +SKIP
    """

    _bridge: ClassVar[ValueBridge] = _torch_bridge
    _gym: ClassVar[bool] = True


@final
class RemoteVectorEnv(RemoteVectorEnvBase[TorchValue, TorchValue], GymVectorEnv):  # pyright: ignore[reportIncompatibleMethodOverride, reportIncompatibleVariableOverride]
    """Experimental Torch client for a vectorized environment: batches come and go as Torch tensors.

    With Gymnasium installed it is a ``gymnasium.vector.VectorEnv``.

    Args:
        address: The env's address, as for :class:`RemoteEnv`.
        connect_timeout_seconds: Optional dial timeout.
        request_timeout_seconds: Optional timeout per call; ``None`` waits for as long as it takes.

    Examples:
        >>> from rlmesh.torch import RemoteVectorEnv
        >>> envs = RemoteVectorEnv("127.0.0.1:5555")  # doctest: +SKIP
        >>> observations, infos = envs.reset(seed=42)  # doctest: +SKIP
        >>> actions = [
        ...     envs.single_action_space.sample() for _ in range(envs.num_envs)
        ... ]  # doctest: +SKIP
        >>> observations, rewards, terminations, truncations, infos = envs.step(
        ...     actions
        ... )  # doctest: +SKIP
        >>> envs.close()  # doctest: +SKIP
    """

    _bridge: ClassVar[ValueBridge] = _torch_bridge
    _gym: ClassVar[bool] = True


class Model(ModelBase[_ObsT, _ActT]):
    """Experimental model whose ``predict`` works in Torch tensors: wrap a callable, or subclass it.

    Observations are copies you may write to. The types of an annotated callable carry over to the model; else they are ``TorchValue``.

    Examples:
        >>> from rlmesh.torch import Model
        >>> Model(lambda observation: 0).run(
        ...     "127.0.0.1:5555", seeds=[0]
        ... ).mean_reward  # doctest: +SKIP
        0.0
    """

    _bridge: ClassVar[ValueBridge] = _torch_bridge


@final
class SandboxEnv(SandboxEnvBase[TorchValue, TorchValue]):
    """Experimental: one environment in a Docker container of its own, stopped on close, in Torch.

    Args:
        source: A Gymnasium id, ``gym://`` or ``hf://`` to build an image, or an image that serves
            an env (``docker://img``, ``img:tag``).
        build: A :class:`SandboxBuild`: how to build; ignored for an image.
        runtime: A :class:`SandboxRuntime`: how to run an image.
        **params: The arguments of the env's ``make``.

    Examples:
        >>> from rlmesh.torch import SandboxEnv, SandboxBuild
        >>> env = SandboxEnv(
        ...     "CartPole-v1", build=SandboxBuild(packages=["gymnasium==1.3.0"])
        ... )  # doctest: +SKIP
        >>> observation, info = env.reset(seed=42)  # doctest: +SKIP
        >>> env.close()  # doctest: +SKIP
    """

    _bridge: ClassVar[ValueBridge] = _torch_bridge


@final
class SandboxVectorEnv(SandboxVectorEnvBase[TorchValue, TorchValue]):
    """Experimental: a vector environment in a Docker container of its own, stopped on close, in Torch.

    Args:
        source: As for :class:`SandboxEnv`.
        num_envs: How many lanes.
        vectorization_mode: ``"sync"`` or ``"async"``; ``None`` lets the container choose.
        build: A :class:`SandboxBuild`: how to build; ignored for an image.
        runtime: A :class:`SandboxRuntime`: how to run an image.
        **params: The arguments of the env's ``make``.

    Examples:
        >>> from rlmesh.torch import SandboxVectorEnv
        >>> envs = SandboxVectorEnv("CartPole-v1", num_envs=2)  # doctest: +SKIP
        >>> observations, infos = envs.reset(seed=42)  # doctest: +SKIP
        >>> envs.close()  # doctest: +SKIP
    """

    _bridge: ClassVar[ValueBridge] = _torch_bridge


def _robot_encode_leaf(value: object) -> object:
    import torch

    # `from_tensor` hands a 0-d tensor back as a Python number, which would lose its dtype.
    if isinstance(value, torch.Tensor) and value.ndim == 0:
        return cast("Tensor", from_tensor(value.reshape(1))).reshape([])
    return _encode_leaf(value)


_robot_bridge: ValueBridge = FrameworkBridge(
    name="torch",
    ensure_available=ensure_available,
    decode_leaf=as_tensor,
    encode_leaf=_robot_encode_leaf,
    stack_leaf=_stack_leaf,
    unstack_leaf=_unstack_leaf,
)


class Robot(_Robot[TorchTensor]):
    """A :class:`rlmesh.Robot` whose commands are Torch tensors on the CPU.

    Each shares the runtime's buffer, and a write changes it for every reader: ``clone()`` it first.
    ``publish`` takes tensors on any device, with or without ``requires_grad``.
    """

    _bridge: ClassVar[ValueBridge] = _robot_bridge


class EnvFactory(_EnvFactory, ABC):
    """A :class:`~rlmesh.EnvFactory` whose envs take and give Torch tensors, however they are served.

    For an env you already have, use ``rlmesh.EnvServer(env, framework="torch")``.
    """

    _bridge: ClassVar[ValueBridge | None] = _torch_bridge


__all__ = [
    "EnvFactory",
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
    "TorchValue",
    "as_tensor",
    "ensure_available",
    "from_tensor",
    "space_from_spec",
]
