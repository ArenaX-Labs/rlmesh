"""The Gymnasium face of the remote clients."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, cast

from ..spaces import to_gymnasium_space
from ..spaces._internals import spec_details
from ..specs import SpaceSpec

try:
    import gymnasium as gym
except ImportError:  # pragma: no cover
    gym = None

if TYPE_CHECKING:
    from typing import TypeAlias

    from gymnasium import Env
    from gymnasium.vector import VectorEnv

    GymEnv: TypeAlias = Env[Any, Any]
    GymVectorEnv: TypeAlias = VectorEnv[Any, Any, Any]
elif gym is not None:
    GymEnv = gym.Env
    GymVectorEnv = gym.vector.VectorEnv
else:  # pragma: no cover
    GymEnv = GymVectorEnv = object

__all__ = [
    "Convert",
    "GymEnv",
    "GymVectorEnv",
    "action_converter",
    "gym_space",
    "observation_converter",
]

Convert = Callable[[Any], Any]


def gym_space(spec: SpaceSpec) -> Any:
    """The env's original Gymnasium space, rebuilt from its contract."""
    return to_gymnasium_space(spec)


def _identity(value: Any) -> Any:
    return value


def observation_converter(space: Any, batched: bool = False) -> Convert | None:
    """Wire observations to Gymnasium's leaf types; ``None`` when none change."""
    if gym is None:
        return None
    import numpy as np

    spaces = gym.spaces
    if isinstance(space, spaces.Dict):
        children = {
            key: observation_converter(child, batched)
            for key, child in space.spaces.items()
        }
        if all(c is None for c in children.values()):
            return None
        return lambda value: {
            key: (c(value[key]) if c is not None else value[key])
            for key, c in children.items()
        }
    if isinstance(space, spaces.Tuple):
        items = [observation_converter(child, batched) for child in space.spaces]
        if all(c is None for c in items):
            return None
        return lambda value: tuple(
            c(v) if c is not None else v for c, v in zip(items, value, strict=True)
        )
    if isinstance(space, spaces.Discrete):
        scalar = space.dtype.type
        if batched:
            return lambda value: np.asarray(value, dtype=space.dtype)
        return lambda value: scalar(value)
    if isinstance(space, spaces.MultiBinary):
        return lambda value: np.asarray(value).astype(np.int8, copy=False)
    return None


def _refuse(where: str, what: str) -> TypeError:
    return TypeError(f"{where}: {what}")


def _cast(value: Any, dtype: Any, where: str) -> Any:
    import numpy as np

    array = np.asarray(value)
    if array.dtype == dtype:
        return array
    if array.dtype.kind in "biuf" and np.can_cast(array.dtype, dtype, "same_kind"):
        cast_array: Any = array.astype(dtype)
        if dtype.kind in "iu" and not np.array_equal(cast_array, array):
            outside: Any = array[cast_array != array]
            number = outside.flat[0]
            held = np.iinfo(dtype)
            raise ValueError(
                f"{where}: {number} does not fit the space's {dtype}, "
                f"which holds {held.min} to {held.max}"
            )
        return cast_array
    raise _refuse(where, f"a {array.dtype} value does not cast to the space's {dtype}")


def action_converter(
    space: Any, spec: SpaceSpec, batch: int | None = None, where: str = "$"
) -> Convert:
    """Gymnasium actions to arrays; the native codec checks shapes, keys and integers.

    ``batch`` is the leading lane count of a vector env's actions.
    """
    if gym is None:
        return _identity
    import numpy as np

    spaces = gym.spaces
    lead = () if batch is None else (batch,)
    if isinstance(space, spaces.Dict):
        dict_specs: Any = spec_details(spec)["spaces"]
        children = {
            key: action_converter(child, dict_specs[key], batch, f"{where}.{key}")
            for key, child in space.spaces.items()
        }

        def dict_action(value: Any) -> Any:
            if not isinstance(value, Mapping):
                raise _refuse(where, f"expected a dict, got {type(value).__name__}")
            items = cast("Mapping[Any, Any]", value).items()
            return {
                key: children[key](item) if key in children else item
                for key, item in items
            }

        return dict_action
    if isinstance(space, spaces.Tuple):
        child_specs: Any = spec_details(spec)["spaces"]
        items = [
            action_converter(child, child_specs[i], batch, f"{where}[{i}]")
            for i, child in enumerate(space.spaces)
        ]
        return lambda value: tuple(
            convert(v) for convert, v in zip(items, value, strict=True)
        )
    if isinstance(space, spaces.Text):
        return _identity
    dtype = np.dtype(spec.dtype)
    discrete = isinstance(space, spaces.Discrete)
    integral = discrete or isinstance(space, (spaces.MultiBinary, spaces.MultiDiscrete))

    def leaf(value: Any) -> Any:
        array: Any
        array = np.asarray(value)
        if not integral or array.dtype.kind not in "biu":
            array = _cast(array, dtype, where)
        elif not array.dtype.isnative:
            array = array.astype(array.dtype.newbyteorder("="))
        if (
            discrete
            and array.size == math.prod(lead)
            and array.shape[: len(lead)] == lead
        ):
            return array.reshape(lead) if lead else array.item()
        return array

    return leaf
