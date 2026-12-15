"""Values at the native boundary: NumPy arrays, part fields, JSON and action chunks."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, cast

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - import guard
    raise ImportError("rlmesh.realtime requires numpy. Install rlmesh[robot].") from exc

from .._rlmesh import Tensor
from . import parts
from ._command import Command, Safe
from ._entries import from_space

if TYPE_CHECKING:
    from typing import TypeAlias

    Array: TypeAlias = np.ndarray[Any, Any]
else:
    Array = object


def _lowered(spec: Mapping[str, Any]) -> dict[str, Any]:  # pyright: ignore[reportUnusedFunction]
    """``spec`` with each space among its entries as the entry it stands for."""
    out = dict(spec)
    for side in ("inputs", "actions"):
        entries: object = spec.get(side)
        if isinstance(entries, Mapping):
            out[side] = {
                name: from_space(f"{side}[{name!r}]", value, action=side == "actions")
                for name, value in cast("Mapping[str, object]", entries).items()
            }
    return out


class _Field(NamedTuple):
    name: str
    dtype: np.dtype[Any] | None
    shape: tuple[int, ...]
    size: int


def _fields(raw: Sequence[tuple[str, str, Sequence[int]]]) -> tuple[_Field, ...]:  # pyright: ignore[reportUnusedFunction]
    out: list[_Field] = []
    for name, dtype, shape in raw:
        dims = tuple(int(d) for d in shape)
        out.append(
            _Field(
                name,
                None if dtype == "utf8" else np.dtype(dtype),
                dims,
                int(np.prod(dims, dtype=np.int64)),
            )
        )
    return tuple(out)


def _bytes(path: str, field: _Field, value: object) -> memoryview:
    """One field as C-contiguous bytes of its declared dtype (same-kind casts only)."""
    if field.dtype is None:
        raise TypeError(f"{path}.{field.name} is text: publish a str")
    array: Array = np.asarray(value)
    if array.dtype != field.dtype:
        if not np.can_cast(array.dtype, field.dtype, casting="same_kind"):
            raise TypeError(
                f"{path}.{field.name}: cannot publish {array.dtype} as {field.dtype}"
            )
        array = array.astype(field.dtype)
    if array.size != field.size:
        raise ValueError(
            f"{path}.{field.name}: {array.shape} has {array.size} elements, "
            f"the part declares {list(field.shape)}"
        )
    return _flat_bytes(array)


def _flat_bytes(array: Array) -> memoryview:
    """The array's elements as one C-contiguous run of bytes (copied only if not contiguous)."""
    flat: Array = np.ascontiguousarray(array).ravel()
    return flat.data.cast("B")


def _array(tensor: object) -> Array:
    """A native tensor as a read-only NumPy array over the same buffer."""
    return np.asarray(cast("Tensor", tensor))


def _value(value: object) -> object:  # pyright: ignore[reportUnusedFunction]
    if isinstance(value, Tensor):
        return _array(value)
    if isinstance(value, dict):
        fields = cast("dict[str, object]", value)
        return {name: _array(tensor) for name, tensor in fields.items()}
    return value


def _plain(value: Any) -> Any:
    """A NumPy value, a part, a ``Command`` or a ``Safe`` as plain JSON data (``json.dumps``'s default)."""
    if isinstance(value, np.ndarray | np.generic):
        return cast("Any", value).tolist()
    if isinstance(value, parts._Part):  # pyright: ignore[reportPrivateUsage]
        return value._map()  # pyright: ignore[reportPrivateUsage]
    if isinstance(value, Command):
        return value.value
    if isinstance(value, Safe):
        return value.name
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _json(value: Any) -> str:  # pyright: ignore[reportUnusedFunction]
    """A map, ``info`` or reset ``options`` as JSON; NumPy values become lists and numbers."""
    return json.dumps(value, default=_plain)


def _action(entry: str, value: object) -> tuple[str, list[int], memoryview]:
    array: Array = np.asarray(value)
    dtype: np.dtype[Any] = array.dtype
    if dtype.kind not in "biuf":
        raise TypeError(f"{entry}: {dtype} is not a numeric array")
    return (str(dtype), [int(d) for d in array.shape], _flat_bytes(array))


def _actions(actions: Mapping[str, Any]) -> dict[str, object]:  # pyright: ignore[reportUnusedFunction]
    if not isinstance(actions, Mapping):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError("predict must return a dict keyed by action name")
    packed: dict[str, object] = {}
    for entry, value in actions.items():
        if isinstance(value, Mapping):
            fields = cast("Mapping[str, object]", value)
            packed[entry] = {
                name: _action(f"{entry}.{name}", array)
                for name, array in fields.items()
            }
        else:
            packed[entry] = _action(entry, value)
    return packed


def _sample(  # pyright: ignore[reportUnusedFunction]
    owner: str,
    parts: Mapping[str, tuple[_Field, ...]],
    path: str,
    value: object,
    fields: Mapping[str, object],
) -> list[str | memoryview]:
    """One sample of ``owner``'s part ``path`` as its fields' buffers, in declaration order."""
    declared = parts.get(path)
    if declared is None:
        raise ValueError(
            f"{owner} has no part {path!r} (its parts: {', '.join(parts)})"
        )
    if value is not None and fields:
        raise TypeError(f"{path}: pass the value or keyword fields, not both")
    if isinstance(value, Mapping):
        values = dict(cast("Mapping[str, object]", value))
    elif value is not None:
        if len(declared) != 1:
            names = ", ".join(f.name for f in declared)
            raise TypeError(
                f"{path} has fields {names}: one keyword per field ({declared[0].name}=...)"
            )
        values = {declared[0].name: value}
    else:
        values = dict(fields)
    unknown = set(values) - {f.name for f in declared}
    missing = [f.name for f in declared if f.name not in values]
    if unknown or missing:
        raise TypeError(
            f"{path}: fields {', '.join(f.name for f in declared)} "
            f"(missing {missing or 'none'}, unknown {sorted(unknown) or 'none'})"
        )
    buffers: list[str | memoryview] = []
    for field in declared:
        item = values[field.name]
        if field.dtype is None:
            if not isinstance(item, str):
                raise TypeError(f"{path} is text: publish a str")
            buffers.append(item)
        else:
            buffers.append(_bytes(path, field, item))
    return buffers
