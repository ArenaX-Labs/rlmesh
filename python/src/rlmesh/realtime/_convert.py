"""Values at the native boundary: part fields, JSON and action chunks."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar, cast

from .._metadata import _tensor_tolist  # pyright: ignore[reportPrivateUsage]
from .._rlmesh import Tensor
from . import parts
from ._command import Command, Safe
from ._entries import from_space

if TYPE_CHECKING:
    from typing_extensions import TypeVar as _DefaultTypeVar

    #: The array type a robot or a controller hands values out as.
    ArrayT = _DefaultTypeVar("ArrayT", default=Tensor)
else:
    ArrayT = TypeVar("ArrayT")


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
    dtype: str
    shape: tuple[int, ...]


def _fields(raw: Sequence[tuple[str, str, Sequence[int]]]) -> tuple[_Field, ...]:  # pyright: ignore[reportUnusedFunction]
    return tuple(
        _Field(name, dtype, tuple(int(d) for d in shape)) for name, dtype, shape in raw
    )


def _plain(value: Any) -> Any:
    """An array, a part, a ``Command`` or a ``Safe`` as plain JSON data (``json.dumps``'s default)."""
    if isinstance(value, parts._Part):  # pyright: ignore[reportPrivateUsage]
        return value._map()  # pyright: ignore[reportPrivateUsage]
    if isinstance(value, Command):
        return value.value
    if isinstance(value, Safe):
        return value.name
    if isinstance(value, Tensor):
        return _tensor_tolist(value)
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _json(value: Any) -> str:  # pyright: ignore[reportUnusedFunction]
    """A map, ``info`` or reset ``options`` as JSON; arrays become lists and numbers."""
    return json.dumps(value, default=_plain)


def _actions(  # pyright: ignore[reportUnusedFunction]
    actions: Mapping[str, Any], encode: Callable[[object], object]
) -> dict[str, object]:
    """``predict``'s actions as the native call takes them: each entry's array, or a dict of them."""
    if not isinstance(actions, Mapping):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError("predict must return a dict keyed by action name")
    packed: dict[str, object] = {}
    for entry, value in actions.items():
        if isinstance(value, Mapping):
            fields = cast("Mapping[str, object]", value)
            packed[entry] = {name: encode(array) for name, array in fields.items()}
        else:
            packed[entry] = encode(value)
    return packed


def _sample(  # pyright: ignore[reportUnusedFunction]
    owner: str,
    parts: Mapping[str, tuple[_Field, ...]],
    path: str,
    value: object,
    fields: Mapping[str, object],
) -> list[object]:
    """One sample of ``owner``'s part ``path``: its fields' values, in declaration order."""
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
    return [values[field.name] for field in declared]
