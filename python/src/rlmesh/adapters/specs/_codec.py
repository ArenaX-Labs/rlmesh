"""The Rust codec is the source of truth: every spec dict passes through it."""

from __future__ import annotations

import dataclasses
import json
import math
import warnings
from collections.abc import Iterator, Mapping
from typing import Any, cast

from ..._rlmesh import adapters_spec_normalize, adapters_unknown_word
from .custom_encoding import LOCAL_ARM, CustomEncoding


def normalize_spec(
    side: str, raw: Mapping[str, Any], *, allow_custom: bool
) -> dict[str, Any]:
    """Validate and canonicalize a spec dict; ``allow_custom`` is False where it is published."""
    return json.loads(
        adapters_spec_normalize(side, json.dumps(raw, allow_nan=False), allow_custom)
    )


def _words(field: str, value: Any) -> Iterator[tuple[str, str]]:
    if isinstance(value, str):
        yield field, value
    elif isinstance(value, Mapping):
        for key, child in cast("Mapping[str, Any]", value).items():
            yield from _words(key, child)
    elif isinstance(value, (list, tuple)):
        for item in cast("list[Any] | tuple[Any, ...]", value):
            yield from _words(field, item)
    elif dataclasses.is_dataclass(value):
        for part in dataclasses.fields(value):
            yield from _words(part.name, getattr(value, part.name))


def warn_unknown_words(declaration: object, *, stacklevel: int) -> None:
    """Warn an author, once per word, of the words no build here knows.

    Never call it on a peer's declaration: a newer peer may know the word.
    """
    for field, word in dict.fromkeys(_words("", declaration)):
        if message := adapters_unknown_word(field, word):
            warnings.warn(message, stacklevel=stacklevel + 1)


def one_or_many(value: Any) -> Any:
    """A sequence as a tuple, so a frozen spec stays hashable; one element as itself.

    The wire writes a one-element set bare, so this keeps ``from_json(to_json(s)) == s``.
    """
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        items = tuple(cast("list[Any] | tuple[Any, ...]", value))
        if len(items) == 1:
            return items[0]
        return items
    return value


def _arm_to_wire(arm: Any) -> str:
    return arm if isinstance(arm, str) else LOCAL_ARM


def encoding_to_wire(encoding: Any) -> Any:
    """Render an encoding field to its wire form."""
    if encoding is None or isinstance(encoding, str):
        return encoding
    if isinstance(encoding, tuple):
        return list(cast("tuple[Any, ...]", encoding))
    if isinstance(encoding, CustomEncoding):
        out: dict[str, Any] = {"base": encoding.base, "name": encoding.name}
        if encoding.from_base is not None:
            out["from_base"] = _arm_to_wire(encoding.from_base)
        if encoding.to_base is not None:
            out["to_base"] = _arm_to_wire(encoding.to_base)
        return out
    return encoding


def encoding_from_wire(raw: Any) -> Any:
    """Rebuild an encoding field from its wire form."""
    if isinstance(raw, Mapping):
        part = cast("Mapping[str, Any]", raw)
        return CustomEncoding(
            base=part["base"],
            from_base=part.get("from_base"),
            to_base=part.get("to_base"),
            name=part.get("name", "custom"),
        )
    return one_or_many(raw)


def check_accept_set(what: str, role: str | None, encoding: Any) -> None:
    """Refuse a member that is no name where it is written, not when it is serialized."""
    if not isinstance(encoding, tuple):
        return
    for member in cast("tuple[Any, ...]", encoding):
        if not isinstance(member, str):
            raise ValueError(
                f"{what} {role!r}: an encoding accept-set must contain only "
                f"rotation-name strings, got {type(member).__name__}; a "
                "CustomEncoding is a single encoding, not an accept-set member"
            )


def hashable_node(node: Any) -> Any:
    """Render a spec tree hashable, its keys sorted as ``__eq__`` ignores their order."""
    if isinstance(node, Mapping):
        items = cast("Mapping[str, Any]", node)
        return tuple(
            (key, hashable_node(child)) for key, child in sorted(items.items())
        )
    if isinstance(node, tuple):
        return tuple(hashable_node(child) for child in cast("tuple[Any, ...]", node))
    return node


def axis_or_scalar(what: str, role: str | None, name: str, value: Any) -> Any:
    """A number as it is, a sequence as a tuple of floats: the per-axis form."""
    if value is None or isinstance(value, (int, float)):
        return value
    try:
        if isinstance(value, (str, bytes)):
            raise TypeError
        values = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{what} {role!r}: {name} must be a number or a sequence of numbers, "
            f"got {value!r}"
        ) from None
    if not values:
        raise ValueError(f"{what} {role!r}: {name} must carry at least one value")
    return values


def check_polarity(what: str, role: str | None, polarity: object) -> None:
    """Refuse a ``polarity`` other than ``"open"`` or ``"close"``."""
    if polarity is not None and polarity not in ("open", "close"):
        raise ValueError(
            f"{what} {role!r}: polarity must be 'open' or 'close', got {polarity!r}"
        )


def check_unit(what: str, role: str | None, unit: object) -> float | None:
    """A ``unit``: the positive SI size of one unit, or ``None``."""
    if unit is None:
        return None
    if isinstance(unit, bool) or not isinstance(unit, (int, float)):
        raise ValueError(f"{what} {role!r}: unit must be a number, got {unit!r}")
    value = float(unit)
    if not (math.isfinite(value) and value > 0):
        raise ValueError(
            f"{what} {role!r}: unit must be a positive number (the SI size of one "
            f"unit), got {unit!r}"
        )
    return value


def check_labels(what: str, role: str | None, labels: Any) -> tuple[str, ...] | None:
    """Normalize a ``labels`` tuple: at least one, none repeated."""
    if labels is None:
        return None
    names = tuple(str(label) for label in labels)
    if not names:
        raise ValueError(f"{what} {role!r}: labels must name at least one axis")
    if len(set(names)) != len(names):
        raise ValueError(f"{what} {role!r}: labels must not repeat an axis name")
    return names


def to_pair(value: Any) -> tuple[float, float] | None:
    """A canonical ``[low, high]`` list as a tuple."""
    return None if value is None else (float(value[0]), float(value[1]))
