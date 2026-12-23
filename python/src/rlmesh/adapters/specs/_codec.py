"""Route spec (de)serialization through the authoritative Rust codec.

The Rust ``rlmesh-adapters`` crate is the source of truth for the v1 spec
format. Every spec dict is passed through :func:`normalize_spec`, which
validates it with the Rust serde codec and re-serializes the canonical form.
Python keeps only the dataclass<->dict shape mapping.
"""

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
    """Validate and canonicalize a spec dict via the Rust serde codec.

    ``side`` is ``"env"`` or ``"model"``. ``allow_custom`` is False at the
    publish boundary (rejects entrypoint custom inputs) and True for resolve /
    round-trip reads. ``allow_nan=False`` refuses the non-RFC-8259
    ``Infinity``/``NaN`` tokens the Rust codec rejects, with a clean error.
    """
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
    """Warn an author, once per word, of the words in a declaration no build here knows.

    Call it where an author hands a declaration over, never on a peer's: a
    newer peer may know the word.
    """
    for field, word in dict.fromkeys(_words("", declaration)):
        if message := adapters_unknown_word(field, word):
            warnings.warn(message, stacklevel=stacklevel + 1)


def one_or_many(value: Any) -> Any:
    """Normalize a rotation-encoding field to its canonical authored form.

    A single value (a ``str`` rotation name, a ``CustomEncoding``, or ``None``)
    passes through unchanged; a sequence of rotation names — an *accept-set*, in
    model-preference order — becomes a ``tuple`` so a frozen spec stays hashable
    and round-trips by value. A one-element sequence unwraps to its bare
    element: the Rust codec canonicalizes a one-element accept-set to the bare
    string on the wire, so unwrapping at construction keeps
    ``from_json(to_json(spec)) == spec``.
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
    """One custom-encoding arm as a wire string.

    An entrypoint arm travels as its ``module:callable`` reference; an
    in-process callable as the
    :data:`~rlmesh.adapters.specs.custom_encoding.LOCAL_ARM` marker.
    """
    return arm if isinstance(arm, str) else LOCAL_ARM


def encoding_to_wire(encoding: Any) -> Any:
    """Render a rotation-encoding field to its JSON-compatible wire form.

    A native encoding (a ``str``, or a ``tuple`` accept-set of strings) passes
    through (the tuple as a list); ``None`` stays ``None``. A
    :class:`~rlmesh.adapters.CustomEncoding` becomes a ``{base, ...}`` schema
    object (see :func:`_arm_to_wire` for the arms).
    """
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
    """Rebuild a rotation-encoding field from its canonical wire form.

    The inverse of :func:`encoding_to_wire`, reading Rust-validated data: a
    ``str`` or accept-set list via :func:`one_or_many`, and a ``{base, ...}``
    object into a :class:`~rlmesh.adapters.CustomEncoding` (whose arms are the
    published entrypoint strings).
    """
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
    """Reject a non-string accept-set member at construction.

    An accept-set is a sequence of rotation-name strings; a ``CustomEncoding``
    is a single host-side packing, never an accept-set member. Caught at the
    authoring site (naming the role) instead of surfacing later as a raw
    ``TypeError`` when the spec is JSON-serialized for resolve.
    """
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
    """Return a hashable, key-order-canonical rendering of a spec tree node.

    A Dict node is rendered as a key-sorted tuple of ``(key, child)`` pairs,
    since ``__eq__`` ignores key order. Applies no serialization, so a Custom
    input stays hashable.
    """
    if isinstance(node, Mapping):
        items = cast("Mapping[str, Any]", node)
        return tuple(
            (key, hashable_node(child)) for key, child in sorted(items.items())
        )
    if isinstance(node, tuple):
        return tuple(hashable_node(child) for child in cast("tuple[Any, ...]", node))
    return node


def axis_or_scalar(what: str, role: str | None, name: str, value: Any) -> Any:
    """Normalize a ``float | Sequence[float]`` field.

    A scalar stays a float; a sequence becomes a tuple of floats (the per-axis
    form, serialized under the ``axis_<name>`` key). ``None`` passes through.
    """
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
    """A ``unit``: the positive SI size of one command unit, or ``None``."""
    if unit is None:
        return None
    if isinstance(unit, bool) or not isinstance(unit, (int, float)):
        raise ValueError(f"{what} {role!r}: unit must be a number, got {unit!r}")
    value = float(unit)
    if not (math.isfinite(value) and value > 0):
        raise ValueError(
            f"{what} {role!r}: unit must be a positive number (the SI size of one "
            f"command unit), got {unit!r}"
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
    """Convert a canonical ``[low, high]`` list to a ``(low, high)`` tuple.

    The shape readers run on Rust-validated canonical data, so this is a pure
    list->tuple conversion (tuples preserve dataclass value-equality); ``None``
    passes through.
    """
    return None if value is None else (float(value[0]), float(value[1]))
