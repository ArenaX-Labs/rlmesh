from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, cast

from .._value_conversion import ValueBridge, identity_bridge
from ..specs import SpaceSpec

NATIVE_VALUE_BRIDGE: ValueBridge = identity_bridge

EMPTY_SPACE_MAPPING: Mapping[str, object] = MappingProxyType({})


def space_shape(value: object) -> list[int]:
    if isinstance(value, int):
        return [value]
    return [int(dim) for dim in cast(Sequence[Any], value)]


def shape(shape: Sequence[int] | None) -> list[int]:
    if shape is None:
        raise TypeError("shape is required")
    return [int(dim) for dim in shape]


def require_float(value: float | str | None, name: str) -> float:
    if value is None:
        raise TypeError(f"{name} is required")
    # Every comparison with a NaN bound is false.
    result = float(value)
    if math.isnan(result):
        raise ValueError(f"{name} must be a real number, not NaN")
    return result


def dtype_name(dtype: object) -> str:
    """Torch and JAX dtypes print as ``framework.name``; imports none of them."""
    if isinstance(dtype, str):
        return dtype
    builtin = {float: "float64", int: "int64"}.get(dtype)  # type: ignore[arg-type]
    if builtin is not None:
        return builtin
    name = getattr(dtype, "name", None) or getattr(dtype, "__name__", None)
    return name if isinstance(name, str) else str(dtype).rsplit(".", 1)[-1]


def require_spec_kind(spec: SpaceSpec, kind: str) -> SpaceSpec:
    if spec.kind != kind:
        raise ValueError(f"expected {kind} SpaceSpec, got {spec.kind!r}")
    return spec


def spec_details(spec: SpaceSpec) -> Mapping[str, object]:
    return cast(Mapping[str, object], spec._details())


def spec_to_dict(spec: SpaceSpec) -> dict[str, object]:
    return spec._to_dict()


def spec_to_json(spec: SpaceSpec) -> str:
    """Strict JSON: an infinite bound is ``null``."""
    return spec._to_json()
