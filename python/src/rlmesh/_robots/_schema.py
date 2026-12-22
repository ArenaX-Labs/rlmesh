"""The element types and shapes a part's fields declare."""

from __future__ import annotations

import numbers as _numbers
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, cast, get_args

if TYPE_CHECKING:
    from typing import TypeAlias

    import numpy as np

#: A numeric element type, by name.
DTypeName = Literal[
    "bool",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "int8",
    "int16",
    "int32",
    "int64",
    "float16",
    "float32",
    "float64",
]
if TYPE_CHECKING:
    #: A numeric element type: its name, a NumPy dtype, or a Python type
    #: NumPy understands (``float`` is ``float64``).
    DType: TypeAlias = DTypeName | np.dtype[Any] | type[Any]
else:
    DType = DTypeName | type

DTYPES: tuple[str, ...] = get_args(DTypeName)


def one_of(choices: Sequence[str]) -> str:
    """``a``, ``a or b``, ``a, b or c``."""
    quoted = [repr(c) for c in choices]
    if len(quoted) == 1:
        return quoted[0]
    return f"{', '.join(quoted[:-1])} or {quoted[-1]}"


def dtype_name(name: str, value: object, *, text: bool = False) -> str:
    """A dtype's name, from its name, a NumPy dtype or a Python type."""
    known = (*DTYPES, "utf8") if text else DTYPES
    if isinstance(value, str):
        if value not in known:
            raise ValueError(f"{name}={value!r}: {one_of(known)}")
        return value
    try:
        import numpy as np
    except ImportError:
        plain = {bool: "bool", int: "int64", float: "float64"}
        if isinstance(value, type) and value in plain:
            return plain[value]
        raise TypeError(
            f"{name}={value!r}: name the dtype ('float32') or install NumPy"
        ) from None
    try:
        dtype: Any = np.dtype(cast("Any", value))
    except TypeError:
        raise TypeError(f"{name}={value!r} is not a dtype") from None
    resolved = str(dtype.name)
    if resolved not in DTYPES:
        raise ValueError(f"{name}={value!r} is {resolved}: {one_of(DTYPES)}")
    return resolved


def shape(name: str, value: object) -> list[int]:
    """A shape's dimensions, from a tuple of ints or one int."""
    if not isinstance(value, bool) and isinstance(value, _numbers.Integral):
        value = (value,)
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a tuple of ints, not {value!r}")
    dims: list[int] = []
    for dim in cast("Sequence[object]", value):
        if (
            isinstance(dim, bool)
            or not isinstance(dim, _numbers.Integral)
            or int(dim) < 0
        ):
            raise ValueError(f"{name}={value!r}: each dimension is an int >= 0")
        dims.append(int(dim))
    return dims
