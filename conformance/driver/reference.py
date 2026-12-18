"""The reference generator, digest, value codec and space builder (`conformance/protocol.md`)."""

from __future__ import annotations

import base64
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import rlmesh.spaces

M64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
DTYPES = [
    "bool",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float16",
    "float32",
    "float64",
]
FRAME_WORD = 1 << 32


def mix(x: int) -> int:
    """Return the splitmix64 finalizer of `x + GAMMA`."""
    z = (x + GAMMA) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def mix_array(x: np.ndarray) -> np.ndarray:
    """Return `mix` of every element of a uint64 array."""
    with np.errstate(over="ignore"):
        z = x + np.uint64(GAMMA)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def fnv(text: str) -> int:
    """Return FNV-1a 64 of the UTF-8 bytes of `text`."""
    h = 0xCBF29CE484222325
    for b in text.encode():
        h = ((h ^ b) * 0x100000001B3) & M64
    return h


def words(seed: int, word: int, path: str, count: int) -> np.ndarray:
    """Return the first `count` generator words of a leaf."""
    key = mix(mix(seed & M64) ^ mix(word & M64) ^ fnv(path))
    with np.errstate(over="ignore"):
        return mix_array(np.uint64(key) + np.arange(count, dtype=np.uint64))


def _bounds(desc: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    def one(value: Any) -> np.ndarray:
        return np.array([float(value)], dtype=np.float64)

    return one(desc["low"]), one(desc["high"])


def _box(desc: Mapping[str, Any], seed: int, word: int, path: str) -> np.ndarray:
    dtype = np.dtype(desc["dtype"])
    shape = tuple(desc["shape"])
    w = words(seed, word, path, math.prod(shape))
    if dtype == np.bool_:
        return (w & np.uint64(1)).astype(np.bool_).reshape(shape)
    low, high = _bounds(desc)
    if dtype.kind in "iu":
        return _box_int(dtype, w, low, high).reshape(shape)
    return _box_float(dtype, w, low, high).reshape(shape)


def _box_int(
    dtype: np.dtype, w: np.ndarray, low: np.ndarray, high: np.ndarray
) -> np.ndarray:
    info = np.iinfo(dtype)
    lo = [info.min if math.isinf(v) else int(v) for v in low.tolist()]
    hi = [info.max if math.isinf(v) else int(v) for v in high.tolist()]
    span = [h - a + 1 for a, h in zip(lo, hi, strict=True)]
    if all(s == 1 << 64 for s in span):
        return w.view(np.int64).astype(dtype) if dtype.kind == "i" else w.astype(dtype)
    if dtype.itemsize < 8:
        lo_a = np.array(lo, dtype=np.int64)
        span_a = np.array(span, dtype=np.uint64)
        return (lo_a + (w % span_a).astype(np.int64)).astype(dtype)
    if len(span) == 1:
        lo, span = lo * len(w), span * len(w)
    values = [a + x % s for a, x, s in zip(lo, w.tolist(), span, strict=True)]
    return np.array(values, dtype=dtype)


def _box_float(
    dtype: np.dtype, w: np.ndarray, lo: np.ndarray, hi: np.ndarray
) -> np.ndarray:
    finite = np.isfinite(lo) & np.isfinite(hi)
    infinite = np.isinf(lo) & np.isinf(hi)
    if not np.all(finite | infinite):
        raise ValueError(
            "a float Box with one finite and one infinite bound is not generated"
        )
    bits = dtype.itemsize * 8
    unsigned = {16: np.uint16, 32: np.uint32, 64: np.uint64}[bits]
    raw = (w & np.uint64((1 << bits) - 1)).astype(unsigned)
    exponent = unsigned({16: 0x7C00, 32: 0x7F800000, 64: 0x7FF0000000000000}[bits])
    top = unsigned({16: 0x4000, 32: 0x40000000, 64: 0x4000000000000000}[bits])
    raw = np.where((raw & exponent) == exponent, raw & ~top, raw).astype(unsigned)
    wide = raw.view(dtype)
    u = (w >> np.uint64(11)).astype(np.float64) * 2.0**-53
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = (lo * (1.0 - u) + hi * u).astype(dtype)
        clamped = np.minimum(np.maximum(scaled, lo.astype(dtype)), hi.astype(dtype))
    return np.where(finite, clamped, wide).astype(dtype)


def generate(space: Mapping[str, Any], seed: int, word: int, path: str = "$") -> Any:
    """Return the generated value of `space` for this seed, step word and path."""
    ((kind, desc),) = space.items()
    if kind == "discrete":
        return int(desc.get("start", 0)) + int(words(seed, word, path, 1)[0]) % int(
            desc["n"]
        )
    if kind == "multi_discrete":
        nvec = [int(n) for n in desc["nvec"]]
        w = words(seed, word, path, len(nvec)).tolist()
        return np.array([x % n for x, n in zip(w, nvec, strict=True)], dtype=np.int64)
    if kind == "multi_binary":
        shape = tuple(desc["shape"])
        w = words(seed, word, path, math.prod(shape))
        return (w & np.uint64(1)).astype(np.uint8).reshape(shape)
    if kind == "box":
        return _box(desc, seed, word, path)
    if kind == "text":
        lo, hi, charset = (
            int(desc["min_length"]),
            int(desc["max_length"]),
            list(desc["charset"]),
        )
        first = int(words(seed, word, path, 1)[0])
        length = lo + first % (hi - lo + 1)
        w = words(seed, word, path, length + 1).tolist()
        return "".join(charset[x % len(charset)] for x in w[1:])
    if kind == "dict":
        return {
            k: generate(child, seed, word, f"{path}.{k}")
            for k, child in sorted(desc.items(), key=lambda kv: kv[0].encode())
        }
    if kind == "tuple":
        return tuple(
            generate(child, seed, word, f"{path}[{j}]") for j, child in enumerate(desc)
        )
    raise ValueError(f"unknown space kind {kind!r}")


def build_space(space: Mapping[str, Any], spaces: Any = rlmesh.spaces) -> Any:
    """Return the `rlmesh.spaces` space a space description names."""
    ((kind, desc),) = space.items()
    if kind == "discrete":
        return spaces.Discrete(int(desc["n"]), start=int(desc.get("start", 0)))
    if kind == "multi_discrete":
        return spaces.MultiDiscrete([int(n) for n in desc["nvec"]])
    if kind == "multi_binary":
        shape = desc["shape"]
        return spaces.MultiBinary(shape[0] if len(shape) == 1 else shape)
    if kind == "box":
        shape = tuple(desc["shape"])
        if desc["dtype"] == "bool":
            return spaces.Box(low=0, high=1, shape=shape, dtype="bool")
        integer = np.dtype(desc["dtype"]).kind in "iu"

        def bound(value: Any) -> int | float:
            number = float(value)
            return int(value) if integer and math.isfinite(number) else number

        return spaces.Box(
            low=bound(desc["low"]),
            high=bound(desc["high"]),
            shape=shape,
            dtype=desc["dtype"],
        )
    if kind == "text":
        return spaces.Text(
            max_length=int(desc["max_length"]),
            min_length=int(desc["min_length"]),
            charset=desc["charset"],
        )
    if kind == "dict":
        return spaces.Dict({k: build_space(v, spaces) for k, v in desc.items()})
    if kind == "tuple":
        return spaces.Tuple([build_space(v, spaces) for v in desc])
    raise ValueError(f"unknown space kind {kind!r}")


def _leaf(path: str, code: int, items: np.ndarray) -> int:
    n = len(items)
    with np.errstate(over="ignore"):
        weights = np.arange(1, n + 1, dtype=np.uint64)
        total = int(
            np.sum(weights * mix_array(items.astype(np.uint64)), dtype=np.uint64)
        )
    return mix(fnv(path) ^ mix(code) ^ mix(n) ^ total)


def _array_words(array: np.ndarray) -> np.ndarray:
    flat = np.ascontiguousarray(array).reshape(-1)
    kind = flat.dtype.kind
    if kind == "b":
        return flat.astype(np.uint64)
    if kind == "i":
        return flat.astype(np.int64).view(np.uint64)
    if kind == "u":
        return flat.astype(np.uint64)
    if kind == "f":
        unsigned = {2: np.uint16, 4: np.uint32, 8: np.uint64}[flat.dtype.itemsize]
        return flat.view(unsigned).astype(np.uint64)
    raise TypeError(f"no digest for dtype {flat.dtype}")


def _leaves(
    space: Mapping[str, Any] | None, value: Any, path: str, out: list[int]
) -> None:
    kind = next(iter(space)) if space else None
    desc = space[kind] if space and kind else None
    if kind == "multi_binary" or kind == "multi_discrete":
        array = np.asarray(value)
        code = 6 if kind == "multi_binary" else 7
        dims = np.array(array.shape, dtype=np.int64).view(np.uint64)
        out.append(
            _leaf(
                path, code, np.concatenate([dims, _array_words(array.astype(np.int64))])
            )
        )
    elif isinstance(value, Mapping):
        for k in sorted(value, key=lambda key: str(key).encode()):
            child = desc.get(k) if kind == "dict" and desc else None
            _leaves(child, value[k], f"{path}.{k}", out)
    elif isinstance(value, (tuple, list)):
        for j, item in enumerate(value):
            child = desc[j] if kind == "tuple" and desc else None
            _leaves(child, item, f"{path}[{j}]", out)
    elif isinstance(value, (bool, np.bool_)):
        out.append(_leaf(path, 2, np.array([int(value)], dtype=np.uint64)))
    elif isinstance(value, (int, np.integer)) and not isinstance(value, np.ndarray):
        out.append(_leaf(path, 1, np.array([int(value) & M64], dtype=np.uint64)))
    elif isinstance(value, (float, np.floating)):
        out.append(
            _leaf(path, 3, np.array([float(value)], dtype=np.float64).view(np.uint64))
        )
    elif isinstance(value, str):
        out.append(_leaf(path, 4, np.frombuffer(value.encode(), dtype=np.uint8)))
    elif isinstance(value, (bytes, bytearray)):
        out.append(_leaf(path, 5, np.frombuffer(bytes(value), dtype=np.uint8)))
    else:
        array = np.asarray(value)
        code = 16 + DTYPES.index(array.dtype.name)
        dims = np.array(array.shape, dtype=np.int64).view(np.uint64)
        out.append(_leaf(path, code, np.concatenate([dims, _array_words(array)])))


def digest(space: Mapping[str, Any] | None, value: Any) -> str:
    """Return the digest of a value the env received, as 16 hex digits."""
    leaves: list[int] = []
    _leaves(space, value, "$", leaves)
    return f"{mix(sum(leaves) & M64):016x}"


def encode(value: Any) -> Any:
    """Return the tagged JSON form of a value."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, np.ndarray):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return {"$float": repr(float(value))}
    if isinstance(value, (bytes, bytearray)):
        return {"$bytes": base64.b64encode(bytes(value)).decode()}
    if isinstance(value, tuple):
        return {"$tuple": [encode(v) for v in value]}
    if isinstance(value, list):
        return [encode(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): encode(v) for k, v in value.items()}
    array = np.ascontiguousarray(np.asarray(value))
    little = array.astype(array.dtype.newbyteorder("<"))
    return {
        "$array": {
            "dtype": array.dtype.name,
            "shape": list(array.shape),
            "data": base64.b64encode(little.tobytes()).decode(),
        }
    }


def decode(value: Any) -> Any:
    """Return the Python value of tagged JSON."""
    if isinstance(value, list):
        return [decode(v) for v in value]
    if not isinstance(value, dict):
        return value
    if "$float" in value:
        return float(value["$float"])
    if "$bytes" in value:
        return base64.b64decode(value["$bytes"])
    if "$tuple" in value:
        return tuple(decode(v) for v in value["$tuple"])
    if "$array" in value:
        spec = value["$array"]
        dtype = np.dtype(spec["dtype"]).newbyteorder("<")
        data = np.frombuffer(base64.b64decode(spec["data"]), dtype=dtype)
        return data.astype(dtype.newbyteorder("=")).reshape(spec["shape"])
    return {k: decode(v) for k, v in value.items()}


def same(a: Any, b: Any) -> bool:
    """Return whether two values are equal bit for bit, NaN equal to NaN."""
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return set(a) == set(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return (
            type(a) is type(b)
            and len(a) == len(b)
            and all(same(x, y) for x, y in zip(a, b, strict=True))
        )
    integer = (int, np.integer)
    if (
        isinstance(a, integer)
        and isinstance(b, integer)
        and not isinstance(a, (bool, np.bool_))
        and not isinstance(b, (bool, np.bool_))
    ):
        return int(a) == int(b)
    if isinstance(a, (np.ndarray, np.generic)) or isinstance(
        b, (np.ndarray, np.generic)
    ):
        x, y = np.asarray(a), np.asarray(b)
        return x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or (
            a == b and math.copysign(1, a) == math.copysign(1, b)
        )
    return type(a) is type(b) and a == b


def as_client(space: Mapping[str, Any], value: Any) -> Any:
    """Return a generated value as the Python client delivers it: MultiBinary as gymnasium's int8."""
    ((kind, desc),) = space.items()
    if kind == "multi_binary":
        return np.asarray(value).astype(np.int8)
    if kind == "dict":
        return {k: as_client(desc[k], v) for k, v in value.items()}
    if kind == "tuple":
        return tuple(as_client(child, v) for child, v in zip(desc, value, strict=True))
    return value
