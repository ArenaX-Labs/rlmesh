from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Final, Protocol, TypeVar, cast

from ._rlmesh import Tensor
from .specs import SpaceSpec
from .types import PrimitiveValue, Value

UNHANDLED: Final = object()
ValueT = TypeVar("ValueT")


class ValueBridge(Protocol):
    name: str
    #: Whether rows are stacked into one array, so that they must share a shape.
    stacks: bool

    def ensure_available(self) -> None: ...

    def decode(self, value: Value | None) -> object: ...

    def encode(self, value: object) -> Value: ...

    def tree_stack(self, trees: Sequence[object]) -> object: ...

    def tree_unstack(
        self, value: object, n: int, *, chunks: bool = False
    ) -> list[object]: ...

    def supports_device(self) -> bool: ...

    def to_device(self, value: object, device: object) -> object: ...

    def to_host(self, value: object) -> object: ...


class IdentityBridge:
    name: str = "rlmesh"
    stacks: bool = False

    def ensure_available(self) -> None:
        return None

    def decode(self, value: Value | None) -> Value | None:
        return value

    def encode(self, value: object) -> Value:
        return cast(Value, value)

    def tree_stack(self, trees: Sequence[object]) -> object:
        return list(trees)

    def tree_unstack(
        self, value: object, n: int, *, chunks: bool = False
    ) -> list[object]:
        if isinstance(value, (list, tuple)):
            seq = cast("Sequence[object]", value)
            if len(seq) == n:
                return list(seq)
        raise ValueError(
            f"cannot split a batched action leaf of type "
            f"{type(cast(object, value)).__name__} into "
            f"{n} lanes; return one batched value (leaves [{n}, ...]) or a "
            f"per-lane list of {n} actions"
        )

    def supports_device(self) -> bool:
        return False

    def to_device(self, value: object, device: object) -> object:
        return value

    def to_host(self, value: object) -> object:
        return value


def decode_tree(
    value: Value | None, leaf_decoder: Callable[[Tensor], ValueT]
) -> (
    ValueT
    | PrimitiveValue
    | list[object]
    | tuple[object, ...]
    | dict[str, object]
    | None
):
    if value is None:
        return None
    if isinstance(value, Tensor):
        return leaf_decoder(value)
    if isinstance(value, list):
        return [decode_tree(item, leaf_decoder) for item in value]
    if isinstance(value, tuple):
        return tuple(decode_tree(item, leaf_decoder) for item in value)
    if isinstance(value, dict):
        return {key: decode_tree(item, leaf_decoder) for key, item in value.items()}
    return value


def encode_tree(value: object, leaf_encoder: Callable[[object], object]) -> Value:
    if isinstance(value, Tensor):
        return value
    if isinstance(value, dict):
        raw_mapping = cast(Mapping[object, object], value)
        return {
            str(key): encode_tree(item, leaf_encoder)
            for key, item in raw_mapping.items()
        }
    if isinstance(value, list):
        raw_items = cast(list[object], value)
        return [encode_tree(item, leaf_encoder) for item in raw_items]
    if isinstance(value, tuple):
        raw_items = cast(tuple[object, ...], value)
        return tuple(encode_tree(item, leaf_encoder) for item in raw_items)
    encoded = leaf_encoder(value)
    if encoded is UNHANDLED:
        return cast(Value, value)
    return cast(Value, encoded)


def tree_stack(
    trees: Sequence[object], stack_leaf: Callable[[list[object]], object]
) -> object:
    """N lanes' trees as one whose leaves have a leading batch axis."""
    first = trees[0]
    if isinstance(first, dict):
        maps = [cast("Mapping[str, object]", t) for t in trees]
        first_map = cast("Mapping[str, object]", first)
        try:
            return {
                key: tree_stack([m[key] for m in maps], stack_leaf) for key in first_map
            }
        except KeyError as exc:
            raise ValueError(
                f"cannot fuse observations with ragged keys across {len(trees)} "
                f"lanes (a lane is missing key {exc.args[0]!r}); a batched predict "
                "needs every lane to share one observation structure"
            ) from exc
    if isinstance(first, (list, tuple)):
        seqs = [cast("Sequence[object]", t) for t in trees]
        first_seq = cast("Sequence[object]", first)
        try:
            fused: list[object] = [
                tree_stack([s[i] for s in seqs], stack_leaf)
                for i in range(len(first_seq))
            ]
        except IndexError as exc:
            raise ValueError(
                f"cannot fuse observations with ragged container lengths across "
                f"{len(trees)} lanes; a batched predict needs every lane to share "
                "one observation structure"
            ) from exc
        return tuple(fused) if isinstance(first, tuple) else fused
    return stack_leaf(list(trees))


def _is_text(item: object) -> bool:
    return isinstance(item, (str, bytes))


def _text_rows(rows: list[object], *, chunks: bool) -> bool:
    if not rows:
        return False
    if all(_is_text(row) for row in rows):
        return True
    return chunks and all(
        isinstance(row, list)
        and bool(cast("list[object]", row))
        and all(_is_text(item) for item in cast("list[object]", row))
        for row in rows
    )


def tree_unstack(
    value: object,
    n: int,
    unstack_leaf: Callable[[object, int], list[object]],
    *,
    chunks: bool = False,
) -> list[object]:
    """The inverse of :func:`tree_stack`.

    A text leaf is batched as a list of strings, so such a list is a leaf; with ``chunks`` also a list
    of string lists.
    """
    if isinstance(value, list):
        rows = cast("list[object]", value)
        if _text_rows(rows, chunks=chunks):
            return list(unstack_leaf(rows, n))
    if isinstance(value, dict):
        mapping = cast("Mapping[str, object]", value)
        cols = {
            key: tree_unstack(item, n, unstack_leaf, chunks=chunks)
            for key, item in mapping.items()
        }
        return [{key: cols[key][i] for key in mapping} for i in range(n)]
    if isinstance(value, (list, tuple)):
        seq = cast("Sequence[object]", value)
        cols = [tree_unstack(item, n, unstack_leaf, chunks=chunks) for item in seq]
        lanes: list[object] = []
        for i in range(n):
            lane: list[object] = [col[i] for col in cols]
            lanes.append(tuple(lane) if isinstance(value, tuple) else lane)
        return lanes
    return list(unstack_leaf(value, n))


def tree_map(value: object, leaf_fn: Callable[[object], object]) -> object:
    if isinstance(value, dict):
        mapping = cast("Mapping[str, object]", value)
        return {key: tree_map(item, leaf_fn) for key, item in mapping.items()}
    if isinstance(value, (list, tuple)):
        seq = cast("Sequence[object]", value)
        mapped: list[object] = [tree_map(item, leaf_fn) for item in seq]
        return tuple(mapped) if isinstance(value, tuple) else mapped
    return leaf_fn(value)


identity_bridge: ValueBridge = IdentityBridge()


def _bridge_or_identity(bridge: ValueBridge | None) -> ValueBridge:
    return identity_bridge if bridge is None else bridge


def to_value(value: object, bridge: ValueBridge | None = None) -> Value:
    return _bridge_or_identity(bridge).encode(value)


def from_value(value: Value | None, bridge: ValueBridge | None = None) -> object:
    return _bridge_or_identity(bridge).decode(value)


def encode_framework_array_batch(
    value: object,
    *,
    bridge: ValueBridge | None,
    space: SpaceSpec,
    num_envs: int,
) -> object:
    """A batch in one array as one Tensor, which the native codec splits.

    Whatever is not such a batch passes through: the native codec decides.
    """
    active_bridge = _bridge_or_identity(bridge)
    if active_bridge.name == identity_bridge.name:
        return value
    if space.kind in ("dict", "tuple", "text"):
        return value
    if not _is_framework_array_batch(value):
        return value
    batch = cast("Any", value)
    try:
        count = len(batch)
    except TypeError:
        return value
    if count != num_envs:
        return value
    ndim = getattr(batch, "ndim", None)
    # An object array's lanes may hold nested arrays or containers that encode leaf by leaf.
    if ndim == 1 and str(getattr(batch, "dtype", "object")) != "object":
        return batch.tolist()
    if isinstance(ndim, int) and ndim > 1:
        encoded = active_bridge.encode(value)
        if isinstance(encoded, Tensor):
            return encoded
    return [active_bridge.encode(item) for item in cast(Iterable[object], value)]


def _is_framework_array_batch(value: object) -> bool:
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        return False
    if isinstance(value, (list, tuple)):
        return False
    if isinstance(value, Sequence):
        return False
    return hasattr(value, "__len__") and hasattr(value, "__iter__")


class FrameworkBridge:
    stacks: bool = True

    def __init__(
        self,
        *,
        name: str,
        ensure_available: Callable[[], None],
        decode_leaf: Callable[[Tensor], object],
        encode_leaf: Callable[[object], object],
        stack_leaf: Callable[[list[object]], object],
        unstack_leaf: Callable[[object, int], list[object]],
        to_device_leaf: Callable[[object, object], object] | None = None,
        to_host_leaf: Callable[[object], object] | None = None,
    ) -> None:
        self.name = name
        self._ensure_available = ensure_available
        self._available = False
        self._decode_leaf = decode_leaf
        self._encode_leaf = encode_leaf
        self._stack_leaf = stack_leaf
        self._unstack_leaf = unstack_leaf
        self._to_device_leaf = to_device_leaf
        self._to_host_leaf = to_host_leaf

    def ensure_available(self) -> None:
        if self._available:
            return
        self._ensure_available()
        self._available = True

    def decode(self, value: Value | None) -> object:
        self.ensure_available()
        return decode_tree(value, self._decode_leaf)

    def encode(self, value: object) -> Value:
        self.ensure_available()
        return encode_tree(value, self._encode_leaf)

    def tree_stack(self, trees: Sequence[object]) -> object:
        self.ensure_available()
        return tree_stack(trees, self._stack_leaf)

    def tree_unstack(
        self, value: object, n: int, *, chunks: bool = False
    ) -> list[object]:
        self.ensure_available()
        return tree_unstack(value, n, self._unstack_leaf, chunks=chunks)

    def supports_device(self) -> bool:
        return self._to_device_leaf is not None

    def to_device(self, value: object, device: object) -> object:
        if self._to_device_leaf is None or device is None:
            return value
        leaf = self._to_device_leaf
        return tree_map(value, lambda item: leaf(item, device))

    def to_host(self, value: object) -> object:
        if self._to_host_leaf is None:
            return value
        return self._to_host_leaf(value)


def resolve_bridge(framework: str | ValueBridge) -> ValueBridge:
    if not isinstance(framework, str):
        return framework
    name = framework.strip().lower()
    if name in ("numpy", "np"):
        from .numpy import _numpy_bridge  # pyright: ignore[reportPrivateUsage]

        return _numpy_bridge
    if name == "torch":
        from .torch import _torch_bridge  # pyright: ignore[reportPrivateUsage]

        return _torch_bridge
    if name == "jax":
        from .jax import _jax_bridge  # pyright: ignore[reportPrivateUsage]

        return _jax_bridge
    raise ValueError(
        f"unknown framework {framework!r}; expected 'numpy', 'torch', 'jax', "
        f"or a rlmesh ValueBridge"
    )


__all__ = [
    "UNHANDLED",
    "FrameworkBridge",
    "ValueBridge",
    "encode_framework_array_batch",
    "from_value",
    "identity_bridge",
    "resolve_bridge",
    "to_value",
    "tree_map",
    "tree_stack",
    "tree_unstack",
]
