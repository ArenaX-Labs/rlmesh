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
        self, value: object, n: int, *, chunks: bool = False, space: object = None
    ) -> list[object]: ...

    def supports_device(self) -> bool: ...

    def to_device(self, value: object, device: object) -> object: ...

    def to_host(self, value: object) -> object: ...


def cannot_split(value: object, n: int) -> ValueError:
    return ValueError(
        f"cannot split a batched action leaf of type {type(value).__name__} into "
        f"{n} lanes; return one batched value (leaves [{n}, ...]) or a "
        f"per-lane list of {n} actions"
    )


def check_lanes(kind: str, shape: Sequence[int], n: int) -> None:
    if tuple(shape[:1]) != (n,):
        raise ValueError(
            f"a batched predict corner must return leaves with leading batch axis "
            f"{n}; got a {kind} of shape {tuple(shape)}"
        )


def stack_rows(
    rows: list[object],
    stack: Callable[[list[object]], object],
    ragged: tuple[type[Exception], ...] = (TypeError, ValueError),
) -> object:
    """``stack(rows)``; text stays a list, and rows that do not fit together raise ``ragged``."""
    # numpy would silently make an object array of it.
    if any(row is None for row in rows):
        raise ValueError(
            f"cannot fuse a None observation leaf across {len(rows)} lanes; a "
            "batched predict needs every lane to return a value for every leaf"
        )
    if isinstance(rows[0], (str, bytes)):
        return list(rows)
    try:
        return stack(rows)
    except ragged as exc:
        raise ValueError(
            f"cannot fuse a ragged observation leaf across {len(rows)} lanes "
            "(per-lane shapes differ); a batched predict needs every non-text leaf "
            "to stack into [N, ...]"
        ) from exc


def _unstack_tensor(value: object, n: int) -> list[object]:
    if isinstance(value, Tensor) and value.shape[:1] == [n]:
        data, size = memoryview(value.copy()).cast("B"), value.nbytes // n
        return [
            Tensor(data[i * size : (i + 1) * size], value.shape[1:], value.dtype)
            for i in range(n)
        ]
    raise cannot_split(value, n)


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
        self, value: object, n: int, *, chunks: bool = False, space: object = None
    ) -> list[object]:
        if getattr(space, "kind", None) == "tuple":
            return tree_unstack(value, n, _unstack_tensor, chunks=chunks, space=space)
        rows = cast("Sequence[object]", value)
        if isinstance(rows, (list, tuple)) and len(rows) == n:
            return list(rows)
        return _unstack_tensor(value, n)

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


class _FlatVector:
    kind = "box"


#: The space of a model with a spec: it answers one vector, whatever the env's space is.
FLAT_VECTOR: object = _FlatVector()


def _parts(space: Any) -> Any:
    return space._details()["spaces"]


def part_space(space: Any, key: str) -> object:
    """The space of ``key`` in a dict value; ``None`` where it is not known."""
    if space is None or space.kind != "dict":
        return space
    return _parts(space).get(key)


def tuple_spaces(space: Any, size: int) -> list[object]:
    """The space of each of the ``size`` parts of a tuple value; ``None`` where it is not known."""
    return [None] * size if space is None else list(_parts(space))


def holds_lanes(
    value: Sequence[object], n: int, space: Any, *, chunks: bool = False
) -> bool:
    """Whether a list or tuple has an item for each of ``n`` lanes, not one for each part of a Tuple.

    For a Tuple space a tuple is the parts, and a list has a tuple for each lane. ``space`` is that of
    one lane's value, ``None`` when it is not known.
    """
    size = len(value)
    if space is None:
        return size == n
    if space.kind == "tuple":
        parts = len(_parts(space))
        if isinstance(value, tuple) and size == parts:
            return False
        if isinstance(value, tuple) or not all(
            _is_action(item, space)
            or (
                chunks
                and isinstance(item, list)
                and _are_actions(cast(object, item), space)
            )
            for item in value
        ):
            raise ValueError(
                f"for a Tuple space of {parts} parts return a tuple of the parts, each batched, or a "
                "list of one tuple for each lane or step, as list(actions) is; got a "
                f"{type(value).__name__} of {size} items that is neither"
            )
    if size != n:
        raise ValueError(
            f"a batched predict returned a {type(value).__name__} of {size} items for "
            f"{n} lanes; return one batched value (leaves [{n}, ...]) or a "
            f"per-lane list of {n} actions"
        )
    return True


def _is_action(item: object, space: Any) -> bool:
    """Whether the nesting of ``item`` is that of one action of a Tuple space."""
    return isinstance(item, tuple) and _has_parts(cast("Sequence[object]", item), space)


def _has_parts(item: Sequence[object], space: Any) -> bool:
    parts = _parts(space)
    return len(item) == len(parts) and all(
        part.kind != "tuple"
        or (
            isinstance(one, (list, tuple))
            and _has_parts(cast("Sequence[object]", one), part)
        )
        for one, part in zip(item, parts, strict=True)
    )


def _are_actions(items: object, space: Any) -> bool:
    return all(_is_action(item, space) for item in cast("Sequence[object]", items))


def tree_unstack(
    value: object,
    n: int,
    unstack_leaf: Callable[[object, int], list[object]],
    *,
    chunks: bool = False,
    space: object = None,
) -> list[object]:
    """Split one batched tree back into N per-lane trees (inverse of tree_stack).

    A list or tuple is the lanes themselves, unless ``space``, that of one lane's value, is a Tuple
    (see :func:`holds_lanes`). A batched array is split on its leading axis by ``unstack_leaf``: a
    chunk ``array[N, horizon, ...]`` keeps each lane's ``horizon`` axis.
    """
    if isinstance(value, dict):
        mapping = cast("Mapping[str, object]", value)
        cols = {
            key: tree_unstack(
                item, n, unstack_leaf, chunks=chunks, space=part_space(space, key)
            )
            for key, item in mapping.items()
        }
        return [{key: cols[key][i] for key in mapping} for i in range(n)]
    if isinstance(value, (list, tuple)):
        seq = cast("Sequence[object]", value)
        if holds_lanes(seq, n, space, chunks=chunks):
            return list(seq)
        if space is None and any(map(_is_text, seq)):
            return list(unstack_leaf(seq, n))
        cols = [
            tree_unstack(item, n, unstack_leaf, chunks=chunks, space=part)
            for item, part in zip(seq, tuple_spaces(space, len(seq)), strict=True)
        ]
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
        self, value: object, n: int, *, chunks: bool = False, space: object = None
    ) -> list[object]:
        self.ensure_available()
        return tree_unstack(value, n, self._unstack_leaf, chunks=chunks, space=space)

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
