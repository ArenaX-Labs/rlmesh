"""Round-trip of the input tree to its wire form; the Rust codec validates."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import fields, replace
from typing import Any, cast

from ._codec import fields_from_wire, fields_to_wire
from .model_inputs import (
    Concat,
    ConcatPart,
    Constant,
    Custom,
    Image,
    InputNode,
    ModelLeaf,
    Rotation,
    State,
    Text,
)

COMMON_LEAF_TYPES = frozenset({"image", "state", "text"})

_MODEL_LEAF_TYPES = COMMON_LEAF_TYPES | {"custom"}


def encode_node(
    node: object,
    encode_leaf: Callable[[Any], dict[str, Any]],
    is_leaf: Callable[[object], bool],
    what: str,
) -> Any:
    """Encode a spec tree node to its structural wire form."""
    if is_leaf(node):
        return encode_leaf(node)
    if isinstance(node, Mapping):
        mapping = cast("Mapping[str, Any]", node)
        return {
            key: encode_node(child, encode_leaf, is_leaf, what)
            for key, child in mapping.items()
        }
    if isinstance(node, tuple):
        children = cast("tuple[Any, ...]", node)
        return [encode_node(child, encode_leaf, is_leaf, what) for child in children]
    raise TypeError(f"{what} node must be a leaf, a dict, or a tuple, got {node!r}")


def decode_node(
    node: object,
    decode_leaf: Callable[[Mapping[str, Any]], Any],
    leaf_types: frozenset[str],
    what: str,
) -> Any:
    """Decode a structural wire form back to a spec tree node.

    A list is a tuple, an object whose ``"type"`` names a leaf is one, any other a dict.
    """
    if isinstance(node, list):
        items = cast("list[Any]", node)
        return tuple(
            decode_node(child, decode_leaf, leaf_types, what) for child in items
        )
    if isinstance(node, Mapping):
        mapping = cast("Mapping[str, Any]", node)
        kind = mapping.get("type")
        if isinstance(kind, str) and kind in leaf_types:
            return decode_leaf(mapping)
        return {
            key: decode_node(child, decode_leaf, leaf_types, what)
            for key, child in mapping.items()
        }
    raise TypeError(f"{what} node must be an object or array, got {node!r}")


# A State is both a whole input and one part of it.
_CONTAINER = ("pad_to", "dtype", "reshape", "container", "clip")
_CONTAINER_FIELDS = tuple(f for f in fields(State) if f.name in _CONTAINER)
_PART_FIELDS = tuple(f for f in fields(State) if f.name not in _CONTAINER)


def _part_to_dict(part: ConcatPart) -> Any:
    if isinstance(part, str):
        return part
    return fields_to_wire(part, [f.name for f in _PART_FIELDS])


def model_leaf_to_dict(item: ModelLeaf) -> dict[str, Any]:
    """Return the JSON-compatible dict form of a model input leaf."""
    if isinstance(item, Image):
        return {"type": "image", **fields_to_wire(item)}
    if isinstance(item, (State, Concat)):
        parts = item.parts if isinstance(item, Concat) else (item,)
        return {
            "type": "state",
            "components": [_part_to_dict(part) for part in parts],
            **fields_to_wire(item, _CONTAINER),
        }
    if isinstance(item, Text):
        return {"type": "text", **fields_to_wire(item)}
    if item.entrypoint is None:
        raise ValueError(
            "custom input holds an in-process callable and cannot be "
            "serialized; use Custom(entrypoint='module:callable') instead"
        )
    # It would ship executable code in a published contract.
    raise ValueError(
        f"custom input carries an entrypoint ({item.entrypoint!r}) and "
        "cannot be published in v1 contract metadata; resolve the spec "
        "locally (the model spec need not travel), or wait for the "
        "allowlist-gated trust system"
    )


def is_model_leaf(node: object) -> bool:
    """Whether ``node`` is one input, not a container of them."""
    return isinstance(node, (Image, State, Concat, Text, Custom))


def model_input_to_dict(node: InputNode) -> Any:
    """Return the structural wire form of a model input tree node."""
    return encode_node(node, model_leaf_to_dict, is_model_leaf, "model input")


def _part_from_dict(item: object) -> ConcatPart:
    if isinstance(item, str):
        return item
    part = cast(Mapping[str, Any], item)
    if part.get("role") is None:
        return Constant(**fields_from_wire(part, fields(Constant)))
    keywords = fields_from_wire(part, _PART_FIELDS)
    if "post_rotate" in keywords:
        keywords["post_rotate"] = Rotation(
            **fields_from_wire(keywords["post_rotate"], fields(Rotation))
        )
    return State(**keywords)


def model_leaf_from_dict(data: Mapping[str, Any]) -> ModelLeaf:
    """Build a model input leaf from canonical (Rust-validated) dict form."""
    kind = data["type"]
    if kind == "image":
        return Image(**fields_from_wire(data, fields(Image)))
    if kind == "state":
        container = fields_from_wire(data, _CONTAINER_FIELDS)
        # One parameterized part is a State on the way back, a bare role stays a Concat.
        parts = tuple(_part_from_dict(part) for part in data["components"])
        if len(parts) == 1 and isinstance(parts[0], State):
            return replace(parts[0], **container)
        return Concat(*parts, **container)
    if kind == "text":
        return Text(**fields_from_wire(data, fields(Text)))
    if kind == "custom":
        # ``host:<key>`` stands for a callable that stayed in its process.
        transform = data["transform"]
        if isinstance(transform, str) and transform.startswith("host:"):
            raise ValueError(
                f"custom input carries a host-placeholder transform "
                f"({transform!r}); it references a host-side callable that "
                "stayed local during resolve and cannot be reconstructed from "
                "the wire form -- resolve the spec locally instead of routing "
                "its internal wire form back through from_dict"
            )
        return Custom(entrypoint=transform)
    raise ValueError(f"unknown model input type {kind!r}")


def model_input_from_dict(node: object) -> InputNode:
    """Build a model input tree node from its canonical form."""
    return cast(
        "InputNode",
        decode_node(node, model_leaf_from_dict, _MODEL_LEAF_TYPES, "model input"),
    )


__all__ = [
    "decode_node",
    "encode_node",
    "is_model_leaf",
    "model_input_from_dict",
    "model_input_to_dict",
    "model_leaf_from_dict",
    "model_leaf_to_dict",
]
