"""Structural tree round-trip for model input nodes.

Validation and canonicalization are done by the Rust codec (see :mod:`._codec`).

Discrimination on the wire is structural: a JSON array is a Tuple, a JSON object
whose ``"type"`` is a leaf discriminant (``image``/``state``/``text``/``custom``)
is a leaf, and any other JSON object is a Dict.

The tree-walkers (:func:`encode_node` / :func:`decode_node`) and
:data:`COMMON_LEAF_TYPES` are reused by :mod:`.env_tags`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

from ._codec import encoding_from_wire, encoding_to_wire, one_or_many, to_pair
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
    """Encode a recursive spec tree node to its structural wire form.

    A leaf (``is_leaf(node)`` true) becomes a dict carrying ``"type"`` via
    ``encode_leaf``; a Python ``Mapping`` (a Dict node) becomes a plain object of
    recursively-encoded subnodes; a Python ``tuple`` (a Tuple node) becomes a JSON
    array. ``what`` names the side for the error message.
    """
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
    """Decode a structural wire form back to a recursive spec tree node.

    Discrimination is structural: a list is a Tuple node, an object whose
    ``"type"`` is in ``leaf_types`` is a leaf (decoded via ``decode_leaf``), and
    any other object is a Dict node (the container type *is* the runtime
    container type). ``what`` names the side for the error message.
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


def _image_to_dict(item: Image) -> dict[str, Any]:
    image: dict[str, Any] = {
        "type": "image",
        "role": item.role,
        "height": item.height,
        "width": item.width,
        "layout": item.layout,
        "dtype": item.dtype,
        "normalize": list(item.normalize)
        if isinstance(item.normalize, tuple)
        else item.normalize,
        "lead_dims": item.lead_dims,
        "upside_down": item.upside_down,
        "resample": item.resample,
    }
    if item.stack != 1:
        image["stack"] = item.stack
    if item.allow_upscale:
        image["allow_upscale"] = True
    if item.fit is not None:
        image["fit"] = item.fit
    if item.channels is not None:
        image["channels"] = item.channels
    if item.optional:
        image["optional"] = True
    if item.fill is not None:
        image["fill"] = item.fill
    if item.crop is not None:
        image["crop"] = item.crop
    if item.crop_area is not None:
        image["crop_area"] = item.crop_area
    if item.crop_mode != "zoom":
        image["crop_mode"] = item.crop_mode
    if item.jpeg_quality is not None:
        image["jpeg_quality"] = item.jpeg_quality
    if item.channel_order != "rgb":
        image["channel_order"] = item.channel_order
    if item.render is not None:
        image["render"] = list(cast("tuple[int, int]", item.render))
    if item.offsets is not None:
        image["offsets"] = list(item.offsets)
    if item.stack_pad != "first":
        image["stack_pad"] = item.stack_pad
    if item.part is not None:
        image["part"] = item.part
    return image


def _part_to_dict(part: State | Constant) -> Any:
    """Return the wire form of one concat part: a bare role string or object.

    A ``CustomEncoding`` part serializes to its ``{base, ...}`` object when its
    arms are ``module:callable`` entrypoints; an in-process callable arm is
    refused (see :func:`._codec.encoding_to_wire`). A :class:`Constant` is the
    role-less form, ``{"dim": N[, "fill": v]}``.
    """
    if isinstance(part, Constant):
        out: dict[str, Any] = {"dim": part.dim}
        if part.fill != 0.0:
            out["fill"] = part.fill
        return out
    role_only = (
        part.encoding is None
        and part.dim is None
        and part.index is None
        and part.range is None
        and not part.optional
        and part.fill == 0.0
        and part.post_rotate is None
        and part.scale is None
        and part.offset is None
        and part.frame is None
        and part.provenance is None
        and part.part is None
        and part.labels is None
        and part.polarity is None
        and part.unit is None
        and part.source == "observation"
    )
    if role_only:
        return part.role
    out = {"role": part.role}
    if part.source == "action":
        out["source"] = "action"
    if part.encoding is not None:
        out["encoding"] = encoding_to_wire(part.encoding)
    if part.dim is not None:
        out["dim"] = part.dim
    if part.index is not None:
        out["index"] = part.index
    if part.optional:
        out["optional"] = True
    if part.range is not None:
        out["range"] = list(part.range)
    if part.fill != 0.0:
        out["fill"] = part.fill
    if part.post_rotate is not None:
        out["post_rotate"] = {
            "encoding": part.post_rotate.encoding,
            "value": list(part.post_rotate.value),
        }
    for name in ("scale", "offset"):
        value = getattr(part, name)
        if isinstance(value, tuple):
            out[f"axis_{name}"] = list(cast("tuple[float, ...]", value))
        elif value is not None:
            out[name] = value
    if part.frame is not None:
        out["frame"] = part.frame
    if isinstance(part.provenance, tuple):
        out["provenance"] = list(cast("tuple[str, ...]", part.provenance))
    elif part.provenance is not None:
        out["provenance"] = part.provenance
    if part.part is not None:
        out["part"] = part.part
    if part.labels is not None:
        out["labels"] = list(part.labels)
    if part.polarity is not None:
        out["polarity"] = part.polarity
    if part.unit is not None:
        out["unit"] = part.unit
    return out


def _state_parts(item: State | Concat) -> tuple[State | Constant, ...]:
    """The concat parts of a State (one) or Concat (several).

    A bare ``State`` leaf is its own single part; its container fields belong to
    the leaf and are emitted at the leaf level by :func:`_state_to_dict`. A
    ``Concat`` part carries only part fields; a part with non-default container
    fields never reaches here (``Concat.__init__`` rejects it at construction).
    """
    if isinstance(item, State):
        return (item,)
    return tuple(State(part) if isinstance(part, str) else part for part in item.parts)


def _state_to_dict(item: State | Concat) -> dict[str, Any]:
    state: dict[str, Any] = {
        "type": "state",
        "components": [_part_to_dict(part) for part in _state_parts(item)],
        "pad_to": item.pad_to,
        "dtype": item.dtype,
        # () is a valid 0-D target; only None means no reshape.
        "reshape": list(item.reshape) if item.reshape is not None else None,
        "container": item.container,
    }
    if item.clip is not None:
        state["clip"] = list(item.clip)
    return state


def model_leaf_to_dict(item: ModelLeaf) -> dict[str, Any]:
    """Return the JSON-compatible dict form of a model input leaf."""
    if isinstance(item, Image):
        return _image_to_dict(item)
    if isinstance(item, (State, Concat)):
        return _state_to_dict(item)
    if isinstance(item, Text):
        return {
            "type": "text",
            "role": item.role,
            "container": item.container,
            "fill": item.fill,
        }
    if item.entrypoint is None:
        raise ValueError(
            "custom input holds an in-process callable and cannot be "
            "serialized; use Custom(entrypoint='module:callable') instead"
        )
    # An entrypoint custom would ship executable code in a published contract; refuse it until a trust model exists.
    raise ValueError(
        f"custom input carries an entrypoint ({item.entrypoint!r}) and "
        "cannot be published in v1 contract metadata; resolve the spec "
        "locally (the model spec need not travel), or wait for the "
        "allowlist-gated trust system"
    )


def _is_model_leaf(node: object) -> bool:
    return isinstance(node, (Image, State, Concat, Text, Custom))


def model_input_to_dict(node: InputNode) -> Any:
    """Return the structural wire form of a model input tree node.

    A leaf becomes a dict carrying ``"type"``; a Python ``dict`` (a Dict node)
    becomes a plain object of recursively-encoded subnodes; a Python ``tuple``
    (a Tuple node) becomes a JSON array.
    """
    return encode_node(node, model_leaf_to_dict, _is_model_leaf, "model input")


def _part_from_dict(item: object) -> ConcatPart:
    """Build one concat part from canonical form: a bare role, State or Constant."""
    if isinstance(item, str):
        return item
    part = cast(Mapping[str, Any], item)
    if part.get("role") is None:
        return Constant(dim=int(part["dim"]), fill=float(part.get("fill", 0.0)))
    post_rotate = part.get("post_rotate")
    return State(
        role=part["role"],
        encoding=encoding_from_wire(part.get("encoding")),
        dim=part.get("dim"),
        index=part.get("index"),
        optional=bool(part.get("optional", False)),
        range=to_pair(part.get("range")),
        fill=float(part.get("fill", 0.0)),
        post_rotate=None
        if post_rotate is None
        else Rotation(
            encoding=post_rotate["encoding"],
            value=tuple(float(value) for value in post_rotate["value"]),
        ),
        scale=part.get("axis_scale", part.get("scale")),
        offset=part.get("axis_offset", part.get("offset")),
        frame=part.get("frame"),
        provenance=one_or_many(part.get("provenance")),
        part=part.get("part"),
        labels=part.get("labels"),
        source=part.get("source", "observation"),
        polarity=part.get("polarity"),
        unit=part.get("unit"),
    )


def _decode_normalize(raw: Any) -> bool | tuple[float, float]:
    """Decode the overloaded ``normalize`` field: a bool, or a ``[low, high]`` list."""
    if isinstance(raw, (list, tuple)):
        pair = to_pair(raw)
        assert pair is not None
        return pair
    return bool(raw)


def model_leaf_from_dict(data: Mapping[str, Any]) -> ModelLeaf:
    """Build a model input leaf from canonical (Rust-validated) dict form."""
    kind = data["type"]
    if kind == "image":
        return Image(
            role=data["role"],
            height=data.get("height"),
            width=data.get("width"),
            layout=data.get("layout", "hwc"),
            channels=data.get("channels"),
            dtype=data.get("dtype", "uint8"),
            normalize=_decode_normalize(data.get("normalize", False)),
            optional=bool(data.get("optional", False)),
            fill=data.get("fill"),
            lead_dims=int(data.get("lead_dims", 0)),
            upside_down=bool(data.get("upside_down", False)),
            resample=data.get("resample", "bilinear"),
            allow_upscale=bool(data.get("allow_upscale", False)),
            fit=one_or_many(data.get("fit")),
            stack=int(data.get("stack", 1)),
            crop=data.get("crop"),
            crop_area=data.get("crop_area"),
            crop_mode=data.get("crop_mode", "zoom"),
            jpeg_quality=data.get("jpeg_quality"),
            channel_order=data.get("channel_order", "rgb"),
            render=None
            if (render := data.get("render")) is None
            else (int(render[0]), int(render[1])),
            offsets=None
            if (offsets := data.get("offsets")) is None
            else tuple(int(offset) for offset in offsets),
            stack_pad=data.get("stack_pad", "first"),
            part=data.get("part"),
        )
    if kind == "state":
        reshape = data.get("reshape")
        reshape_t = None if reshape is None else tuple(int(n) for n in reshape)
        pad_to = data.get("pad_to")
        dtype = data.get("dtype", "float32")
        container = data.get("container", "array")
        clip = to_pair(data.get("clip"))
        # A single parameterized part round-trips to a bare State; a bare role or several parts stay a Concat.
        parts = tuple(_part_from_dict(part) for part in data["components"])
        if len(parts) == 1 and isinstance(parts[0], State):
            base = parts[0]
            return State(
                role=base.role,
                encoding=base.encoding,
                dim=base.dim,
                index=base.index,
                optional=base.optional,
                range=base.range,
                fill=base.fill,
                post_rotate=base.post_rotate,
                scale=base.scale,
                offset=base.offset,
                frame=base.frame,
                provenance=base.provenance,
                part=base.part,
                labels=base.labels,
                source=base.source,
                polarity=base.polarity,
                unit=base.unit,
                pad_to=pad_to,
                dtype=dtype,
                reshape=reshape_t,
                container=container,
                clip=clip,
            )
        return Concat(
            *parts,
            pad_to=pad_to,
            dtype=dtype,
            reshape=reshape_t,
            container=container,
            clip=clip,
        )
    if kind == "text":
        return Text(
            role=data["role"],
            container=data.get("container", "str"),
            fill=data.get("fill"),
        )
    if kind == "custom":
        # The resolver's ``host:<key>`` transform is a local callable, not an entrypoint; reject it rather than mint an importable Custom.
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
    """Build a model input tree node from canonical (Rust-validated) form.

    Discrimination is structural: a list is a Tuple, an object whose ``"type"``
    is a leaf discriminant is a leaf, any other object is a Dict.
    """
    return cast(
        "InputNode",
        decode_node(node, model_leaf_from_dict, _MODEL_LEAF_TYPES, "model input"),
    )


__all__ = [
    "decode_node",
    "encode_node",
    "model_input_from_dict",
    "model_input_to_dict",
    "model_leaf_from_dict",
    "model_leaf_to_dict",
]
