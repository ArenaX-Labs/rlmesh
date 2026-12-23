"""The environment side: sparse semantics over its spaces."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeAlias, cast

from ..constants import ENV_METADATA_KEY
from ._codec import (
    check_accept_set,
    check_labels,
    check_polarity,
    check_unit,
    hashable_node,
    normalize_spec,
    one_or_many,
    to_pair,
)
from .action import Action
from .action_serialization import action_from_dict, action_to_dict
from .model_serialization import COMMON_LEAF_TYPES, decode_node, encode_node
from .vocabularies import Frame, ImageLayout, Polarity, Provenance, RotationEncoding


@dataclass(frozen=True)
class ImageTag:
    """A camera image entry in an environment observation.

    Attributes:
        role: Semantic role used for matching, e.g. ``image/primary``.
        layout: Axis layout of the stored image.
        upside_down: Whether the image is rendered rotated 180 degrees (not
            mirrored). The adapter rotates only when the env and the model
            disagree.
        part: The body part this camera sits on, when the role repeats on a
            body: any name both sides spell the same.
    """

    role: str
    layout: ImageLayout = "hwc"
    upside_down: bool = False
    part: str | None = field(default=None, kw_only=True)


@dataclass(frozen=True)
class StateTag:
    """A numeric proprioception entry in an environment observation.

    Attributes:
        role: Semantic role used for matching, e.g. ``proprio/eef_pos``.
        encoding: Rotation encoding when the role is a rotation, or a sequence
            of them: the env's own first, then others it can be read as.
        range: Optional ``(low, high)`` range, where the space leaves this leaf
            unbounded. One that disagrees with finite bounds is an error.
        frame: Coordinate frame of an absolute pose. A model that declares a
            different one fails resolution.
        provenance: Where the numbers come from: ``"sensed"`` (a sensor or its
            simulated equivalent), ``"estimated"`` or ``"privileged"``
            (simulator truth). An env may publish one role under several.
        part: The body part this entry belongs to, when the role repeats on a
            body: any name both sides spell the same.
        labels: The axis names in the order the env emits them, one per element.
            A model that names labels must name the same set, in any order.
        polarity: Whether a higher gripper reading is more open (``"open"``) or
            more closed (``"close"``). A model that reads the other one is
            refused unless it allows ``"flip_gripper"``.
        unit: The SI size of one unit of these values: ``1.0`` for radians or
            metres, ``0.0174533`` for degrees. A model that declares another
            one is refused unless it allows ``"convert_units"``.
    """

    role: str
    encoding: RotationEncoding | Sequence[RotationEncoding] | None = None
    range: tuple[float, float] | None = None
    frame: Frame | None = field(default=None, kw_only=True)
    provenance: Provenance | None = field(default=None, kw_only=True)
    part: str | None = field(default=None, kw_only=True)
    labels: Sequence[str] | None = field(default=None, kw_only=True)
    polarity: Polarity | None = field(default=None, kw_only=True)
    unit: float | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(self, "encoding", one_or_many(self.encoding))
        check_accept_set("StateTag", self.role, self.encoding)
        object.__setattr__(
            self, "labels", check_labels("StateTag", self.role, self.labels)
        )
        check_polarity("StateTag", self.role, self.polarity)
        object.__setattr__(self, "unit", check_unit("StateTag", self.role, self.unit))


@dataclass(frozen=True)
class TextTag:
    """A text entry (typically the task instruction) in an observation.

    Attributes:
        role: Semantic role used for matching, e.g. ``INSTRUCTION``.
    """

    role: str


@dataclass(frozen=True)
class Field:
    """One slice of a flat numeric observation leaf, placed by the fields before it.

    A field without a ``role`` is a *skip* over elements no model reads, and carries
    only ``dim``.

    Attributes:
        role: Semantic role matched against model state parts, or None to skip.
        dim: Number of elements this field occupies.
        encoding: See :attr:`StateTag.encoding`.
        range: See :attr:`StateTag.range`.
        frame: See :attr:`StateTag.frame`.
        provenance: See :attr:`StateTag.provenance`.
        part: See :attr:`StateTag.part`.
        labels: The axis names of this field, ``dim`` of them; see
            :attr:`StateTag.labels`.
        polarity: See :attr:`StateTag.polarity`.
        unit: See :attr:`StateTag.unit`.
    """

    role: str | None = None
    dim: int = 0
    encoding: RotationEncoding | Sequence[RotationEncoding] | None = None
    range: tuple[float, float] | None = None
    frame: Frame | None = field(default=None, kw_only=True)
    provenance: Provenance | None = field(default=None, kw_only=True)
    part: str | None = field(default=None, kw_only=True)
    labels: Sequence[str] | None = field(default=None, kw_only=True)
    polarity: Polarity | None = field(default=None, kw_only=True)
    unit: float | None = field(default=None, kw_only=True)
    # ``dim = 0`` only satisfies the order of dataclass fields.

    def __post_init__(self) -> None:
        if self.dim < 1:
            raise ValueError(f"Field {self.role!r}: dim must be >= 1, got {self.dim}")
        object.__setattr__(self, "encoding", one_or_many(self.encoding))
        check_accept_set("Field", self.role, self.encoding)
        object.__setattr__(
            self, "labels", check_labels("Field", self.role, self.labels)
        )
        check_polarity("Field", self.role, self.polarity)
        object.__setattr__(self, "unit", check_unit("Field", self.role, self.unit))
        if self.labels is not None and len(self.labels) != self.dim:
            raise ValueError(
                f"Field {self.role!r}: dim {self.dim} disagrees with the "
                f"{len(self.labels)} labels; one label per element"
            )


@dataclass(frozen=True, init=False)
class Split:
    """One flat numeric observation leaf, split into role fields.

    The fields are passed positionally::

        Split(Field(EEF_POS, 3), Field(GRIPPER, 1))

    The widths must sum to the leaf's. A role may repeat across parts or
    provenances, never within one.

    Attributes:
        fields: State fields in vector order.
    """

    fields: tuple[Field, ...]

    def __init__(self, *fields: Field) -> None:
        if not fields:
            raise ValueError("Split needs at least one Field")
        keys = [
            (field.role, field.part, field.provenance)
            for field in fields
            if field.role is not None
        ]
        if len(keys) != len(set(keys)):
            raise ValueError("Split declares a role more than once")
        object.__setattr__(self, "fields", tuple(fields))


ObsLeaf: TypeAlias = ImageTag | StateTag | TextTag | Split

ObsNode: TypeAlias = "ObsLeaf | Mapping[str, ObsNode] | tuple[ObsNode, ...]"


def _field_to_dict(field: Field) -> dict[str, Any]:
    out: dict[str, Any] = {
        "role": field.role,
        "dim": field.dim,
        "encoding": field.encoding,
        "range": list(field.range) if field.range else None,
    }
    if field.frame is not None:
        out["frame"] = field.frame
    if field.provenance is not None:
        out["provenance"] = field.provenance
    if field.part is not None:
        out["part"] = field.part
    if field.labels is not None:
        out["labels"] = list(field.labels)
    if field.polarity is not None:
        out["polarity"] = field.polarity
    if field.unit is not None:
        out["unit"] = field.unit
    return out


def _field_from_dict(item: Mapping[str, Any]) -> Field:
    return Field(
        role=item.get("role"),
        dim=int(item["dim"]),
        encoding=one_or_many(item.get("encoding")),
        range=to_pair(item.get("range")),
        frame=item.get("frame"),
        provenance=item.get("provenance"),
        part=item.get("part"),
        labels=item.get("labels"),
        polarity=item.get("polarity"),
        unit=item.get("unit"),
    )


def _leaf_to_dict(tag: ObsLeaf) -> dict[str, Any]:
    if isinstance(tag, ImageTag):
        image: dict[str, Any] = {
            "type": "image",
            "role": tag.role,
            "layout": tag.layout,
            "upside_down": tag.upside_down,
        }
        if tag.part is not None:
            image["part"] = tag.part
        return image
    if isinstance(tag, StateTag):
        state: dict[str, Any] = {
            "type": "state",
            "role": tag.role,
            "encoding": tag.encoding,
            "range": list(tag.range) if tag.range else None,
        }
        if tag.frame is not None:
            state["frame"] = tag.frame
        if tag.provenance is not None:
            state["provenance"] = tag.provenance
        if tag.part is not None:
            state["part"] = tag.part
        if tag.labels is not None:
            state["labels"] = list(tag.labels)
        if tag.polarity is not None:
            state["polarity"] = tag.polarity
        if tag.unit is not None:
            state["unit"] = tag.unit
        return state
    if isinstance(tag, Split):
        return {
            "type": "split",
            "fields": [_field_to_dict(field) for field in tag.fields],
        }
    return {"type": "text", "role": tag.role}


def _is_obs_leaf(node: object) -> bool:
    return isinstance(node, (ImageTag, StateTag, TextTag, Split))


def obs_node_to_dict(node: ObsNode) -> Any:
    """Return the structural wire form of an observation tree node."""
    return encode_node(node, _leaf_to_dict, _is_obs_leaf, "observation")


_OBS_LEAF_TYPES = COMMON_LEAF_TYPES | {"split"}


def _leaf_from_dict(item: Mapping[str, Any]) -> ObsLeaf:
    kind = item["type"]
    if kind == "image":
        return ImageTag(
            role=item["role"],
            layout=item.get("layout", "hwc"),
            upside_down=bool(item.get("upside_down", False)),
            part=item.get("part"),
        )
    if kind == "state":
        return StateTag(
            role=item["role"],
            encoding=one_or_many(item.get("encoding")),
            range=to_pair(item.get("range")),
            frame=item.get("frame"),
            provenance=item.get("provenance"),
            part=item.get("part"),
            labels=item.get("labels"),
            polarity=item.get("polarity"),
            unit=item.get("unit"),
        )
    if kind == "split":
        return Split(*(_field_from_dict(field) for field in item["fields"]))
    if kind == "text":
        return TextTag(role=item["role"])
    raise ValueError(f"unknown observation leaf type {kind!r}")


def obs_node_from_dict(node: object) -> ObsNode:
    """Build an observation tree node from its canonical form."""
    return cast(
        "ObsNode",
        decode_node(node, _leaf_from_dict, _OBS_LEAF_TYPES, "observation"),
    )


@dataclass(frozen=True)
class ObservationRoles:
    """The observation roles an environment declares, in declaration order.

    Attributes:
        images: Roles of :class:`ImageTag` leaves.
        states: Roles of :class:`StateTag` leaves and of :class:`Field` slices.
        texts: Roles of :class:`TextTag` leaves.
    """

    images: tuple[str, ...] = ()
    states: tuple[str, ...] = ()
    texts: tuple[str, ...] = ()


_RolePart: TypeAlias = tuple[str, str | None, str | None]


def _walk_observation_roles(
    node: object,
    images: list[_RolePart],
    states: list[_RolePart],
    texts: list[_RolePart],
) -> None:
    """Collect ``(role, part, provenance)`` keys in declaration order."""
    if isinstance(node, Mapping):
        for child in cast("Mapping[str, Any]", node).values():
            _walk_observation_roles(child, images, states, texts)
    elif isinstance(node, tuple):
        for child in cast("tuple[Any, ...]", node):
            _walk_observation_roles(child, images, states, texts)
    elif isinstance(node, ImageTag):
        images.append((node.role, node.part, None))
    elif isinstance(node, StateTag):
        states.append((node.role, node.part, node.provenance))
    elif isinstance(node, Split):
        states.extend(
            (f.role, f.part, f.provenance) for f in node.fields if f.role is not None
        )
    elif isinstance(node, TextTag):
        texts.append((node.role, None, None))
    else:
        raise TypeError(
            f"observation node must be a leaf, a dict, or a tuple, got {node!r}"
        )


@dataclass(frozen=True)
class EnvTags:
    """Declarative tags of an environment's observation and action.

    Attributes:
        observation: The tag tree, shaped like the observation space: a ``dict``
            for a ``Dict`` space, a ``tuple`` for a ``Tuple`` space, or a bare
            :class:`ImageTag`, :class:`StateTag`, :class:`TextTag` or
            :class:`Split` for a single leaf.
        action: Layout of the action vector accepted by ``step``.
    """

    observation: ObsNode
    action: Action

    def __post_init__(self) -> None:
        images: list[_RolePart] = []
        states: list[_RolePart] = []
        texts: list[_RolePart] = []
        _walk_observation_roles(self.observation, images, states, texts)
        for kind, keys in (("image", images), ("state", states), ("text", texts)):
            seen: set[_RolePart] = set()
            for key in keys:
                if key in seen:
                    role, part, provenance = key
                    where = "" if part is None else f" under part {part!r}"
                    if provenance is not None:
                        where += f" with provenance {provenance!r}"
                    raise ValueError(
                        f"env tags declare {kind} role {role!r}{where} more than once"
                    )
                seen.add(key)

    def __hash__(self) -> int:
        """Ignore key order, as ``__eq__`` does."""
        return hash((hashable_node(self.observation), self.action))

    @property
    def observation_roles(self) -> ObservationRoles:
        """The declared observation roles, grouped by kind."""
        images: list[_RolePart] = []
        states: list[_RolePart] = []
        texts: list[_RolePart] = []
        _walk_observation_roles(self.observation, images, states, texts)
        return ObservationRoles(
            images=tuple(role for role, _, _ in images),
            states=tuple(role for role, _, _ in states),
            texts=tuple(role for role, _, _ in texts),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dict form of these tags."""
        raw = {
            "observation": obs_node_to_dict(self.observation),
            "action": action_to_dict(self.action),
        }
        return normalize_spec("env", raw, allow_custom=True)

    def to_json(self) -> str:
        """Return these tags serialized as a JSON string."""
        from ..._rlmesh import adapters_spec_normalize

        return adapters_spec_normalize(
            "env", json.dumps(self.to_dict(), allow_nan=False), False
        )

    def to_metadata(self) -> dict[str, Any]:
        """Return a metadata fragment to merge into the env contract."""
        return {ENV_METADATA_KEY: self.to_dict()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EnvTags:
        """Build tags from :meth:`to_dict` output."""
        canonical = normalize_spec("env", data, allow_custom=True)
        return cls(
            observation=obs_node_from_dict(canonical["observation"]),
            action=action_from_dict(canonical["action"]),
        )

    @classmethod
    def from_json(cls, payload: str) -> EnvTags:
        """Build tags from :meth:`to_json` output."""
        return cls.from_dict(json.loads(payload))

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, Any]) -> EnvTags | None:
        """Extract tags from env contract metadata, or None when absent."""
        payload = metadata.get(ENV_METADATA_KEY)
        if payload is None:
            return None
        if not isinstance(payload, Mapping):
            from ..resolver import AdapterResolutionError

            raise AdapterResolutionError(
                f"metadata key {ENV_METADATA_KEY!r} must hold a mapping"
            )
        return cls.from_dict(cast(Mapping[str, Any], payload))


__all__ = [
    "EnvTags",
    "Field",
    "ImageTag",
    "ObsLeaf",
    "ObsNode",
    "ObservationRoles",
    "Split",
    "StateTag",
    "TextTag",
]
