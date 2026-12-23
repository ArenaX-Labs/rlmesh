"""Input leaves declared by models; their place in the tree is their place in the payload."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import InitVar, dataclass, field
from typing import Any, Literal, TypeAlias

from ._codec import (
    axis_or_scalar,
    check_accept_set,
    check_labels,
    check_polarity,
    check_unit,
    one_or_many,
)
from .custom_encoding import CustomEncoding
from .vocabularies import (
    ChannelOrder,
    CropMode,
    FitMode,
    Frame,
    ImageLayout,
    Polarity,
    Provenance,
    Resample,
    RotationEncoding,
    StackPad,
    StackSpec,
)

ObsTransform: TypeAlias = Callable[[Mapping[str, Any]], Any]


@dataclass(frozen=True)
class Image:
    """An image input expected by a model.

    The steps run in the order upright, JPEG, crop, resize, channel order, normalise,
    cast, layout, leading axes, stack.

    Attributes:
        role: Semantic role matched against env image features.
        height: Target image height, or None to keep the env height.
        width: Target image width, or None to keep the env width.
        size: Sets both ``height`` and ``width``, for a square target.
        layout: Axis layout the model expects. The adapter transposes silently,
            so a model that wants ``"chw"`` must say so.
        channels: Channel count the model expects. A different one at the env is
            an error: nothing converts between RGB and grayscale.
        dtype: NumPy dtype name the model expects.
        normalize: Map 8-bit pixels before the cast: ``True`` into ``[0, 1]``,
            or into a ``(low, high)`` pair. It needs a float
            ``dtype``, unless every level comes out whole in the one set.
        lead_dims: Number of leading singleton axes to add (batch/time).
        upside_down: Whether the model was trained on images rotated 180 degrees
            (not mirrored). The adapter rotates only when the env and the model
            disagree.
        resample: Resize algorithm of the training pipeline. A plain name is
            OpenCV's and torch's (``"area"`` is ``INTER_AREA``), an ``_aa`` name
            PIL's antialiased filter. Bare ``"bicubic"`` and ``"lanczos3"`` are
            refused, since the libraries' kernels differ.
        allow_upscale: Permit a target larger than the env's camera, which is
            otherwise an error.
        fit: For a target of another aspect ratio: ``"stretch"`` (distort),
            ``"crop"`` (cover, then cut the center) or ``"pad"`` (letterbox), or
            a sequence of them in preference order, of which the first that
            needs no disallowed upscale is taken. Without it such a target is an
            error.
        optional: Fill the frame when the env does not provide this camera,
            instead of failing resolution. Needs the target size and
            ``channels``.
        fill: The raw 8-bit level (0-255) of that frame, before the
            normalisation; default 0 (black).
        stack: Number of frames to stack on a new leading axis. The env still
            sends one frame per step.
        offsets: Which frames ``stack`` gathers, as steps back from the current
            one, oldest first: ``(-6, -4, -2, 0)``. As many as ``stack``, over
            at most 128 frames. ``None`` is the last ``stack`` ones.
        stride: An evenly spaced window: ``stack=4, stride=2`` is
            ``offsets=(-6, -4, -2, 0)``.
        stack_pad: What fills the window at the start of an episode:
            ``"first"`` repeats the first frame, ``"black"`` is a black frame
            put through this input's steps, so ``-1.0`` under
            ``normalize=(-1.0, 1.0)``.
        crop: Fraction of each side a center crop keeps, in ``(0, 1]``.
        crop_area: The same crop as a fraction of the area, as training
            pipelines usually quote it (``0.9`` keeps ``0.949`` of each side).
        crop_mode: ``"zoom"`` samples the box straight onto the target, as PIL's
            ``Image.resize(size, box=...)``; ``"slice"`` cuts whole pixels
            first and resizes those, as a NumPy slice does.
        jpeg_quality: Quality (1-100) of a JPEG round-trip of the upright frame,
            before the crop and resize, for a model trained on stored JPEGs.
            Needs 3 channels.
        channel_order: ``"bgr"`` swaps red and blue after the crop and resize.
            Needs 3 channels.
        render: The camera resolution the model was trained against, as an
            ``int`` or an ``(height, width)`` pair. It is checked, never resized
            to: configure the environment to render at this size.
        part: The body part the camera sits on, when the role repeats on a body.
            ``None`` takes the env's only camera of the role.
    """

    role: str
    height: int | None = None
    width: int | None = None
    layout: ImageLayout = "hwc"
    channels: int | None = None
    dtype: str = "uint8"
    normalize: bool | tuple[float, float] = False
    lead_dims: int = 0
    upside_down: bool = False
    resample: Resample = "bilinear"
    allow_upscale: bool = False
    fit: FitMode | Sequence[FitMode] | None = None
    optional: bool = False
    fill: int | None = None
    stack: int = 1
    crop: float | None = field(default=None, kw_only=True)
    crop_area: float | None = field(default=None, kw_only=True)
    crop_mode: CropMode = field(default="zoom", kw_only=True)
    jpeg_quality: int | None = field(default=None, kw_only=True)
    channel_order: ChannelOrder = field(default="rgb", kw_only=True)
    render: int | tuple[int, int] | None = field(default=None, kw_only=True)
    offsets: StackSpec | None = field(default=None, kw_only=True)
    stack_pad: StackPad = field(default="first", kw_only=True)
    part: str | None = field(default=None, kw_only=True)
    size: InitVar[int | None] = None
    stride: InitVar[int | None] = field(default=None, kw_only=True)

    def __post_init__(self, size: int | None, stride: int | None) -> None:
        if size is not None:
            if self.height is not None or self.width is not None:
                raise ValueError(
                    f"Image {self.role!r}: pass size=, or height=/width=, not both"
                )
            object.__setattr__(self, "height", size)
            object.__setattr__(self, "width", size)
        if self.crop is not None and self.crop_area is not None:
            raise ValueError(
                f"Image {self.role!r}: pass crop (a side fraction) or crop_area "
                "(an area fraction), not both"
            )
        for name in ("crop", "crop_area"):
            fraction = getattr(self, name)
            if fraction is None:
                continue
            fraction = float(fraction)
            if not 0.0 < fraction <= 1.0:
                raise ValueError(
                    f"Image {self.role!r}: {name} must be a fraction in (0, 1], "
                    f"got {fraction}"
                )
            object.__setattr__(self, name, fraction)
        if self.jpeg_quality is not None and not 1 <= self.jpeg_quality <= 100:
            raise ValueError(
                f"Image {self.role!r}: jpeg_quality must be between 1 and 100, "
                f"got {self.jpeg_quality}"
            )
        if self.render is not None:
            render = self.render
            if isinstance(render, int):
                render = (render, render)
            else:
                try:
                    height, width = render
                except (TypeError, ValueError):
                    raise ValueError(
                        f"Image {self.role!r}: render must be an int or a "
                        f"(height, width) pair, got {self.render!r}"
                    ) from None
                render = (int(height), int(width))
            for axis, value in zip(("height", "width"), render, strict=True):
                if not 1 <= value <= 4096:
                    raise ValueError(
                        f"Image {self.role!r}: render {axis} must be between 1 "
                        f"and 4096, got {value}"
                    )
            object.__setattr__(self, "render", render)
        # The Rust resolver checks the window.
        if stride is not None:
            if self.offsets is not None:
                raise ValueError(
                    f"Image {self.role!r}: pass stride=, or offsets=, not both"
                )
            if stride < 1:
                raise ValueError(
                    f"Image {self.role!r}: stride must be >= 1, got {stride}"
                )
            object.__setattr__(
                self,
                "offsets",
                tuple(-(self.stack - 1 - step) * stride for step in range(self.stack)),
            )
        elif self.offsets is not None:
            object.__setattr__(self, "offsets", tuple(int(v) for v in self.offsets))
        if self.fill is not None and not self.optional:
            raise ValueError(
                f"Image {self.role!r}: fill only applies to an optional camera; "
                "set optional=True or drop fill"
            )
        object.__setattr__(self, "fit", one_or_many(self.fit))
        norm = self.normalize
        if norm is not True and norm is not False:
            try:
                low, high = norm
            except (TypeError, ValueError):
                raise ValueError(
                    "Image.normalize must be a bool or a (low, high) range, "
                    f"got {norm!r}"
                ) from None
            low, high = float(low), float(high)
            if not (math.isfinite(low) and math.isfinite(high)):
                raise ValueError("Image.normalize range must be finite")
            if low > high:
                raise ValueError(
                    f"Image.normalize range min must be <= max, got ({low}, {high})"
                )
            object.__setattr__(self, "normalize", (low, high))


@dataclass(frozen=True, kw_only=True)
class Rotation:
    """A literal rotation, for a model state part's ``post_rotate``.

    Attributes:
        encoding: Rotation encoding ``value`` is written in.
        value: The rotation's components in that encoding. It must already be a
            rotation, within ``1e-4``.
    """

    encoding: RotationEncoding
    value: tuple[float, ...]

    @classmethod
    def from_matrix(cls, rows: Iterable[Iterable[float]]) -> Rotation:
        """Build a ``rot6d`` literal from a 3x3 matrix given as three rows."""
        matrix = [[float(value) for value in row] for row in rows]
        if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
            raise ValueError(
                f"Rotation.from_matrix needs a 3x3 matrix, got "
                f"{len(matrix)} rows of {[len(row) for row in matrix]}"
            )
        return cls(
            encoding="rot6d",
            value=tuple(matrix[row][col] for col in (0, 1) for row in (0, 1, 2)),
        )


@dataclass(frozen=True, kw_only=True)
class Constant:
    """A constant part of a :class:`Concat`: ``dim`` copies of ``fill``.

    For a slot the checkpoint was trained to see at a fixed value.

    Attributes:
        dim: Width of the constant block.
        fill: The value every element carries.
    """

    dim: int = 1
    fill: float = 0.0


@dataclass(frozen=True)
class State:
    """A numeric state input expected by a model, read from one role.

    Use :class:`Concat` to pack several into one tensor; a ``State`` is also its part,
    with ``pad_to``, ``dtype``, ``reshape``, ``container`` and ``clip`` left alone.

    A part is converted in the order labels, rotation, ``index`` or ``dim``, range,
    polarity and unit, scale, offset. The parts are then concatenated, clipped and
    padded.

    Attributes:
        role: Semantic role matched against env state features.
        encoding: Rotation encoding the model reads, or a sequence in preference
            order: the env's own when it is listed, else the first. A
            :class:`CustomEncoding` stands alone. ``"gravity_xyz"`` reads any
            rotation as the direction of gravity in the body frame.
        dim: Optional number of leading elements to keep from the source.
        index: Optional single element to select after any conversion.
        optional: Fill this part when the env does not declare the role, instead
            of failing resolution. Needs ``index``, ``dim``, ``labels`` or
            ``encoding`` to know the width.
        range: Optional ``(low, high)`` the env's range is mapped onto. Without
            a range on the env side it does nothing: it does not clamp.
        fill: What an absent ``optional`` part contributes, before its scale and
            offset.
        post_rotate: A fixed :class:`Rotation` applied to the env's before it is
            re-encoded: ``R_out = R_in @ R(post_rotate)``.
        scale: Multiplier: one float, or one per axis in this part's own
            ``labels`` order.
        offset: Addend applied after ``scale``, in the same two forms: a stand
            pose is ``offset=tuple(-q for q in DEFAULT_POSE)``.
        frame: Coordinate frame the checkpoint reads this pose in. One the env
            contradicts fails resolution; one it does not declare draws a
            caution.
        provenance: Where the numbers must come from: ``"sensed"``,
            ``"estimated"`` or ``"privileged"``, or a sequence of those it
            accepts. It also picks the leaf where an env publishes the role
            under several.
        part: The body part this part reads, when the role repeats on a body.
            ``None`` takes the env's only leaf of the role.
        labels: The axis names in the order the checkpoint was trained on. They
            fix the width; the env's axes are reordered by name, and both sides
            must name the same set.
        source: ``"observation"``, or ``"action"`` for the model's own previous
            output; see :func:`Previous`.
        polarity: Whether the checkpoint reads a higher gripper value as more
            open (``"open"``) or more closed (``"close"``), after this part's
            own ``scale``. The other one at the env is refused unless the spec
            allows ``"flip_gripper"``.
        unit: The SI size of one unit of this reading, on the env's or robot's
            side of this part's own ``scale`` and ``offset``: of what they take.
            ``1.0`` for a model that scales radians or metres, ``0.0174533`` for
            one that takes degrees. A model that reads ``0.05 * velocity`` in
            rad/s is ``scale=0.05, unit=1.0``. An env that declares another unit
            is refused unless the spec allows ``"convert_units"``, a ``scale``
            that already is the conversion is refused beside it, and a robot is
            refused unless this is stated.
        pad_to: Zero-pad the vector to this length, as the last step.
        dtype: NumPy dtype name of the resulting value.
        reshape: Optional target shape for the resulting value.
        container: Emit a NumPy array or a plain Python list.
        clip: Clamp the vector to ``(low, high)``, before ``pad_to``.
    """

    role: str
    encoding: RotationEncoding | Sequence[RotationEncoding] | CustomEncoding | None = (
        None
    )
    dim: int | None = None
    index: int | None = None
    optional: bool = False
    range: tuple[float, float] | None = None
    fill: float = field(default=0.0, kw_only=True)
    post_rotate: Rotation | None = field(default=None, kw_only=True)
    scale: float | Sequence[float] | None = field(default=None, kw_only=True)
    offset: float | Sequence[float] | None = field(default=None, kw_only=True)
    frame: Frame | None = field(default=None, kw_only=True)
    provenance: Provenance | Sequence[Provenance] | None = field(
        default=None, kw_only=True
    )
    part: str | None = field(default=None, kw_only=True)
    labels: Sequence[str] | None = field(default=None, kw_only=True)
    source: Literal["observation", "action"] = field(
        default="observation", kw_only=True
    )
    polarity: Polarity | None = field(default=None, kw_only=True)
    unit: float | None = field(default=None, kw_only=True)
    pad_to: int | None = None
    dtype: str = "float32"
    reshape: tuple[int, ...] | None = None
    container: Literal["array", "list"] = "array"
    clip: tuple[float, float] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.dim is not None and self.index is not None:
            raise ValueError(
                f"State {self.role!r}: set dim or index, not both "
                "(index selects one element, dim truncates to the leading N)"
            )
        if self.source not in ("observation", "action"):
            raise ValueError(
                f"State {self.role!r}: source must be 'observation' or 'action', "
                f"got {self.source!r}"
            )
        if self.source == "action" and (
            self.encoding is not None
            or self.index is not None
            or self.range is not None
            or self.optional
            or self.post_rotate is not None
            or self.scale is not None
            or self.offset is not None
            or self.frame is not None
            or self.provenance is not None
            or self.polarity is not None
        ):
            raise ValueError(
                f"State {self.role!r}: source='action' reads the model's own raw "
                "output and carries only part/labels/dim/fill; drop encoding/index/"
                "range/optional/post_rotate/scale/offset/frame/provenance/polarity"
            )
        if self.fill != 0.0 and not self.optional and self.source == "observation":
            raise ValueError(
                f"State {self.role!r}: fill applies only to an optional part; a "
                "non-optional part takes its values from the env"
            )
        if self.post_rotate is not None:
            if self.encoding is None:
                raise ValueError(
                    f"State {self.role!r}: post_rotate needs a rotation encoding"
                )
            if isinstance(self.encoding, CustomEncoding):
                raise ValueError(
                    f"State {self.role!r}: post_rotate cannot combine with a custom "
                    "encoding; fold the rotation into the repack"
                )
        object.__setattr__(self, "encoding", one_or_many(self.encoding))
        check_accept_set("State", self.role, self.encoding)
        object.__setattr__(self, "provenance", one_or_many(self.provenance))
        for name in ("scale", "offset"):
            object.__setattr__(
                self,
                name,
                axis_or_scalar("State", self.role, name, getattr(self, name)),
            )
        object.__setattr__(
            self, "labels", check_labels("State", self.role, self.labels)
        )
        check_polarity("State", self.role, self.polarity)
        object.__setattr__(self, "unit", check_unit("State", self.role, self.unit))
        if self.labels is not None:
            if self.index is not None:
                raise ValueError(
                    f"State {self.role!r}: set labels or index, not both (labels name "
                    "every axis of the leaf, so drop one of them)"
                )
            if self.dim is not None and self.dim != len(self.labels):
                raise ValueError(
                    f"State {self.role!r}: dim {self.dim} disagrees with the "
                    f"{len(self.labels)} labels; labels fix the width, so drop dim"
                )


def Previous(  # noqa: N802 -- a part constructor, read like the leaf classes
    role: str, *, part: str | None = None, fill: float = 0.0
) -> State:
    """The model's own previous action as a state part.

    It reads the raw action executed at the previous step, before the actuator's
    ``scale`` and ``offset``. Every executed action must reach the adapter, a replayed
    one too: a missed step fails the next observation.

    Args:
        role: The action role to read back (``ACTION_JOINT_POS``).
        part: The body part, when the actuator names one.
        fill: The value every element carries before the first action.
    """
    return State(role, part=part, fill=fill, source="action")


ConcatPart: TypeAlias = "str | State | Constant"


@dataclass(frozen=True, init=False)
class Concat:
    """A numeric state input packed from several parts, in order.

    Attributes:
        parts: Role strings, :class:`State` or :class:`Constant` parts. At least
            one must carry a role.
        pad_to: Zero-pad the vector to this length, as the last step.
        dtype: NumPy dtype name of the resulting value.
        reshape: Optional target shape for the resulting value.
        container: Emit a NumPy array or a plain Python list.
        clip: Clamp the vector to ``(low, high)``, before ``pad_to``.
    """

    parts: tuple[ConcatPart, ...]
    pad_to: int | None = None
    dtype: str = "float32"
    reshape: tuple[int, ...] | None = None
    container: Literal["array", "list"] = "array"
    clip: tuple[float, float] | None = None

    def __init__(
        self,
        *parts: ConcatPart,
        pad_to: int | None = None,
        dtype: str = "float32",
        reshape: tuple[int, ...] | None = None,
        container: Literal["array", "list"] = "array",
        clip: tuple[float, float] | None = None,
    ) -> None:
        if not parts:
            raise ValueError("Concat needs at least one part")
        for part in parts:
            if not isinstance(part, (str, State, Constant)):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise TypeError(
                    f"Concat parts must be role strings, State leaves or Constant "
                    f"blocks; got {type(part).__name__!r}. Pass a role constant "
                    "(e.g. Concat(EEF_POS, GRIPPER_POS)) or wrap it in State(...)"
                )
        if all(isinstance(part, Constant) for part in parts):
            raise ValueError(
                "a state input of only constant parts reads nothing from the env; "
                "give it at least one roled part"
            )
        # Refused rather than dropped.
        for part in parts:
            if isinstance(part, State) and (
                part.pad_to is not None
                or part.dtype != "float32"
                or part.reshape is not None
                or part.container != "array"
                or part.clip is not None
            ):
                raise ValueError(
                    f"Concat part {part.role!r}: a State used as a part must keep "
                    "its container fields (pad_to, dtype, reshape, container, clip) "
                    "at their defaults; set them on the Concat instead"
                )
        object.__setattr__(self, "parts", tuple(parts))
        object.__setattr__(self, "pad_to", pad_to)
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "reshape", reshape)
        object.__setattr__(self, "container", container)
        object.__setattr__(self, "clip", clip)


@dataclass(frozen=True)
class Text:
    """A text input expected by a model.

    Attributes:
        role: Semantic role matched against env text features.
        container: Emit a plain string or a single-element list.
        fill: Used when the observation has no such text; ``None`` leaves the
            input out of the payload.
    """

    role: str
    container: Literal["str", "list"] = "str"
    fill: str | None = None


@dataclass(frozen=True)
class Custom:
    """A custom input computed by your own code; set exactly one of the two.

    The callable receives the raw observation as a mapping: the observation itself for
    a Dict env, or ``{"<obs>": leaf}`` for any other.

    Attributes:
        transform: An in-process callable. A spec with one cannot be published.
        entrypoint: A ``module:callable`` string, imported only by
            ``resolve(..., trust_entrypoints=True)``.
    """

    transform: ObsTransform | None = None
    entrypoint: str | None = None

    def __post_init__(self) -> None:
        if (self.transform is None) == (self.entrypoint is None):
            raise ValueError(
                "Custom: set exactly one of transform= (an in-process callable) "
                "or entrypoint= (a 'module:callable' string)"
            )


ModelLeaf: TypeAlias = Image | State | Concat | Text | Custom
InputNode: TypeAlias = "ModelLeaf | Mapping[str, InputNode] | tuple[InputNode, ...]"

__all__ = [
    "Concat",
    "ConcatPart",
    "Custom",
    "Image",
    "InputNode",
    "ModelLeaf",
    "ObsTransform",
    "Previous",
    "State",
    "Text",
]
