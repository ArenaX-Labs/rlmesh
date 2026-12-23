"""Action layout dataclasses shared by env and model declarations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import cast

from ._codec import axis_or_scalar, check_labels, check_polarity, check_unit
from .custom_encoding import CustomEncoding
from .vocabularies import Frame, Polarity, Reference, RotationEncoding


@dataclass(frozen=True)
class Actuator:
    """One contiguous slice of an action vector.

    A side's corrections are applied after rotation and range are bridged: first the
    model's, in the model's own axis order, then the reorder by labels, then the
    env's. Each goes in the order scale, offset, invert, threshold, and then
    ``binary``. So an env declares its quirk once for every model, and a model
    declares the bridge to an env it cannot edit.

    Attributes:
        role: Semantic role used for matching, e.g. ``action/gripper``. ``None``
            makes the actuator *opaque*: ``dim`` copies of ``fill`` that no model
            output drives, such as a control-mode selector.
        dim: Number of action dimensions occupied by this component.
        fill: What an opaque actuator emits, or an ``optional`` one the model
            does not output.
        optional: Fill the actuator when no model output declares its role,
            instead of failing resolution.
        encoding: Rotation encoding when the component is a rotation.
        range: Optional ``(low, high)`` range of the component values.
        scale: Multiplier: one float, or one per axis in this side's own
            ``labels`` order.
        offset: Addend applied after ``scale``, in the same two forms: the stand
            pose a joint target is relative to.
        invert: Reverse the command: ``low + high - value`` within the env's
            ``range``, else the model's, which is negation on a symmetric range
            and with none. On a ``binary`` command it swaps the sides, as a sign
            change.
        threshold: The corrected value a ``binary`` command switches at, instead
            of the range's middle. ``invert`` counts as a sign change here.
        binary: Snap the command to ``+1`` (open) or ``-1`` (close), or to the
            ends of an env range that is not symmetric about zero. A value
            exactly on a ``threshold`` opens; exactly on the split without one,
            it passes through unsnapped.
        clip: Clamp to this actuator's ``range``, on the env side only. The
            global ``Action.clip`` cannot do this for actuators of different
            ranges.
        frame: Coordinate frame the command's axes are expressed in. When both
            sides declare one they must agree.
        reference: What a *delta* command is added to: the measured pose
            (``"current"``) or the last commanded target (``"target"``). When
            both sides declare one they must agree.
        part: The body part this actuator drives, when the role repeats on a
            body: any name both sides spell the same.
        labels: The axis names, ``dim`` of them in this side's own order. The
            model's output is reordered onto the env's axes by name, and both
            sides must name the same set.
        polarity: Which way the gripper moves as this command rises, ``"open"``
            or ``"close"``, before the model's own corrections and after the
            env's. When the two disagree, resolution is refused unless the model
            allows ``"flip_gripper"``.
        unit: The SI size of one unit of this command, on the env's or robot's
            side of this side's own ``scale`` and ``offset``: of what they give.
            ``1.0`` for metres or radians, ``0.0174533`` for degrees, ``0.05``
            for a delta controller whose ``1.0`` moves 5 cm. A policy of
            ``0.25 * action + stand`` radians is ``scale=0.25, offset=stand,
            unit=1.0``. When the two sides differ, resolution is refused unless
            the model allows ``"convert_units"``, and also when ``scale``
            already is that conversion. A robot is refused unless a model
            states it.
    """

    role: str | None = None
    dim: int = 0
    encoding: RotationEncoding | CustomEncoding | None = None
    range: tuple[float, float] | None = None
    binary: bool = False
    scale: float | Sequence[float] | None = None
    invert: bool = False
    threshold: float | None = None
    clip: bool = False
    fill: float = 0.0
    optional: bool = False
    frame: Frame | None = field(default=None, kw_only=True)
    reference: Reference | None = field(default=None, kw_only=True)
    part: str | None = field(default=None, kw_only=True)
    offset: float | Sequence[float] | None = field(default=None, kw_only=True)
    labels: Sequence[str] | None = field(default=None, kw_only=True)
    polarity: Polarity | None = field(default=None, kw_only=True)
    unit: float | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.dim < 1:
            raise ValueError(
                f"Actuator {self.role!r}: dim must be >= 1, got {self.dim}"
            )
        check_polarity("Actuator", self.role, self.polarity)
        object.__setattr__(self, "unit", check_unit("Actuator", self.role, self.unit))
        fill = cast("object", self.fill)
        if isinstance(fill, bool) or not isinstance(fill, (int, float)):
            raise ValueError(
                f"Actuator {self.role!r}: fill must be a single number, got {fill!r}"
            )
        for name in ("scale", "offset"):
            object.__setattr__(
                self,
                name,
                axis_or_scalar("Actuator", self.role, name, getattr(self, name)),
            )
        object.__setattr__(
            self, "labels", check_labels("Actuator", self.role, self.labels)
        )
        if self.role is None:
            if (
                self.encoding is not None
                or self.range is not None
                or self.binary
                or self.scale is not None
                or self.offset is not None
                or self.invert
                or self.threshold is not None
                or self.clip
                or self.optional
                or self.frame is not None
                or self.reference is not None
                or self.part is not None
                or self.labels is not None
                or self.polarity is not None
                or self.unit is not None
            ):
                raise ValueError(
                    "a role-less (opaque) Actuator carries only dim and fill; "
                    "drop encoding/range/scale/offset/invert/threshold/binary/clip/"
                    "optional/frame/reference/part/labels/polarity/unit"
                )
            return
        if self.labels is not None and len(self.labels) != self.dim:
            raise ValueError(
                f"Actuator {self.role!r}: dim {self.dim} disagrees with the "
                f"{len(self.labels)} labels; one label per axis"
            )
        if self.fill != 0.0 and not self.optional:
            raise ValueError(
                f"Actuator {self.role!r}: fill applies only to a role-less (opaque) "
                "or optional actuator; a roled, non-optional actuator takes its "
                "values from the model"
            )
        if self.clip and self.range is None:
            raise ValueError(
                f"Actuator {self.role!r}: clip=True clamps to range, so range "
                "must be set"
            )
        if (
            isinstance(self.encoding, CustomEncoding)
            and self.dim != self.encoding.width
        ):
            raise ValueError(
                f"Actuator {self.role!r} with a CustomEncoding on base "
                f"{self.encoding.base!r} must keep its width: dim must be "
                f"{self.encoding.width}, got {self.dim}"
            )


@dataclass(frozen=True, init=False)
class Action:
    """Ordered action actuators plus optional clipping bounds.

    They are passed positionally::

        Action(Actuator(ACTION_DELTA_POS, 3), Actuator(ACTION_GRIPPER, 1))

    Attributes:
        components: Action actuators in vector order.
        clip: Optional ``(low, high)`` clip applied to the final vector.
    """

    components: tuple[Actuator, ...]
    clip: tuple[float, float] | None = None

    def __init__(
        self,
        *components: Actuator,
        clip: tuple[float, float] | None = None,
    ) -> None:
        if not components:
            raise ValueError("Action needs at least one actuator")
        object.__setattr__(self, "components", tuple(components))
        object.__setattr__(self, "clip", clip)

    @property
    def dim(self) -> int:
        """Total action vector length."""
        return sum(component.dim for component in self.components)


__all__ = ["Action", "Actuator"]
