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

    Attributes:
        role: Semantic role used for matching, e.g. ``action/gripper``. ``None``
            makes the actuator *opaque*: it occupies ``dim`` dims of the action
            with the constant ``fill``, matched by no model output -- the
            action-side mirror of a role-less :class:`~rlmesh.adapters.Field`. Use
            it for dims the env requires but no model produces (e.g. a control-mode
            selector). An opaque actuator carries only ``dim`` and ``fill``.
        dim: Number of action dimensions occupied by this component.
        fill: Constant emitted for each dim of an opaque (role-less) actuator,
            and the fallback for an ``optional`` roled actuator. Defaults to
            ``0.0``; inert (must stay ``0.0``) on a roled, non-optional actuator.
        optional: On a roled actuator, make the role optional -- if no model
            output declares it, fill the actuator's ``dim`` dims with ``fill``
            instead of failing resolution (the action-side mirror of a model
            input's ``optional`` zero-fill). A model that does output the role
            drives it normally. Meaningless on a role-less actuator (already
            always filled).
        encoding: Rotation encoding when the component is a rotation.
        range: Optional ``(low, high)`` range of the component values.
        scale: Optional multiplier applied to the model value for this role:
            one float, or a sequence with one value per axis in this side's own
            ``labels`` order (serialized as ``axis_scale``).
        offset: Optional addend applied after ``scale`` (``value * scale +
            offset``), a float or a per-axis sequence like ``scale``: the stand
            pose a joint-position target is expressed around. Keyword-only.
        invert: Reverse the command, the common gripper-sign correction. On a
            continuous command it reflects the value within its range, ``low +
            high - value``: the env actuator's ``range`` (by default the action
            space's bounds), else the model's. That is negation on a range
            symmetric about zero, such as ``(-1, 1)``, and with no finite range.
            On a ``binary`` command it swaps the sides, as a sign change.
        threshold: Subtract this from the value, so a ``binary`` command
            switches where the corrected value crosses zero instead of at the
            range's middle. ``invert`` counts as a sign change here, so a
            threshold splits where it would on a range symmetric about zero.
            Requires ``binary``.
        binary: Whether the component encodes a binary decision. Resolved
            adapters snap it to ``+1`` (open) or ``-1`` (close), or to the high
            or low end of the env actuator's range when that range is not
            symmetric about zero. With no ``threshold`` on either side, the
            split is the middle of the range ``invert`` uses: zero on a range
            symmetric about zero or with no finite range, ``0.5`` on ``(0,
            1)``. A value exactly on a ``threshold`` opens; with no
            ``threshold``, a value exactly on the split is passed through
            unsnapped.
        clip: Clamp this actuator's mapped value to its declared ``range``. The
            per-component safety clamp the global ``Action.clip`` cannot give a
            mixed-range action: a global clip applies one bound to every dim, so
            it is wrong when dims have different ranges (e.g. delta-pos in
            ``[-1, 1]`` but rotation in ``[-pi/2, pi/2]``). ``clip=True`` requires
            ``range``.
        frame: Coordinate frame a Cartesian command's axes are expressed in.
            An absolute pose (``action/eef_*``) or a delta
            (``action/delta_eef_*``) may declare it. A tool-frame delta and a
            base-frame delta are different commands. When both sides declare a
            frame, resolve refuses a mismatch. Keyword-only, omitted from the
            wire when unset.
        reference: What a *delta* command is integrated against
            (``action/delta_eef_*``): an env declares what its Cartesian
            controller adds the delta to -- the measured pose (``"current"``) or
            the last commanded target (``"target"``) -- and a model declares what
            it was trained against. A disagreement is a hard resolve error, which
            is what stops an absolute-pose head from binding cleanly to a
            delta controller. ``reference`` says what a delta is added to;
            ``frame`` says which axes it is expressed in. Declare both unless
            the controller fixes the frame.
        part: The body part this actuator drives, when the role repeats across
            a body (``LEFT_ARM``, ``RIGHT_ARM``, or any identifier both sides
            agree on): an identity key the resolver matches on, never a value it
            checks. Keyword-only and omitted from the wire when unset; an opaque
            actuator may not carry one.
        labels: The axis names this actuator drives, ``dim`` of them in this
            side's own order. When a model names labels the env actuator must
            name the same set; the model's output is then reordered onto the
            env's axes by name. Keyword-only and omitted from the wire when
            unset; an opaque actuator may not carry them.
        polarity: Which way the gripper moves as this command rises
            (``action/gripper``): ``"open"`` or ``"close"``. On a model, the
            convention its raw output speaks; on an env, the one its simulator
            takes (after the env's own ``invert``/``scale``). When both sides
            declare one, the command must arrive the right way round through
            both sides' ``invert`` and ``scale``, or resolution is refused
            unless the model allows ``"flip_gripper"``, which then reverses the
            command as ``invert`` does. Keyword-only.
        unit: The SI size of one unit of this command: ``0.05`` for a delta
            controller whose ``1.0`` moves 5 cm, ``0.0174533`` for joints in
            degrees, ``1.0`` for metres or radians. A per-axis ``scale`` is not
            part of it. On a model, the unit of its raw output; on an env, the one
            its controller takes. When both declare one, a model unit must be
            the same step through the range map and both scales, or resolution
            is refused unless the model allows ``"convert_units"``. A robot is
            refused unless a model states it, and there a per-axis ``scale``
            of one size, such as ``[57.3, -57.3]``, is refused beside it: give
            the size once, as ``unit``, and the signs as ``scale``.
            Keyword-only.

    ``scale``, ``offset``, ``invert``, and ``threshold`` declare a side's actuator
    convention. They can be set on either side and compose as literal transforms
    applied after the declared formats (rotation, range) are bridged -- model-side
    first (the model's own output convention, in the model's own axis order),
    then the reorder by labels, then env-side -- each in the order scale, offset,
    invert, threshold, then ``binary``. So an env declares its quirk once for every
    model to inherit, and a model whose output differs from a shared env it cannot
    edit declares the bridge on its own actuator (e.g. a gripper-sign flip as
    ``invert=True``). ``clip`` is the exception: it stays env-side only, clamping to
    the env actuator's ``range``.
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

    Actuators are passed positionally, mirroring the observation-side
    :class:`~rlmesh.adapters.Split`::

        Action(Actuator(DELTA_POS, 3), Actuator(GRIPPER, 1))

    Attributes:
        components: Action actuators in vector order.
        clip: Optional ``(low, high)`` clip applied to the final vector.

    The replan cadence is the run's (``Clock.stepped(replan_every=...)``), and a
    chunked policy implements ``predict_chunk``.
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
