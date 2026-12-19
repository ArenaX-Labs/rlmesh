"""What a controller start sees: its observation and metadata, and the completed step."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any, Generic, cast

from .._rlmesh import V2Observation
from .._value_conversion import ValueBridge, identity_bridge
from ._convert import ArrayT


class Meta:
    """A snapshot's metadata (``obs.meta``): ages, staleness and provenance."""

    __slots__ = (
        "ages_ns",
        "based_on",
        "blank",
        "padded",
        "seqs",
        "skew_ns",
        "stale",
        "time_ns",
    )

    def __init__(self, native: V2Observation) -> None:
        #: Each input's conservative age at the snapshot, by entry name
        #: (``None``: blank).
        self.ages_ns: dict[str, int | None] = native.ages
        #: Each input's seq range delivered, ``(seq_first, seq_last)``, by
        #: entry name (``None``: blank). Entry names hold across a rebind;
        #: stream ids do not.
        self.seqs: dict[str, tuple[int, int] | None] = native.seqs
        #: Inputs delivered stale under ``allow: hold``.
        self.stale: frozenset[str] = frozenset(native.stale)
        #: Window slots padded by ``allow: warmup``, by entry.
        self.padded: dict[str, int] = native.padded
        #: Inputs bound to a constant (``allow: blank``).
        self.blank: frozenset[str] = frozenset(native.blank)
        #: The newest capture minus the oldest, across inputs.
        self.skew_ns: int = native.skew_ns
        #: Per stream, ``(stream id, seq_first, seq_last)``: the chunk's
        #: ``based_on``, by the ids of the binding in force (:attr:`Controller.binding`).
        self.based_on: list[tuple[int, int, int]] = native.based_on
        #: The session time the snapshot was taken at.
        self.time_ns: int = native.time_ns


class Observation(Mapping[str, Any]):
    """What ``predict`` receives: each input by entry name, plus ``meta``.

    An input is a read-only ``rlmesh.Tensor``. Import ``realtime`` from
    ``rlmesh.numpy``, ``rlmesh.torch`` or ``rlmesh.jax`` to get that
    library's arrays instead. Arrays share the runtime's buffers and stay
    valid while the observation lives. A text input is a ``str``. Several
    fields that do not concatenate into one array arrive as a dict.
    """

    __slots__ = ("_native", "_values", "meta")

    def __init__(
        self, native: V2Observation, bridge: ValueBridge = identity_bridge
    ) -> None:
        self._native = native
        self._values: dict[str, Any] = {
            entry: bridge.decode(value) for entry, value in native.values.items()
        }
        self.meta: Meta = Meta(native)

    def __getitem__(self, entry: str) -> Any:
        return self._values[entry]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def age_ms(self, name: str) -> float | None:
        """How old input ``name`` was at the snapshot, in ms; ``None`` for a blank input.

        The conservative age :attr:`Meta.ages_ns` holds, in milliseconds. On
        a lockstep robot it is session time: the steps since the robot last
        published it, one action period each.
        Raises ``KeyError`` for a name the controller has no input for.
        """
        ages = self.meta.ages_ns
        if name not in ages:
            raise KeyError(
                f"no input {name!r} (the inputs: {', '.join(ages) or 'none'})"
            )
        age = ages[name]
        return None if age is None else age / 1e6

    def __repr__(self) -> str:
        return f"Observation({', '.join(self._values)})"


class Step(Generic[ArrayT]):
    """A completed start, as ``on_step`` receives it (:meth:`Controller.run`)."""

    __slots__ = ("actions", "parts", "seqs", "shadow", "time_ns")

    def __init__(
        self, native: Mapping[str, Any], bridge: ValueBridge = identity_bridge
    ) -> None:
        #: A shadow start: its actions were checked and not sent.
        self.shadow: bool = native["shadow"]
        #: The session time of the start's snapshot.
        self.time_ns: int = native["time_ns"]
        #: Each action entry's chunk as the part's edge receives it: one
        #: ``[chunk, ...]`` array per command field (``None``: a dropped entry).
        self.actions: dict[str, dict[str, ArrayT] | None] = {
            entry: None
            if value is None
            else cast("dict[str, ArrayT]", bridge.decode(value))
            for entry, value in native["actions"].items()
        }
        #: The part each action entry commands, ``robot:path`` (``None``: dropped).
        self.parts: dict[str, str | None] = native["parts"]
        #: Each entry's chunk seq when it was sent (``None``: not sent).
        self.seqs: dict[str, int | None] = native["seqs"]

    def __repr__(self) -> str:
        kind = "shadow" if self.shadow else "sent"
        return f"Step({kind}, {', '.join(self.actions)})"
