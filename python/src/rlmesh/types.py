"""Public structural protocols and shared value aliases."""

from __future__ import annotations

from collections.abc import Mapping
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
    SupportsFloat,
    TypeAlias,
    TypedDict,
    TypeVar,
    Union,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from typing_extensions import TypeVar as _DefaultTypeVar

    from ._models._adapter_mode import (
        _NoAdapter,  # pyright: ignore[reportPrivateUsage]
    )
    from ._models._view import View as _View
    from ._rlmesh import Tensor as _Tensor
    from .adapters import ModelSpec as _ModelSpec
    from .spaces import Space as _Space
    from .specs import EnvContract as _EnvContract

PrimitiveValue: TypeAlias = None | bool | int | float | str | bytes
Value: TypeAlias = Union[
    PrimitiveValue,
    "_Tensor",
    list["Value"],
    tuple["Value", ...],
    dict[str, "Value"],
]
Metadata: TypeAlias = Mapping[str, object]
"""SDK-validated metadata mapping (e.g. adapter tags, describe envelopes).

Values are typed ``object`` on purpose: the SDK owns this surface and validates
it, so consumers narrow explicitly instead of trusting an ``Any``. Contrast
:data:`InfoDict`, the user-owned grab-bag."""

InfoDict: TypeAlias = dict[str, Any]
"""User-owned diagnostic grab-bag returned by env ``reset``/``step`` (the
gymnasium ``info`` norm).

Values are typed ``Any`` on purpose: the env author owns what goes in, the SDK
never validates it, so strict-mode consumers can write ``info["distance"] < 0.05``
without a cast. Contrast :data:`Metadata`, which the SDK validates and therefore
types as ``object``."""


class PredictContext(TypedDict):
    """What a predict corner is told about the episode it is predicting for.

    Delivered as a trailing ``context`` argument, and only to a corner whose
    signature declares one -- so it is additive. A model that interleaves
    episodes keys everything it remembers by ``episode_id``; ``state`` is the
    slot to keep it in, so it does not need its own bookkeeping.

    Attributes:
        episode_id: The runtime-minted id of this episode (UUIDv7, never
            repeats). ``""`` for an anonymous lane with no identity.
        episode_seed: The seed this episode was reset with, or ``None`` when it
            was not explicitly seeded.
        predict_index: How many times this episode has been predicted for
            already -- 0 on its first predict. The re-plan ordinal, not the env
            step count (a chunked model re-plans once per chunk).
        predict_seed: A reproducible per-predict seed mixed from
            ``episode_seed`` and ``predict_index``; ``None`` when the episode
            carries no seed. Seed a stochastic head with this rather than once
            per episode: interleaved episodes advance the same global
            generators, so seeding once cannot reproduce.
        state: A dict that lives as long as the episode does, for whatever the
            model wants to carry across its predicts. Dropped when the episode
            ends.
        observation_space: The observation space of the env this episode runs
            in, as its ``observation_space`` reads in the model's framework.
            ``None`` when no env is known (a direct ``predict`` call).
        action_space: That env's action space, likewise: what a model with
            ``spec = NO_ADAPTER`` answers in, since no adapter converts its
            actions.
    """

    episode_id: str
    episode_seed: int | None
    predict_index: int
    predict_seed: int | None
    state: dict[str, Any]
    observation_space: _Space[Any] | None
    action_space: _Space[Any] | None


BatchPredictContext: TypeAlias = list[PredictContext]
"""One :class:`PredictContext` per row of a batched corner's batch, in row order.

The batched corners (``predict_batch`` / ``predict_chunk_batch``) run one forward
over lanes that may belong to independent episodes, so identity is per row --
never one context for the call.
"""

ObsT = TypeVar("ObsT")
ActT = TypeVar("ActT")
SpaceT = TypeVar("SpaceT", covariant=True)
EnvObsT = TypeVar("EnvObsT", covariant=True)
EnvActT = TypeVar("EnvActT")

if TYPE_CHECKING:
    BatchActionT = _DefaultTypeVar("BatchActionT", contravariant=True, default=Any)
    VectorObsT = _DefaultTypeVar("VectorObsT", covariant=True, default=Any)
    VectorActT = _DefaultTypeVar("VectorActT", covariant=True, default=Any)
    BatchObsT = _DefaultTypeVar("BatchObsT", covariant=True, default=Any)
    BatchArrayT = _DefaultTypeVar("BatchArrayT", covariant=True, default=Any)
else:
    BatchActionT = TypeVar("BatchActionT", contravariant=True)
    VectorObsT = TypeVar("VectorObsT", covariant=True)
    VectorActT = TypeVar("VectorActT", covariant=True)
    BatchObsT = TypeVar("BatchObsT", covariant=True)
    BatchArrayT = TypeVar("BatchArrayT", covariant=True)


class HasAddress(Protocol):
    """Anything exposing a dialable endpoint ``address`` (e.g. a server handle)."""

    @property
    def address(self) -> str:
        """The dialable endpoint address."""
        ...


class HasEnvContract(Protocol):
    """An env client exposing a published ``env_contract`` (e.g. a served-env handle)."""

    @property
    def env_contract(self) -> _EnvContract:
        """The env's published :class:`~rlmesh.specs.EnvContract`."""
        ...


class SupportsResetStep(Protocol):
    """A live env object: anything with ``reset`` and ``step`` callables."""

    @property
    def reset(self) -> Callable[..., Any]:
        """The env's reset callable."""
        ...

    @property
    def step(self) -> Callable[..., Any]:
        """The env's step callable."""
        ...


class SupportsMake(Protocol):
    """An env factory: anything with a ``make`` callable (e.g. :class:`~rlmesh.EnvFactory`)."""

    @property
    def make(self) -> Callable[..., Any]:
        """The factory's make callable."""
        ...


LocalEnvTarget: TypeAlias = Union[
    "SupportsResetStep", "SupportsMake", "HasAddress", str
]
"""What the local drive paths (``run()``/``Model.run``/``Model.bind``) accept as an
env: a live env object, an :class:`~rlmesh.EnvFactory`, an object exposing an
``address``, or an address string to dial. Matched structurally, exactly like the
runtime's own checks. A contract-only handle (``env_contract`` without
``reset``/``step``) cannot be stepped locally, so it is deliberately absent."""

EnvTarget: TypeAlias = Union["LocalEnvTarget", "HasEnvContract"]
"""What a served model (:class:`~rlmesh.SandboxModel`) accepts as an env: everything in
:data:`LocalEnvTarget`, plus an env client exposing a published ``env_contract``
(the contract is sent to the served model at bind)."""

SpecArg: TypeAlias = Union["_ModelSpec", "_NoAdapter", None]
"""A model's adapter spec argument: a :class:`~rlmesh.adapters.ModelSpec`,
:data:`rlmesh.NO_ADAPTER` to opt out on a tagged env, or ``None``."""

ViewArg: TypeAlias = Union["_View", str, bool, None]
"""The ``view=`` argument: a :class:`~rlmesh.View`, a shorthand string such as
``"terminal"`` or ``"http:9000"``, ``True`` for the default viewer, or ``None``."""


class SpaceLike(Protocol[SpaceT]):
    """Structural protocol for RLMesh-compatible spaces."""

    def sample(self) -> SpaceT:
        """Return one valid sample from the space."""
        ...

    def contains(self, value: Any, /) -> bool:
        """Return whether ``value`` belongs to the space."""
        ...

    def seed(self, seed: int | None = None) -> int | list[int] | dict[str, int] | None:
        """Seed the space sampler."""
        ...


class EnvLike(Protocol[EnvObsT, EnvActT]):
    """Structural protocol for a single environment."""

    @property
    def observation_space(self) -> SpaceLike[EnvObsT]:
        """Space describing reset and step observations."""
        ...

    @property
    def action_space(self) -> SpaceLike[EnvActT]:
        """Space describing accepted actions."""
        ...

    def reset(
        self,
        *,
        seed: int | None = None,
        options: InfoDict | None = None,
    ) -> tuple[EnvObsT, InfoDict]:
        """Reset the environment and return the initial observation."""
        ...

    def step(
        self,
        action: EnvActT,
    ) -> tuple[EnvObsT, SupportsFloat, bool, bool, InfoDict]:
        """Apply one action and return the Gymnasium-style step tuple."""
        ...

    def close(self) -> None:
        """Release environment resources."""
        ...


if TYPE_CHECKING:

    class VectorEnvLike(
        Protocol[BatchActionT, VectorObsT, VectorActT, BatchObsT, BatchArrayT]
    ):
        """Structural protocol for vectorized environments."""

        @property
        def num_envs(self) -> int:
            """Number of environment instances in the vector."""
            ...

        @property
        def single_observation_space(self) -> SpaceLike[VectorObsT]:
            """Observation space for one environment in the vector."""
            ...

        @property
        def single_action_space(self) -> SpaceLike[VectorActT]:
            """Action space for one environment in the vector."""
            ...

        def reset(
            self,
            *,
            seed: int | None = None,
            options: InfoDict | None = None,
        ) -> tuple[BatchObsT, InfoDict]:
            """Reset all environments and return batched observations."""
            ...

        def step(
            self,
            actions: BatchActionT,
        ) -> tuple[BatchObsT, BatchArrayT, BatchArrayT, BatchArrayT, InfoDict]:
            """Apply a batch of actions and return batched step values."""
            ...

        def close(self) -> None:
            """Release vector environment resources."""
            ...

else:

    class VectorEnvLike(Protocol[BatchActionT, VectorObsT, VectorActT]):
        """Structural protocol for vectorized environments."""

        @property
        def num_envs(self) -> int:
            """Number of environment instances in the vector."""
            ...

        @property
        def single_observation_space(self) -> SpaceLike[VectorObsT]:
            """Observation space for one environment in the vector."""
            ...

        @property
        def single_action_space(self) -> SpaceLike[VectorActT]:
            """Action space for one environment in the vector."""
            ...

        def reset(
            self,
            *,
            seed: int | None = None,
            options: InfoDict | None = None,
        ) -> tuple[object, InfoDict]:
            """Reset all environments and return batched observations."""
            ...

        def step(
            self,
            actions: BatchActionT,
        ) -> tuple[object, object, object, object, InfoDict]:
            """Apply a batch of actions and return batched step values."""
            ...

        def close(self) -> None:
            """Release vector environment resources."""
            ...


# What a robot's and a host's calls return: plain dicts at run time, durations in
# milliseconds unless a key says otherwise.


class ChunkTiming(TypedDict):
    """How one commanded part's chunks arrived at its edge."""

    #: Chunks received, whatever became of them.
    received: int
    #: Chunks the edge accepted.
    accepted: int
    #: Gaps in their seqs under one lease.
    lost: int
    #: Accepted chunks by lateness on arrival against their first slot, in
    #: buckets of ``[0, 1)``, ``[1, 2)``, ``[2, 4)`` ... ``[64, inf)`` ms.
    late_ms: list[int]
    late_max_ms: float
    #: The longest time between two accepted chunks.
    gap_max_ms: float


class DatagramEnd(TypedDict):
    """One end of a board's datagram path."""

    active: bool
    sent: int
    received: int
    lost: int
    reordered: int
    #: Datagrams that did not open (wrong key, replayed, damaged).
    unopened: int
    #: Moves back to TCP.
    fallbacks: int


class PathTime(TypedDict):
    """A board's seconds on each path since it attached, and the host's moves between them."""

    udp_s: float
    tcp_s: float
    fallbacks: int
    returns: int


class DatagramRelay(TypedDict):
    """How long the host took to relay a board's chunks, subscriber to socket."""

    #: Counts in buckets of ``[0, 1)``, ``[1, 2)``, ... ``[64, inf)`` ms.
    ms: list[int]
    max_ms: float


class HostLink(TypedDict):
    """One participant's link as the hosting process measured it (:meth:`Host.health`)."""

    participant: str
    heartbeats: int
    rtt_ms: float | None
    last_heartbeat_ms: float | None
    #: The path a robot's realtime parts take: ``"tcp"`` or ``"udp"``.
    data_path: str
    chunks_accepted: int
    #: Per commanded part, by ``robot:path``.
    chunk_timing: dict[str, ChunkTiming]
    datagram_board: DatagramEnd | None
    datagram_host: DatagramEnd | None
    path_time: PathTime | None
    datagram_relay: DatagramRelay | None


class ClockRefusal(TypedDict):
    """A part refusing chunks while a clock's error is above its bound."""

    #: ``robot:path``.
    part: str
    #: Whose clock.
    participant: str
    error_ms: float
    bound_ms: float


class Published(TypedDict):
    """Samples of one part a participant publishes."""

    published: int
    coalesced: int


class LinkRun(TypedDict):
    """A model run's counters, from its latest report to the host."""

    starts: int
    completions: int
    #: Skipped starts, by reason.
    skipped: dict[str, int]
    chunks_sent: int
    #: The inference in flight's age (``None``: none).
    pending_ms: float | None
    latency_p50_ms: float | None
    latency_p99_ms: float | None
    drifting: bool


class Link(TypedDict):
    """One participant's link, as the host measures it and publishes it."""

    heartbeats: int
    #: The latest heartbeat round trip (``None`` before one).
    rtt_ms: float | None
    jitter_ms: float
    heartbeat_gap_max_ms: float
    last_heartbeat_age_ms: float
    #: Its clock mapping, host minus participant, and the mapping's error
    #: bound (``None`` until mapped).
    offset_ms: float | None
    offset_error_ms: float | None
    #: What it reports of itself: ``ok``, ``degraded``, ``unhealthy`` or
    #: ``unknown``.
    health: str
    #: A robot's newest chunk seq accepted and applied (0 for none).
    last_chunk_accepted: int
    last_chunk_applied: int
    queue_depth: int
    #: Chunks refused since it attached, and by reason.
    rejected: int
    rejected_by: dict[str, int]
    clock_refused: list[ClockRefusal]
    #: Per part it publishes, ``robot:path``.
    published: dict[str, Published]
    #: A model run's counters, else ``None``.
    run: LinkRun | None
    #: The newest seq it received per part it reads.
    last_seq_seen: dict[str, int]


class Health(TypedDict):
    """The session's live link health, as the host last published it."""

    epoch: int
    #: The host's clock when it published.
    host_ns: int
    #: Each attached participant's link, by its name.
    links: dict[str, Link]


class Held(TypedDict):
    """A robot held until re-armed by name."""

    robot: str
    reason: str
    detail: str
    #: Since when, session time.
    at_ns: int
    message: str


class EdgeClockRefusal(TypedDict):
    """An edge refusing a participant's chunks for its clock's error."""

    part: str
    participant: str
    error_ms: float
    bound_ms: float
    message: str


class EdgeStats(TypedDict):
    """The counters of the edge serving one commanded part (:meth:`Part.edge_stats`)."""

    accepted: int
    rejected: int
    #: Refusals by reason (only the reasons seen).
    rejected_by: dict[str, int]
    clock_refused: EdgeClockRefusal | None
    clamped: int
    handovers: int
    safe_reports: int
    #: Per mode (``driving``, ``hold``, ``safe``, ...), ``(ticks, entries)``.
    modes: dict[str, tuple[int, int]]
    received: int
    lost: int
    late_ms: list[int]
    late_max_ms: float
    gap_max_ms: float


__all__ = [
    "BatchPredictContext",
    "EdgeStats",
    "EnvLike",
    "EnvTarget",
    "HasAddress",
    "HasEnvContract",
    "Health",
    "Held",
    "HostLink",
    "InfoDict",
    "LocalEnvTarget",
    "Metadata",
    "PredictContext",
    "PrimitiveValue",
    "SpaceLike",
    "SpecArg",
    "SupportsMake",
    "SupportsResetStep",
    "Value",
    "VectorEnvLike",
    "ViewArg",
]
