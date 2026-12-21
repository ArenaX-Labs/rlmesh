"""Shared remote-client base for single- and vector-environment clients."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Generic, Literal, TypeVar, cast

from .._upgrade import refuse_v1_address
from .._value_conversion import ValueBridge
from ..spaces import Space, space_from_spec
from ..specs import EnvContract, SpaceSpec
from ..types import Metadata
from . import _gym
from ._endpoint import normalize_connect_address, redact_address
from ._metadata import EMPTY_METADATA

_GYM_SPEC_KEY = "rlmesh.gym.spec"
_UNASSIGNED: Any = object()

ValueT = TypeVar("ValueT")
ActionT = TypeVar("ActionT")


class RemoteClientBase(Generic[ValueT, ActionT]):
    """Connection, handshake, and lifecycle shared by remote env clients.

    Backend modules such as ``rlmesh.numpy`` and ``rlmesh.torch`` configure the
    value bridge on the concrete subclass. User code should instantiate those
    concrete backends, never this base.
    """

    _bridge: ClassVar[ValueBridge]
    #: Whether this client is a Gymnasium env.
    _gym: ClassVar[bool] = False
    _address: str
    _client: Any
    _assigned_spec: Any = _UNASSIGNED

    def __init__(
        self,
        address: str | None = None,
        *,
        connect_timeout_seconds: float | None = None,
        request_timeout_seconds: float | None = None,
        suites: Sequence[str] | None = None,
        post_quantum_integrity: bool | None = None,
    ) -> None:
        self._initialize(
            address,
            connect_timeout_seconds=connect_timeout_seconds,
            request_timeout_seconds=request_timeout_seconds,
            suites=suites,
            post_quantum_integrity=post_quantum_integrity,
        )

    def _initialize(
        self,
        address: str | None = None,
        *,
        connect_timeout_seconds: float | None,
        request_timeout_seconds: float | None = None,
        suites: Sequence[str] | None = None,
        post_quantum_integrity: bool | None = None,
    ) -> None:
        self._bridge.ensure_available()
        normalized_address = normalize_connect_address(
            address,
        )
        refuse_v1_address(type(self).__name__, normalized_address)
        # Only what a caller set reaches the client, so a client built without them still fits.
        pair: dict[str, Any] = {}
        if suites is not None:
            pair["suites"] = suites
        if post_quantum_integrity is not None:
            pair["post_quantum_integrity"] = post_quantum_integrity
        self._client = self._make_client(
            normalized_address,
            connect_timeout_seconds,
            request_timeout_seconds,
            **pair,
        )
        self._address = self._client.address()
        self._env_contract: EnvContract = self._client.handshake()
        self._env_id: str = self._client.env_id()
        self._drives_view: bool = self._client.drives_view()

    def _make_client(
        self,
        address: str,
        connect_timeout_seconds: float | None,
        request_timeout_seconds: float | None,
        suites: Sequence[str] | None = None,
        post_quantum_integrity: bool | None = None,
    ) -> Any:
        raise NotImplementedError

    def _adapt_metadata(self, metadata: Mapping[str, object]) -> Metadata:
        return metadata

    @property
    def address(self) -> str:
        """Endpoint address this client is connected to."""
        return self._address

    def __repr__(self) -> str:
        # The address may carry the session's key; the repr omits it.
        address = getattr(self, "_address", None)
        shown = "<unconnected>" if address is None else redact_address(address)
        return f"{type(self).__name__}(address={shown!r})"

    @property
    def env_id(self) -> str:
        """This connection's container id (UUIDv7).

        A stable correlation identity, distinct from the human env name
        (`env_contract.id`).
        """
        return self._env_id

    @property
    def env_contract(self) -> EnvContract:
        """Environment contract returned by the endpoint handshake."""
        return self._env_contract

    @property
    def render_mode(self) -> str | None:
        """Configured render mode reported by the endpoint."""
        return self._env_contract.render_mode

    @property
    def metadata(self) -> Metadata:
        """Endpoint metadata reported by the environment contract."""
        metadata = self._env_contract.metadata
        if metadata is None:
            return self._adapt_metadata(EMPTY_METADATA)
        metadata = {k: v for k, v in metadata.items() if k != _GYM_SPEC_KEY}
        return self._adapt_metadata(cast("Mapping[str, object]", metadata))

    @property
    def spec(self) -> Any:
        """The served Gymnasium env's ``EnvSpec``, or the one assigned to this client.

        ``gymnasium.make`` assigns the spec it was called with, so an env id
        registered with a remote env as its entry point reports that id.
        ``None`` when the env has no spec or Gymnasium is not installed.
        """
        if self._assigned_spec is not _UNASSIGNED:
            return self._assigned_spec
        text = (self._env_contract.metadata or {}).get(_GYM_SPEC_KEY)
        if not isinstance(text, str):
            return None
        try:
            from gymnasium.envs.registration import EnvSpec
        except ImportError:
            return None
        return EnvSpec.from_json(text)

    @spec.setter
    def spec(self, value: Any) -> None:
        self._assigned_spec = value

    @property
    def observation_space_spec(self) -> SpaceSpec:
        """Native observation space spec reported by the endpoint."""
        return self._space_spec("observation")

    @property
    def action_space_spec(self) -> SpaceSpec:
        """Native action space spec reported by the endpoint."""
        return self._space_spec("action")

    def render(self, *, env_index: int = 0) -> ValueT | None:
        """Render a frame from the remote environment.

        Args:
            env_index: Environment index to render. Single environments use ``0``.
                A vector environment that renders one frame for all its
                sub-environments gives it for ``0`` and raises ``ValueError``
                for any other.

        Returns:
            A decoded render frame, or ``None`` when the environment has no frame.
        """
        return cast(
            "ValueT | None",
            self._bridge.decode(self._client.render(env_index=env_index)),
        )

    def close(self) -> None:
        """Detach this client from the remote endpoint."""
        self._client.close()

    def _space_spec(self, kind: Literal["observation", "action"]) -> SpaceSpec:
        return (
            self._env_contract.observation_space
            if kind == "observation"
            else self._env_contract.action_space
        )

    @property
    def _gym_active(self) -> bool:
        return type(self)._gym and _gym.gym is not None

    @property
    def _gym_values(self) -> bool:
        return self._gym_active and getattr(self._bridge, "name", None) == "numpy"

    def _load_observation_space(self) -> Space[ValueT]:
        spec = self._space_spec("observation")
        if self._gym_active:
            return cast("Space[ValueT]", _gym.gym_space(spec))
        return cast("Space[ValueT]", space_from_spec(spec, bridge=self._bridge))

    def _load_action_space(self) -> Space[ActionT]:
        spec = self._space_spec("action")
        if self._gym_active:
            return cast("Space[ActionT]", _gym.gym_space(spec))
        return cast("Space[ActionT]", space_from_spec(spec, bridge=self._bridge))
