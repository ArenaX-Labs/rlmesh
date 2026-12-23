from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, ClassVar, Generic, Literal, TypeVar, cast

from .._value_conversion import ValueBridge
from ..spaces import Space, space_from_spec, to_gymnasium_space
from ..specs import EnvContract, SpaceSpec
from ..types import Metadata
from . import _gym
from ._endpoint import check_address, normalize_connect_address, redact_address

_GYM_SPEC_KEY = "rlmesh.gym.spec"
_UNASSIGNED: Any = object()

ValueT = TypeVar("ValueT")
ActionT = TypeVar("ActionT")


class RemoteClientBase(Generic[ValueT, ActionT]):
    _bridge: ClassVar[ValueBridge]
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
    ) -> None:
        self._initialize(
            address,
            connect_timeout_seconds=connect_timeout_seconds,
            request_timeout_seconds=request_timeout_seconds,
        )

    def _initialize(
        self,
        address: str | None = None,
        *,
        connect_timeout_seconds: float | None,
        request_timeout_seconds: float | None = None,
    ) -> None:
        self._bridge.ensure_available()
        normalized_address = normalize_connect_address(
            address,
        )
        check_address(type(self).__name__, normalized_address)
        self._client = self._make_client(
            normalized_address,
            connect_timeout_seconds,
            request_timeout_seconds,
        )
        self._address = self._client.address()
        self._env_contract: EnvContract = self._client.handshake()
        self._env_id: str = self._client.env_id()

    def _make_client(
        self,
        address: str,
        connect_timeout_seconds: float | None,
        request_timeout_seconds: float | None,
    ) -> Any:
        raise NotImplementedError

    def _adapt_metadata(self, metadata: Mapping[str, object]) -> Metadata:
        return metadata

    @property
    def address(self) -> str:
        """Endpoint address this client is connected to."""
        return self._address

    def __repr__(self) -> str:
        address = getattr(self, "_address", None)
        shown = "<unconnected>" if address is None else redact_address(address)
        return f"{type(self).__name__}(address={shown!r})"

    @property
    def env_id(self) -> str:
        """The id of this connection (UUIDv7), not the env's name (``env_contract.id``)."""
        return self._env_id

    @property
    def env_contract(self) -> EnvContract:
        """What the env declared when this client connected."""
        return self._env_contract

    @property
    def render_mode(self) -> str | None:
        """The env's render mode."""
        return self._env_contract.render_mode

    @property
    def metadata(self) -> Metadata:
        """The env's metadata."""
        metadata = self._env_contract.metadata
        if metadata is None:
            return self._adapt_metadata(MappingProxyType({}))
        metadata = {k: v for k, v in metadata.items() if k != _GYM_SPEC_KEY}
        return self._adapt_metadata(cast("Mapping[str, object]", metadata))

    @property
    def spec(self) -> Any:
        """The served Gymnasium env's ``EnvSpec``, or the one ``gymnasium.make`` gave this client.

        ``None`` without either, or without Gymnasium.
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
        """The native spec of the observation space."""
        return self._space_spec("observation")

    @property
    def action_space_spec(self) -> SpaceSpec:
        """The native spec of the action space."""
        return self._space_spec("action")

    def render(self, *, env_index: int = 0) -> ValueT | None:
        """A frame of the env, or ``None`` when it has none.

        Args:
            env_index: The lane of a vector env. One that renders all lanes in one frame gives it for
                ``0`` and raises ``ValueError`` for any other.
        """
        return cast(
            "ValueT | None",
            self._bridge.decode(self._client.render(env_index=env_index)),
        )

    def close(self) -> None:
        """Let go of the env."""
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
            return cast("Space[ValueT]", to_gymnasium_space(spec))
        return cast("Space[ValueT]", space_from_spec(spec, bridge=self._bridge))

    def _load_action_space(self) -> Space[ActionT]:
        spec = self._space_spec("action")
        if self._gym_active:
            return cast("Space[ActionT]", to_gymnasium_space(spec))
        return cast("Space[ActionT]", space_from_spec(spec, bridge=self._bridge))
