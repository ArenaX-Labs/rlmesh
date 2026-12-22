from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import TracebackType
from typing import TYPE_CHECKING, Any, cast

from .._value_conversion import encode_framework_array_batch
from ..spaces import Space
from ..types import Metadata
from . import _gym
from ._remote_base import ActionT, RemoteClientBase, ValueT

if TYPE_CHECKING:
    from rlmesh._rlmesh import ResetInfo, StepInfo


class RemoteVectorEnvBase(RemoteClientBase[ValueT, ActionT]):
    """Base class for backend-specific vector-environment remote clients.

    Backend modules such as ``rlmesh.numpy`` and ``rlmesh.torch`` configure the
    value bridge. User code should normally instantiate those concrete
    backends instead of this base class.

    A client owns one wire session and is not thread-safe: it serves one
    caller at a time, so dial one client per thread.

    Args:
        address: Endpoint address such as ``"localhost:5555"`` (short for ``"localhost:5555/env"``).
        connect_timeout_seconds: Optional dial timeout in seconds.
        request_timeout_seconds: Optional per-request timeout in seconds. A step
            that times out may have run: a later ``step`` raises ``RuntimeError``
            until a ``reset`` succeeds, as it does before the first one.
        suites: The crypto suites the handshake may run, such as ``["classical"]``;
            ``None`` follows ``RLMESH_PAIR_SUITES``, else classical only. A server
            sharing none is refused, naming both lists.
        post_quantum_integrity: ``True`` dials even when every allowed suite has a
            post-quantum key exchange while integrity-only payloads are accepted,
            which such a key exchange does not protect.
    """

    _single_observation_space: Space[ValueT] | None = None
    _single_action_space: Space[ActionT] | None = None
    _batched_spaces: tuple[Any, Any] | None = None
    _gym_codecs: tuple[_gym.Convert | None, _gym.Convert] | None = None
    #: ``gymnasium.vector.VectorEnv``'s flag: its ``__del__`` closes an open env.
    closed: bool = True

    def _initialize(self, *args: Any, **kwargs: Any) -> None:
        super()._initialize(*args, **kwargs)
        self.closed = False

    def close(self) -> None:
        """Detach this client from the remote endpoint."""
        super().close()
        self.closed = True

    def _make_client(
        self,
        address: str,
        connect_timeout_seconds: float | None,
        request_timeout_seconds: float | None,
        suites: Sequence[str] | None = None,
        post_quantum_integrity: bool | None = None,
    ) -> Any:
        from .._load_native import load_native

        return load_native("PyVectorEnvClient")(
            address,
            connect_timeout_seconds=connect_timeout_seconds,
            request_timeout_seconds=request_timeout_seconds,
            **({"runtime_info": False} if self._gym_active else {}),
            **({} if suites is None else {"suites": list(suites)}),
            **(
                {}
                if post_quantum_integrity is None
                else {"post_quantum_integrity": post_quantum_integrity}
            ),
        )

    def _adapt_metadata(self, metadata: Mapping[str, object]) -> Metadata:
        # The contract's mode is what the server runs; a served list reports none in its metadata.
        return _normalize_autoreset_mode(
            {**metadata, "autoreset_mode": self._env_contract.autoreset_mode}
        )

    @property
    def num_envs(self) -> int:
        """Number of environment instances served by the endpoint."""
        return self._env_contract.num_envs

    @property
    def single_observation_space(self) -> Space[ValueT]:
        """Observation space for one environment in the vector."""
        if self._single_observation_space is None:
            self._single_observation_space = self._load_observation_space()
        return self._single_observation_space

    @property
    def single_action_space(self) -> Space[ActionT]:
        """Action space for one environment in the vector."""
        if self._single_action_space is None:
            self._single_action_space = self._load_action_space()
        return self._single_action_space

    @property
    def observation_space(self) -> Space[ValueT]:
        """The observation space: batched under Gymnasium, else `single_observation_space`.

        Batched is ``gymnasium.vector``'s convention.
        """
        if self._gym_active:
            return cast("Space[ValueT]", self._batched()[0])
        return self.single_observation_space

    @property
    def action_space(self) -> Space[ActionT]:
        """The action space: batched under Gymnasium, else `single_action_space`."""
        if self._gym_active:
            return cast("Space[ActionT]", self._batched()[1])
        return self.single_action_space

    def _batched(self) -> tuple[Any, Any]:
        if self._batched_spaces is None:
            from gymnasium.vector.utils import batch_space

            self._batched_spaces = (
                batch_space(cast("Any", self.single_observation_space), self.num_envs),
                batch_space(cast("Any", self.single_action_space), self.num_envs),
            )
        return self._batched_spaces

    def _codecs(self) -> tuple[_gym.Convert | None, _gym.Convert]:
        if self._gym_codecs is None:
            self._gym_codecs = (
                _gym.observation_converter(self.single_observation_space, batched=True),
                _gym.action_converter(
                    self.single_action_space,
                    self._space_spec("action"),
                    batch=self.num_envs,
                ),
            )
        return self._gym_codecs

    def _observations(self, wire: object) -> ValueT:
        obs = self._bridge.decode(cast("Any", wire))
        if self._gym_values:
            convert = self._codecs()[0]
            if convert is not None:
                obs = convert(obs)
        return cast("ValueT", obs)

    def reset(
        self,
        *,
        seed: int | list[int] | None = None,
        options: dict[str, object] | None = None,
    ) -> tuple[ValueT, ResetInfo]:
        """Reset all remote environments and decode the observations.

        Args:
            seed: Optional seed or per-environment seed list.
            options: Optional reset options forwarded to the vector environment.

        Returns:
            Batched decoded observations and reset info dictionary. Besides the
            env's own keys, the info carries the runtime-reserved
            ``episode_ids`` (the runtime-minted episode id per lane). An env key
            of the same name wins and shadows it; the client logs that once.
        """
        if isinstance(seed, list):
            seeds = seed
        elif seed is None:
            seeds = None
        else:
            seeds = [seed]
        if self._gym_active:
            cast("Any", _gym.gym).vector.VectorEnv.reset(
                self, seed=seed if isinstance(seed, int) else None
            )
        obs, info = self._client.reset(seeds=seeds, options=options)
        return self._observations(obs), info

    def step(self, actions: ActionT) -> tuple[ValueT, ValueT, ValueT, ValueT, StepInfo]:
        """Step all remote environments with a batch of actions.

        Args:
            actions: Batched actions accepted by the vector endpoint.

        Returns:
            Batched observations, rewards, terminations, truncations, and info.
            Besides the env's own keys, the info carries two runtime-reserved
            keys on every step: ``episode_ids`` (the runtime-minted episode id
            per lane) and ``completed_episodes`` (how many lanes' episodes
            ended on this step or were cut short by a reset since the last
            step, ``0`` when none did; a lane stepped after its episode ended,
            without a reset, does not count). An env key of the same name wins
            and shadows the runtime's; the client logs that once.
        """
        if self._gym_values and not isinstance(actions, list):
            actions = cast("ActionT", self._codecs()[1](actions))
        obs, rewards, terminated, truncated, info = self._client.step(
            self._encode_actions(cast("ActionT", actions))
        )
        return (
            self._observations(obs),
            cast("ValueT", self._bridge.decode(rewards)),
            cast("ValueT", self._bridge.decode(terminated)),
            cast("ValueT", self._bridge.decode(truncated)),
            info,
        )

    def _encode_actions(self, actions: ActionT) -> object:
        """Encode a batched action through the value bridge when possible."""
        return encode_framework_array_batch(
            actions,
            bridge=self._bridge,
            space=self._space_spec("action"),
            num_envs=self.num_envs,
        )

    def __enter__(self) -> RemoteVectorEnvBase[ValueT, ActionT]:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        _ = exc_type, exc_val, exc_tb
        self.close()


def _normalize_autoreset_mode(metadata: Mapping[str, object]) -> Metadata:
    """Restore ``autoreset_mode`` to a Gymnasium ``AutoresetMode`` enum."""
    mode = metadata.get("autoreset_mode")
    if mode is None or not isinstance(mode, str):
        return metadata
    try:
        from gymnasium.vector import AutoresetMode
    except ImportError:  # pragma: no cover
        return metadata
    try:
        enum_mode = AutoresetMode(mode)
    except ValueError:
        return metadata
    normalized = dict(metadata)
    normalized["autoreset_mode"] = enum_mode
    return normalized


__all__ = ["ActionT", "RemoteVectorEnvBase", "ValueT"]
