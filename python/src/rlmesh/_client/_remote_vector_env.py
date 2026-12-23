from __future__ import annotations

from collections.abc import Mapping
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
    """Client for a vectorized environment, for one thread at a time.

    Args:
        address: The env's address; ``"localhost:5555"`` is short for ``"localhost:5555/env"``.
        connect_timeout_seconds: Optional dial timeout.
        request_timeout_seconds: Optional timeout per call. A step that times out may have run:
            ``step`` raises ``RuntimeError`` until a ``reset`` succeeds, as before the first one.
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
        """Let go of the env."""
        super().close()
        self.closed = True

    def _make_client(
        self,
        address: str,
        connect_timeout_seconds: float | None,
        request_timeout_seconds: float | None,
    ) -> Any:
        from .._load_native import load_native

        return load_native("PyVectorEnvClient")(
            address,
            connect_timeout_seconds=connect_timeout_seconds,
            request_timeout_seconds=request_timeout_seconds,
            **({"runtime_info": False} if self._gym_active else {}),
        )

    def _adapt_metadata(self, metadata: Mapping[str, object]) -> Metadata:
        # A served list reports no mode in its metadata; the contract has the one the server runs.
        return _normalize_autoreset_mode(
            {**metadata, "autoreset_mode": self._env_contract.autoreset_mode}
        )

    @property
    def num_envs(self) -> int:
        """How many lanes the env has."""
        return self._env_contract.num_envs

    @property
    def single_observation_space(self) -> Space[ValueT]:
        """The observation space of one lane."""
        if self._single_observation_space is None:
            self._single_observation_space = self._load_observation_space()
        return self._single_observation_space

    @property
    def single_action_space(self) -> Space[ActionT]:
        """The action space of one lane."""
        if self._single_action_space is None:
            self._single_action_space = self._load_action_space()
        return self._single_action_space

    @property
    def observation_space(self) -> Space[ValueT]:
        """Batched when this client is a Gymnasium env, as in ``gymnasium.vector``, else that of one lane."""
        if self._gym_active:
            return cast("Space[ValueT]", self._batched()[0])
        return self.single_observation_space

    @property
    def action_space(self) -> Space[ActionT]:
        """Batched when this client is a Gymnasium env, else that of one lane."""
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
        """Reset all lanes; ``seed`` may be a list, one per lane.

        The info also has ``episode_ids``, one per lane. An env's key of the same name wins.
        """
        if isinstance(seed, list):
            seeds = seed
        elif seed is None:
            seeds = None
        else:
            seeds = [seed]
        if self._gym_active:
            gym = cast("Any", _gym.gym)
            base = gym.vector.VectorEnv
            # Before Gymnasium 1.0 it was an Env whose own reset wants lanes to reset.
            seeder = gym.Env if issubclass(base, gym.Env) else base
            seeder.reset(self, seed=seed if isinstance(seed, int) else None)
        obs, info = self._client.reset(seeds=seeds, options=options)
        return self._observations(obs), info

    def step(self, actions: ActionT) -> tuple[ValueT, ValueT, ValueT, ValueT, StepInfo]:
        """Step all lanes with a batch of actions.

        The info also has ``episode_ids``, one per lane, and ``completed_episodes``: how many lanes'
        episodes ended on this step or were cut short by a reset since the last one. An env's key of the
        same name wins.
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
