from __future__ import annotations

from types import TracebackType
from typing import TYPE_CHECKING, Any, cast

from ..spaces import Space
from . import _gym
from ._remote_base import ActionT, RemoteClientBase, ValueT

if TYPE_CHECKING:
    from rlmesh._rlmesh import ResetInfo, StepInfo


class RemoteEnvBase(RemoteClientBase[ValueT, ActionT]):
    """Client for one environment, for one thread at a time.

    A gap in the link of about 5 s is survived: the call waits. While an answer of several MB is on
    its way, a gap of 2 s or more, packet loss, or less than about 2 Mbit/s for this client can end
    the connection. When nothing comes from the env's side for 10 to 12 s, the call raises
    ``ConnectionError``. While a large action is being sent that can take up to about 70 s, and this
    process's other connections may end meanwhile. On Linux that happens only when the env's process
    is killed during a large action over a slow link.

    Args:
        address: The env's address; ``"localhost:5555"`` is short for ``"localhost:5555/env"``.
        connect_timeout_seconds: Optional dial timeout.
        request_timeout_seconds: Optional timeout per call. A step that times out may have run:
            ``step`` raises ``RuntimeError`` until a ``reset`` succeeds, as before the first one.
    """

    _observation_space: Space[ValueT] | None = None
    _action_space: Space[ActionT] | None = None
    _gym_codecs: tuple[_gym.Convert | None, _gym.Convert] | None = None

    def _make_client(
        self,
        address: str,
        connect_timeout_seconds: float | None,
        request_timeout_seconds: float | None,
    ) -> Any:
        from .._load_native import load_native

        return load_native("PyEnvClient")(
            address,
            connect_timeout_seconds=connect_timeout_seconds,
            request_timeout_seconds=request_timeout_seconds,
            **({"runtime_info": False} if self._gym_active else {}),
        )

    @property
    def observation_space(self) -> Space[ValueT]:
        """The env's observation space."""
        if self._observation_space is None:
            self._observation_space = self._load_observation_space()
        return self._observation_space

    @property
    def action_space(self) -> Space[ActionT]:
        """The env's action space."""
        if self._action_space is None:
            self._action_space = self._load_action_space()
        return self._action_space

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, object] | None = None,
    ) -> tuple[ValueT, ResetInfo]:
        """Reset the env.

        The info also has ``episode_ids``, the episode's id as a one-element list. An env's key of the
        same name wins.
        """
        seeds = [seed] if seed is not None else None
        if self._gym_active:
            cast("Any", _gym.gym).Env.reset(self, seed=seed)
        obs, info = self._client.reset(seeds=seeds, options=options)
        return self._observation(obs), info

    def step(self, action: ActionT) -> tuple[ValueT, float, bool, bool, StepInfo]:
        """Step the env.

        The info also has ``episode_ids``, the episode's id as a one-element list, and
        ``completed_episodes``, 1 on the step that ends an episode, else 0. An env's key of the same
        name wins.
        """
        if self._gym_values:
            action = cast("ActionT", self._codecs()[1](action))
        obs, reward, terminated, truncated, info = self._client.step(
            self._bridge.encode(action)
        )
        return self._observation(obs), reward, terminated, truncated, info

    def _codecs(self) -> tuple[_gym.Convert | None, _gym.Convert]:
        if self._gym_codecs is None:
            self._gym_codecs = (
                _gym.observation_converter(self.observation_space),
                _gym.action_converter(self.action_space, self._space_spec("action")),
            )
        return self._gym_codecs

    def _observation(self, wire: object) -> ValueT:
        obs = self._bridge.decode(cast("Any", wire))
        if self._gym_values:
            convert = self._codecs()[0]
            if convert is not None:
                obs = convert(obs)
        return cast("ValueT", obs)

    def __enter__(self) -> RemoteEnvBase[ValueT, ActionT]:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        _ = exc_type, exc_val, exc_tb
        self.close()


__all__ = ["ActionT", "RemoteEnvBase", "ValueT"]
