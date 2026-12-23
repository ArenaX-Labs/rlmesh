"""A model's state per episode. One server answers several envs, so episodes interleave.

An entry leaves only when its episode ends: past the capacity a new episode is refused, since
evicting one would drop a live episode's state.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from .._value_conversion import ValueBridge
    from ..spaces import Space
    from ..types import PredictContext

EPISODE_STATE_CAPACITY = 65_536
"""Live episodes a model tracks before a NEW episode is refused.

A ceiling, not an eviction threshold: an entry only leaves at its end edge. Far
above the lanes any one model server legitimately admits at once, so reaching
it means episode ends are not arriving; a deployment that really runs more
concurrent context-aware episodes raises :data:`EPISODE_STATE_CAPACITY_ENV`.
"""

EPISODE_STATE_CAPACITY_ENV = "RLMESH_EPISODE_CAPACITY"
"""Env var overriding :data:`EPISODE_STATE_CAPACITY` for one model process."""


def episode_capacity() -> int:
    raw = os.environ.get(EPISODE_STATE_CAPACITY_ENV, "").strip()
    return max(1, int(raw)) if raw.isdigit() else EPISODE_STATE_CAPACITY


def _native_predict_seed(episode_seed: int, predict_index: int) -> int:
    from .._load_native import load_native

    return int(load_native("predict_seed")(episode_seed, predict_index))


class _Episode:
    __slots__ = ("env_id", "index", "seed", "state")

    def __init__(self, seed: int | None, env_id: str = "") -> None:
        self.index = 0
        self.seed = seed
        self.env_id = env_id
        self.state: dict[str, Any] = {}


class EpisodeStore:
    def __init__(
        self,
        on_end: Callable[[str], None] | None = None,
        *,
        capacity: int | None = None,
        bridge: ValueBridge | None = None,
    ) -> None:
        self._on_end = on_end
        self._capacity = (
            episode_capacity() if capacity is None else max(1, int(capacity))
        )
        self._episodes: dict[str, _Episode] = {}
        self._bridge = bridge
        self._spaces: dict[str, tuple[object, Space[Any], Space[Any]]] = {}

    def _env_spaces(self, raw: Any) -> tuple[Space[Any] | None, Space[Any] | None]:
        contract = raw.get("env_contract") if raw is not None else None
        if contract is None:
            return None, None
        env_id = str(raw.get("env_id") or "")
        cached = self._spaces.get(env_id)
        if cached is None or cached[0] is not contract:
            from ..spaces import space_from_spec

            observation: Space[Any] = space_from_spec(
                contract.observation_space, bridge=cast("Any", self._bridge)
            )
            action: Space[Any] = space_from_spec(
                contract.action_space, bridge=cast("Any", self._bridge)
            )
            cached = (contract, observation, action)
            self._spaces[env_id] = cached
        return cached[1], cached[2]

    def __len__(self) -> int:
        return len(self._episodes)

    def context(self, raw: Any) -> PredictContext:
        """The :class:`PredictContext` of one row; a row without an episode id gets one that is not stored."""
        episode_id = str(raw.get("episode_id") or "") if raw is not None else ""
        seed = raw.get("episode_seed") if raw is not None else None
        observation_space, action_space = self._env_spaces(raw)
        if not episode_id:
            return {
                "episode_id": "",
                "episode_seed": seed,
                "predict_index": 0,
                "predict_seed": None,
                "state": {},
                "observation_space": observation_space,
                "action_space": action_space,
            }
        episode = self._episodes.get(episode_id)
        if episode is None:
            if len(self._episodes) >= self._capacity:
                raise RuntimeError(
                    f"model already tracks {self._capacity} live episodes; refusing "
                    f"episode {episode_id} rather than evicting another episode's "
                    "live state. Either episode ends are not reaching this model, "
                    "or the deployment runs more concurrent episodes than "
                    f"{EPISODE_STATE_CAPACITY_ENV} allows"
                )
            env_id = str(raw.get("env_id") or "") if raw is not None else ""
            episode = self._episodes[episode_id] = _Episode(seed, env_id)
        index = episode.index
        episode.index += 1
        return {
            "episode_id": episode_id,
            "episode_seed": episode.seed,
            "predict_index": index,
            "predict_seed": (
                None
                if episode.seed is None
                else _native_predict_seed(episode.seed, index)
            ),
            "state": episode.state,
            "observation_space": observation_space,
            "action_space": action_space,
        }

    def end(self, episode_id: str = "") -> None:
        self._episodes.pop(episode_id, None)
        if self._on_end is not None:
            self._on_end(episode_id)

    def drop_env(self, env_id: str) -> None:
        """Drop the entries of ``env_id``'s route, firing no hook."""
        for episode_id in [
            key for key, episode in self._episodes.items() if episode.env_id == env_id
        ]:
            del self._episodes[episode_id]
        self._spaces.pop(env_id, None)
