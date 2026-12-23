"""On a vector env, a hook gets the info of the episode's own lane."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import rlmesh
from gymnasium.vector import AutoresetMode, SyncVectorEnv
from rlmesh.numpy import Model


class Lane(gym.Env[np.ndarray, np.int64]):
    observation_space = gym.spaces.Box(-1, 1, (1,), np.float32)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, lane: int, length: int) -> None:
        self.lane, self.length, self.ticks = lane, length, 0

    def reset(self, *, seed: int | None = None, options: Any = None) -> Any:
        self.ticks = 0
        return np.zeros(1, np.float32), {"started": self.lane}

    def step(self, action: Any) -> Any:
        self.ticks += 1
        done = self.ticks == self.length
        info: dict[str, Any] = {
            "tick": self.ticks,
            "name": f"lane {self.lane}",
            "force": np.full(3, self.lane, np.float32),
            "task": {"grip": self.lane + 0.5},
        }
        if self.lane == 1:
            info["task"]["reach"] = self.ticks
        if done:
            info["is_success"] = self.lane == 1
        return np.zeros(1, np.float32), 1.0, done, False, info


class WithShared(SyncVectorEnv):
    def step(self, actions: Any) -> Any:
        *step, info = super().step(actions)
        return *step, {**info, "sim": "v2", "limits": [1, 2, 3]}


class Seen(rlmesh.RunHooks):
    def __init__(self) -> None:
        self.infos: dict[int, list[dict[str, Any]]] = {}

    def on_step(self, event: rlmesh.StepEvent) -> None:
        self.infos.setdefault(event.episode, []).append(dict(event.info))


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value.tolist() if isinstance(value, np.ndarray) else value


def test_a_hook_gets_the_info_of_its_own_lane() -> None:
    # Lane 1 ends on the tick lane 0 restarts.
    lanes = [2, 3]
    env = WithShared(
        [lambda lane=lane: Lane(lane, lanes[lane]) for lane in (0, 1)],
        autoreset_mode=AutoresetMode.NEXT_STEP,
    )
    seen = Seen()
    result = Model(lambda _: np.zeros(2, np.int64)).run(env, episodes=4, hooks=[seen])

    def info(lane: int, tick: int) -> dict[str, Any]:
        own: dict[str, Any] = {
            "tick": tick,
            "name": f"lane {lane}",
            "force": [float(lane)] * 3,
            "task": {"grip": lane + 0.5, **({"reach": tick} if lane == 1 else {})},
            "sim": "v2",
            "limits": [1, 2, 3],
        }
        return own | ({"is_success": lane == 1} if tick == lanes[lane] else {})

    lane_of = {e.index: 0 if e.steps == lanes[0] else 1 for e in result.episodes}
    assert sorted(lane_of.values()) in ([0, 0, 0, 1], [0, 0, 1, 1])
    expected = {
        episode: [info(lane, tick + 1) for tick in range(lanes[lane])]
        for episode, lane in lane_of.items()
    }
    assert _plain({k: v for k, v in seen.infos.items() if k in expected}) == expected
    assert {e.index: e.success for e in result.episodes} == {
        episode: steps[-1]["is_success"] for episode, steps in expected.items()
    }
