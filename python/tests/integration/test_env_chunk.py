"""An env that chunks itself, shaped like a world model: 16 ticks per call, a 520-step cap."""

from __future__ import annotations

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
from rlmesh.numpy import Model

CHUNK = 16
CAP = 520


class WorldModel(gym.Env[np.ndarray, np.ndarray]):
    """Generates a chunk's frames in one call to `plan`, then plays them one per step. Frame k
    of call c is worth `100 * c + k`, plus the actions' sum, so results depend on the plan."""

    metadata: ClassVar[dict[str, Any]] = {
        "render_modes": [],
        rlmesh.ENV_CHUNK_KEY: CHUNK,
    }

    def __init__(self) -> None:
        self.observation_space = gym.spaces.Box(-1e9, 1e9, (2,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.calls: list[tuple[int, int]] = []
        self.playback: list[float] = []
        self.steps = 0
        self.hand_stepped = 0

    def reset(self, *, seed: int | None = None, options: Any = None) -> Any:
        super().reset(seed=seed)
        self.playback, self.steps = [], 0
        return np.zeros(2, np.float32), {}

    def plan(self, actions: list[Any]) -> None:
        self.calls.append((self.steps, len(actions)))
        total = float(np.sum(actions))
        call = len(self.calls)
        self.playback = [100.0 * call + k + total for k in range(len(actions))]

    def step(self, action: Any) -> Any:
        self.steps += 1
        if self.playback:
            frame = self.playback.pop(0)
        else:
            self.hand_stepped += 1
            frame = -1.0
        observation = np.array([frame, self.steps], np.float32)
        return observation, frame / 1000.0, False, self.steps >= CAP, {}


class Chunked(Model):
    native_chunk = 32

    def predict_chunk(self, observation: Any) -> Any:
        tick = float(np.asarray(observation)[1])
        return np.full((32, 1), (tick % 7) / 10.0, np.float32)


def _run(env: Any, plays: bool, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("RLMESH_ENV_PLAY", "1" if plays else "0")
    return Chunked().run(env, seeds=[1, 2], max_episode_steps=CAP)


@pytest.mark.parametrize("wrapped", [False, True])
def test_a_chunking_env_gets_each_chunk_once_before_its_first_tick(
    wrapped: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = []
    for plays in (False, True):
        env = WorldModel()
        target = gym.wrappers.OrderEnforcing(env) if wrapped else env
        result = _run(target, plays, monkeypatch)
        assert result.clock is not None and result.clock.replan_every == CHUNK
        assert env.hand_stepped == 0, "every step played a planned frame"
        per_episode = 33
        assert len(env.calls) == 2 * per_episode
        assert [steps % CHUNK for steps, _ in env.calls] == [0] * len(env.calls)
        assert [count for _, count in env.calls] == ([CHUNK] * 32 + [8]) * 2
        results.append([(e.steps, e.reward, e.truncated) for e in result.episodes])
    assert results[0] == results[1], "the same episodes with plays on and off"


def test_a_chunking_env_served_on_the_pair_gets_the_same_plans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = []
    for plays in (False, True):
        env = WorldModel()
        server = rlmesh.EnvServer(env, ":0/world-model")
        server.start()
        try:
            result = _run(server.address, plays, monkeypatch)
        finally:
            server.shutdown()
        assert env.hand_stepped == 0
        assert [count for _, count in env.calls] == ([CHUNK] * 32 + [8]) * 2
        results.append([(e.steps, e.reward, e.truncated) for e in result.episodes])
    assert results[0] == results[1]


def test_a_cadence_that_does_not_divide_the_env_chunk_is_refused_before_a_reset() -> (
    None
):
    env = WorldModel()
    with pytest.raises(ValueError, match="16"):
        Chunked().run(
            env,
            seeds=[1],
            max_episode_steps=CAP,
            clock=rlmesh.Clock.stepped(replan_every=8),
        )
    assert env.calls == [] and env.steps == 0
