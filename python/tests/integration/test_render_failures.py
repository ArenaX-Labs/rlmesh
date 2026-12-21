"""A render the env fails is a frame missing from the recording, not a failed run."""

from __future__ import annotations

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
from rlmesh.numpy import Model


class Flaky(gym.Env[np.ndarray, np.ndarray]):
    """Renders a frame on odd ticks and raises on even ones; each episode is six ticks."""

    metadata: ClassVar[dict[str, Any]] = {"render_modes": ["rgb_array"]}
    render_mode = "rgb_array"

    def __init__(self) -> None:
        self.observation_space = gym.spaces.Box(-1e9, 1e9, (2,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.tick = 0
        self.renders = 0

    def reset(self, *, seed: int | None = None, options: Any = None) -> Any:
        super().reset(seed=seed)
        self.tick = 0
        return np.zeros(2, np.float32), {}

    def step(self, action: Any) -> Any:
        self.tick += 1
        return (
            np.array([self.tick, 0], np.float32),
            float(self.tick),
            self.tick >= 6,
            False,
            {},
        )

    def render(self) -> Any:
        self.renders += 1
        if self.tick % 2 == 0:
            raise RuntimeError(f"no display at tick {self.tick}")
        return np.full((48, 64, 3), self.tick, np.uint8)


def test_a_python_env_whose_render_raises_records_with_a_recorder_and_keeps_its_scores() -> (
    None
):
    env = Flaky()
    recorder = rlmesh.Recorder()
    with pytest.warns(UserWarning) as caught:
        result = Model(lambda obs: np.zeros(1, np.float32)).run(
            env, seeds=[1, 2], hooks=recorder.capture(model="m", env="flaky")
        )
    assert [(e.steps, e.reward, e.terminated) for e in result.episodes] == [
        (6, 21.0, True),
        (6, 21.0, True),
    ]
    assert env.renders == 12, "the recorder asked for every step's frame"
    failed = [str(w.message) for w in caught if "failed to render" in str(w.message)]
    assert len(failed) == 2, failed
    for episode, message in enumerate(failed):
        assert message.startswith(
            f"recorder: the environment failed to render lane 0 at tick 2 of episode {episode}: "
            "no display at tick 2"
        ), message
    media = [episode.media for episode in recorder.workloads[0].episodes]
    assert [[(m.camera, m.frame_count) for m in ms] for ms in media] == [
        [("render", 3)],
        [("render", 3)],
    ]
