"""A recorded run on a vector env that resets itself and goes away keeps what had ended."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
from gymnasium.vector import AutoresetMode, SyncVectorEnv
from rlmesh import adapters as adapt
from rlmesh.numpy import Model


class Lane(gym.Env[Any, Any]):
    observation_space = gym.spaces.Dict(
        {"cam": gym.spaces.Box(0, 255, (16, 16, 3), np.uint8)}
    )
    action_space = gym.spaces.Box(-1, 1, (1,), np.float32)

    def __init__(self, lane: int, length: int) -> None:
        self.lane, self.length, self.ticks = lane, length, 0

    def _seen(self) -> dict[str, np.ndarray]:
        return {"cam": np.full((16, 16, 3), 50 * self.lane + self.ticks, np.uint8)}

    def reset(self, *, seed: int | None = None, options: Any = None) -> Any:
        self.ticks = 0
        return self._seen(), {}

    def step(self, action: Any) -> Any:
        self.ticks += 1
        done = self.ticks == self.length
        return self._seen(), float(10**self.lane), done, False, {}


class Leaving(SyncVectorEnv):
    """Stops its server in its fifth step."""

    server: rlmesh.EnvServer
    steps = 0

    def step(self, actions: Any) -> Any:
        self.steps += 1
        if self.steps == 5:
            self.server.shutdown()
        return super().step(actions)


class Result(rlmesh.RunHooks):
    def __init__(self) -> None:
        self.ended: list[int] = []
        self.result = rlmesh.RunResult()

    def on_episode_end(self, result: rlmesh.EpisodeResult) -> None:
        self.ended.append(result.index)

    def on_run_end(self, result: rlmesh.RunResult) -> None:
        self.result = result


def test_every_episode_that_ended_is_recorded_once_and_the_running_ones_are_not(
    tmp_path: Path,
) -> None:
    # Lane 0 ends in steps 2 and 5, the last one played, and lane 1 in step 3. Lane 2 never ends.
    env = Leaving(
        [lambda lane=lane: Lane(lane, (2, 3, 9)[lane]) for lane in range(3)],
        autoreset_mode=AutoresetMode.NEXT_STEP,
    )
    tags = adapt.EnvTags(
        observation={"cam": adapt.ImageTag(role=adapt.IMAGE_PRIMARY)},
        action=adapt.Action(adapt.Actuator(adapt.ACTION_GRIPPER, dim=1)),
    )
    env.server = rlmesh.EnvServer(env, "127.0.0.1:0/env", tags=tags)
    env.server.start()
    seen, recorder = Result(), rlmesh.Recorder()
    record = recorder.record(
        model="m", env="e", spec={"video": {"raw": ["primary"]}, "trajectory": {}}
    )

    with pytest.raises(ConnectionError):
        Model(lambda _: np.zeros((3, 1), np.float32), spec=rlmesh.NO_ADAPTER).run(
            env.server.address, episodes=20, hooks=[seen, record]
        )
    env.server.wait()

    assert env.steps == 5
    # By the run's index: the lane, and the steps and reward of its episode.
    ended = {0: (0, 2, 2.0), 1: (1, 3, 30.0), 3: (0, 2, 2.0)}
    scores = {index: score for index, (_, *score) in ended.items()}
    assert sorted(seen.ended) == list(ended)
    assert [e.index for e in seen.result.episodes] == list(ended)
    assert {e.index: [e.steps, e.reward] for e in seen.result.episodes} == scores

    out = recorder.export(tmp_path / "bundle")
    workload = json.loads((out / "result.json").read_text())["workloads"][0]
    assert [e["index"] for e in workload["episodes"]] == list(ended)
    assert {e["index"]: [e["steps"], e["reward"]] for e in workload["episodes"]} == (
        scores
    )

    folders = {
        index: Path(workload["artifactRoot"], f"episodes/ep{index + 1:06d}")
        for index in ended
    }
    kept = (out / workload["artifactRoot"] / "episodes").iterdir()
    assert sorted(kept) == [out / folder for folder in folders.values()]
    for episode in workload["episodes"]:
        folder = folders[episode["index"]]
        record = json.loads((out / folder / "episode.json").read_text())
        own = (record["envIndex"], record["steps"], record["reward"])
        assert own == ended[episode["index"]]
        assert (out / folder / "trajectory.parquet").stat().st_size
        (video,) = episode["media"]
        assert video["path"] == str(folder / "video/primary.raw.mp4")
        assert video["frameCount"] == episode["steps"] + 1
        assert (out / video["path"]).read_bytes()[4:8] == b"ftyp"
