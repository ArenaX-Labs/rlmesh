from __future__ import annotations

import threading
import time
from typing import Any, ClassVar, cast

import gymnasium as gym
import numpy as np
import pytest
import rlmesh


class LaneEnv:
    def __init__(self, length: int, step_seconds: float = 0.0) -> None:
        from rlmesh import spaces

        self.observation_space = spaces.Box(0.0, 1.0, shape=(2,), dtype="float32")
        self.action_space = spaces.Box(0.0, 1.0, shape=(2,), dtype="float32")
        self.length = length
        self.step_seconds = step_seconds
        self.step_count = 0
        self.reset_seeds: list[int | None] = []

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[Any, dict[str, object]]:
        _ = options
        self.reset_seeds.append(seed)
        self.step_count = 0
        return np.zeros(2, dtype=np.float32), {}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, object]]:
        _ = action
        if self.step_seconds:
            time.sleep(self.step_seconds)
        self.step_count += 1
        done = self.step_count >= self.length
        return np.zeros(2, dtype=np.float32), 1.0, done, False, {}

    def close(self) -> None:
        return None


def test_env_server_hosts_a_list_of_envs_as_independently_reset_lanes() -> None:
    import rlmesh.numpy as rlmesh_numpy

    lanes = [LaneEnv(1), LaneEnv(3, step_seconds=0.1)]
    server = rlmesh.EnvServer(cast("Any", lanes), ":0/env")
    server.start()
    assert server.env_contract.num_envs == 2

    seen: list[Any] = []

    def predict(observation: Any) -> Any:
        seen.append(np.asarray(observation))
        return np.zeros(2, dtype=np.float32)

    try:
        result = rlmesh_numpy.Model(predict)._run_local_for_episodes(
            server.address, episodes=4, seeds=[11, 12, 13, 14]
        )
    finally:
        server.shutdown()

    assert seen and seen[0].shape == (2,)
    assert len(result["episodes"]) == 4
    assert lanes[0].reset_seeds == [11, 13, 14]
    assert lanes[1].reset_seeds == [12]
    assert sorted(seed for lane in lanes for seed in lane.reset_seeds) == [
        11,
        12,
        13,
        14,
    ]


class SeedFrame(gym.Env[int, int]):
    """Its frame is its seed."""

    metadata: ClassVar[dict[str, Any]] = {"render_modes": ["rgb_array"]}
    render_mode = "rgb_array"

    def __init__(self) -> None:
        self.observation_space = cast("Any", gym.spaces.Discrete(2))
        self.action_space = cast("Any", gym.spaces.Discrete(2))
        self.seed = 0

    def reset(self, *, seed: int | None = None, options: Any = None) -> Any:
        self.seed = seed or 0
        return 0, {}

    def step(self, action: Any) -> Any:
        return 0, 0.0, False, False, {}

    def render(self) -> Any:
        return np.full((4, 6, 3), self.seed, np.uint8)


class Renders(gym.vector.SyncVectorEnv):
    """Renders what `shown` makes of its sub-environments' frames."""

    def __init__(self, shown: Any) -> None:
        super().__init__([SeedFrame] * 3)
        self.shown = shown

    def render(self) -> Any:
        return self.shown(super().render())


def _serve_vector(env: Any) -> Any:
    import rlmesh.numpy as rlmesh_numpy

    server = rlmesh.EnvServer(env, ":0/env")
    server.start()
    client = rlmesh_numpy.RemoteVectorEnv(server.address)
    client.reset(seed=[5, 6, 7])
    return server, client


def test_a_vector_env_renders_the_frame_of_the_lane_asked_for() -> None:
    for env, shape in (
        (gym.vector.SyncVectorEnv([SeedFrame] * 3), (4, 6, 3)),
        (Renders(np.stack), (4, 6, 3)),
        (Renders(lambda frames: np.stack(frames).tolist()), (4, 6, 3)),
        (Renders(lambda frames: np.stack(frames)[..., 0]), (4, 6)),
    ):
        server, client = _serve_vector(env)
        try:
            frames = [np.asarray(client.render(env_index=lane)) for lane in range(3)]
        finally:
            client.close()
            server.shutdown()
        assert [frame.shape for frame in frames] == [shape] * 3
        assert [np.unique(frame).tolist() for frame in frames] == [[5], [6], [7]]


@pytest.mark.parametrize(
    ("shown", "error"),
    [
        (lambda frames: frames[:2], "no frame for lane 2: the env rendered 2"),
        (lambda frames: [np.zeros((5, 6, 7))] * 3, r"ndarray of shape \[5, 6, 7\]"),
    ],
)
def test_a_vector_env_with_no_frame_for_a_lane_says_why(shown: Any, error: str) -> None:
    server, client = _serve_vector(Renders(shown))
    try:
        with pytest.raises(Exception, match=error):
            client.render(env_index=2)
    finally:
        client.close()
        server.shutdown()


@pytest.mark.parametrize("nested", [False, True])
def test_a_frame_of_the_whole_vector_is_lane_0s_alone(nested: bool) -> None:
    def tiled(frames: Any) -> Any:
        frame = np.concatenate(frames, axis=1)
        return frame.tolist() if nested else frame

    server, client = _serve_vector(Renders(tiled))
    try:
        frame = np.asarray(client.render())
        assert frame.shape == (4, 18, 3)
        assert frame[0, ::6, 0].tolist() == [5, 6, 7]
        advice = (
            r"no frame for lane 2: .* have its render\(\) return one frame per lane"
        )
        with pytest.raises(ValueError, match=advice):
            client.render(env_index=2)
    finally:
        client.close()
        server.shutdown()


def test_a_vector_env_with_nothing_to_render_gives_no_frame() -> None:
    server, client = _serve_vector(Renders(lambda _frames: None))
    try:
        assert client.render(env_index=2) is None
    finally:
        client.close()
        server.shutdown()


class _Countdown(gym.Env[Any, Any]):
    """Ends after ``length`` steps. The first seed's episode waits until ``began`` says that
    another lane has started a second one, so it never finishes first."""

    observation_space = action_space = gym.spaces.Discrete(1)

    def __init__(self, length: int = 1, began: threading.Event | None = None) -> None:
        self.length = length
        self.began = began
        self.resets = 0

    def reset(self, *, seed: int | None = None, options: Any = None) -> Any:
        _ = options
        self.resets += 1
        if self.began is not None and self.resets > 1:
            self.began.set()
        self.left = self.length
        self.waits = seed == SEEDS[0]
        return 0, {}

    def step(self, action: Any) -> Any:
        _ = action
        if self.began is not None and self.waits:
            assert self.began.wait(30), "no other lane went on"
        self.left -= 1
        return 0, 0.0, self.left <= 0, False, {}


def _countdowns(lanes: int) -> rlmesh.EnvServer:
    began = threading.Event() if lanes > 1 else None
    server = rlmesh.EnvServer([_Countdown(began=began) for _ in range(lanes)], ":0")
    server.start()
    return server


class _Finishes(rlmesh.RunHooks):
    def __init__(self, fail_at: int | None = None) -> None:
        self.fail_at = fail_at
        self.finished: list[int | None] = []
        self.told: rlmesh.RunResult | None = None

    def on_episode_end(self, result: rlmesh.EpisodeResult) -> None:
        self.finished.append(result.seed)
        if result.seed == self.fail_at:
            raise LookupError

    def on_run_end(self, result: rlmesh.RunResult) -> None:
        self.told = result


SEEDS = [6, 9, 3, 4, 8]
COUNTDOWN = rlmesh.Model(lambda _: 0)


@pytest.mark.parametrize("lanes", [1, 3])
def test_a_results_episodes_are_in_the_order_of_the_seeds(lanes: int) -> None:
    hooks = _Finishes()
    with _countdowns(lanes) as server:
        result = COUNTDOWN.run(server.address, seeds=SEEDS, hooks=hooks)
    with _countdowns(lanes) as server:
        (route,) = COUNTDOWN.run_routes([server], seeds=SEEDS)
    assert (hooks.finished == SEEDS) is (lanes == 1), "hooks see them finish"
    assert sorted(cast("Any", hooks.finished)) == sorted(SEEDS)
    assert isinstance(route, rlmesh.RunResult)
    assert hooks.told is not None
    for whole in (result, route, hooks.told):
        assert [(e.index, e.seed) for e in whole.episodes] == list(enumerate(SEEDS))


def test_the_partial_result_of_a_failed_run_is_in_the_order_of_the_seeds() -> None:
    hooks = _Finishes(fail_at=SEEDS[0])
    with _countdowns(3) as server, pytest.raises(LookupError):
        COUNTDOWN.run(server.address, seeds=SEEDS, hooks=hooks)
    assert len(hooks.finished) > 1, "the first seed finishes after another"
    assert hooks.told is not None
    assert [(e.index, e.seed) for e in hooks.told.episodes] == [
        (index, seed) for index, seed in enumerate(SEEDS) if seed in hooks.finished
    ]


def test_a_vector_envs_episodes_are_in_the_order_they_started() -> None:
    env = gym.vector.SyncVectorEnv([lambda n=n: _Countdown(n) for n in (9, 5, 2)])
    result = rlmesh.Model(lambda batch: np.zeros(len(batch), np.int64)).run(
        env, episodes=3
    )
    assert [(e.index, e.steps) for e in result.episodes] == [(0, 9), (1, 5), (2, 2)]
