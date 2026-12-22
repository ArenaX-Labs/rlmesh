"""An env that chunks itself, shaped like a world model: 16 ticks per call, a 520-step cap."""

from __future__ import annotations

import threading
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
        self.resets = 0

    def reset(self, *, seed: int | None = None, options: Any = None) -> Any:
        super().reset(seed=seed)
        self.resets += 1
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


class _Viewer:
    def __init__(self) -> None:
        self.fed = 0

    def feed(self, **_frame: Any) -> None:
        self.fed += 1

    def pace(self) -> float:
        return 0.0

    def consume_skip(self) -> bool:
        return False

    def quit_requested(self) -> bool:
        return False

    def close(self, *, hold: bool = True) -> None:
        pass


class _ObservationsOnly(rlmesh.RunHooks):
    def __init__(self) -> None:
        self.seen = 0

    def transform_observation(
        self, observation: Any, *, episode: int, step: int
    ) -> Any | None:
        self.seen += 1
        return None


class _Nudges(rlmesh.RunHooks):
    def transform_action(self, action: Any, *, episode: int, step: int) -> Any | None:
        return np.asarray(action) * 0.5


def _plays(result: Any) -> bool:
    return any(
        row.op == "env.play" and row.metric == "rpc.total" for row in result.telemetry
    )


@pytest.mark.filterwarnings("ignore:recorder. no render")
@pytest.mark.parametrize("served", [False, True])
@pytest.mark.parametrize("observer", ["recorder", "viewer", "observations"])
def test_a_chunking_env_runs_with_a_recorder_a_viewer_or_an_observation_transform(
    observer: str, served: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rlmesh._models._view as view_mod

    monkeypatch.setenv("RLMESH_ENV_PLAY", "1")
    viewer = _Viewer()
    monkeypatch.setattr(view_mod, "ViewerDriver", lambda _view: viewer)
    observations = _ObservationsOnly()
    hooks: Any = {
        "recorder": rlmesh.Recorder().capture(model="chunked", env="world-model"),
        "viewer": None,
        "observations": observations,
    }[observer]
    env = WorldModel()
    server = rlmesh.EnvServer(env, ":0/world-model") if served else None
    if server is not None:
        server.start()
    try:
        result = Chunked().run(
            server.address if server is not None else env,
            seeds=[1, 2],
            max_episode_steps=CAP,
            hooks=hooks,
            view=observer == "viewer",
        )
    finally:
        if server is not None:
            server.shutdown()
    assert env.hand_stepped == 0
    assert [count for _, count in env.calls] == ([CHUNK] * 32 + [8]) * 2
    assert _plays(result) == served, "only an env object in this process steps per tick"
    if observer == "viewer":
        assert viewer.fed >= 2 * CAP
    if observer == "observations":
        assert observations.seen >= 2 * CAP


@pytest.mark.parametrize("served", [False, True])
def test_a_per_tick_action_transform_on_a_chunking_env_is_refused_naming_the_hook(
    served: bool,
) -> None:
    env = WorldModel()
    server = rlmesh.EnvServer(env, ":0/world-model") if served else None
    if server is not None:
        server.start()
    try:
        with pytest.raises(ValueError, match="_Nudges transforms actions"):
            Chunked().run(
                server.address if server is not None else env,
                seeds=[1],
                max_episode_steps=CAP,
                hooks=_Nudges(),
            )
    finally:
        if server is not None:
            server.shutdown()
    assert env.calls == [] and env.steps == 0


def test_the_random_policy_on_a_chunking_env_is_refused_before_a_reset() -> None:
    env = WorldModel()
    with pytest.raises(ValueError, match="predict_chunk"):
        rlmesh.run(rlmesh.RANDOM_SAMPLE, env, seeds=[1], max_episode_steps=CAP)
    assert env.resets == 0


class _PredictOnly(Model):
    def predict(self, observation: Any) -> Any:
        return np.zeros(1, np.float32)


def _serve(model: Any, port: int) -> tuple[str, threading.Thread]:
    thread = threading.Thread(
        target=model.serve, args=(f"127.0.0.1:{port}",), kwargs={"name": "policy"}
    )
    thread.start()
    return f"127.0.0.1:{port}/policy", thread


@pytest.mark.parametrize(
    ("served", "refusal"),
    [
        (_PredictOnly, "defines no predict_chunk"),
        (
            lambda: rlmesh.Model(lambda o: np.zeros(1, np.float32)),
            "does not say it computes",
        ),
    ],
    ids=["predict-only", "no-corners"],
)
def test_a_served_model_that_cannot_be_known_to_chunk_is_refused_before_a_reset(
    served: Any, refusal: str, session_port: int
) -> None:
    model = served()
    address, thread = _serve(model, session_port)
    try:
        env = WorldModel()
        with pytest.raises(ValueError, match=refusal):
            rlmesh.Model(address).run(env, seeds=[1], max_episode_steps=CAP)
        assert env.resets == 0
    finally:
        model.close()
        thread.join()


def test_a_served_model_that_lists_its_chunk_corner_runs(session_port: int) -> None:
    model = Chunked()
    address, thread = _serve(model, session_port)
    try:
        env = WorldModel()
        result = rlmesh.Model(address).run(env, seeds=[1], max_episode_steps=CAP)
        assert result.num_episodes == 1 and env.hand_stepped == 0
    finally:
        model.close()
        thread.join()


class _ShortChunks(Model):
    def predict_chunk(self, observation: Any) -> Any:
        return np.zeros((4, 1), np.float32)


@pytest.mark.filterwarnings("ignore:the model returned 4 actions")
def test_a_model_whose_chunk_falls_short_of_the_envs_fails_naming_both() -> None:
    env = WorldModel()
    short = _ShortChunks()
    with pytest.raises(rlmesh.ProtocolException, match="at least 16 actions"):
        short.run(env, seeds=[1], max_episode_steps=CAP)
    assert env.calls == []


def test_a_latency_alone_runs_at_the_env_chunk_when_the_model_declares_no_cadence() -> (
    None
):
    env = WorldModel()
    result = Chunked().run(
        env, seeds=[1], max_episode_steps=CAP, clock=rlmesh.Clock.stepped(latency=2)
    )
    assert result.clock is not None
    assert (result.clock.replan_every, result.clock.latency) == (CHUNK, 2)
    assert env.hand_stepped == 0


@pytest.mark.filterwarnings("ignore:the model returned")
@pytest.mark.parametrize(("length", "declared"), [(32, True), (23, False)])
def test_a_late_chunk_hands_the_env_the_actions_meant_for_its_ticks(
    length: int, declared: bool
) -> None:
    class Ticks(Model):
        native_chunk = length if declared else None

        def predict_chunk(self, observation: Any) -> Any:
            ticks = np.asarray(observation)[1] + np.arange(length)
            return (ticks / CAP).astype(np.float32).reshape(-1, 1)

    class Handed(WorldModel):
        def __init__(self) -> None:
            super().__init__()
            self.handed: list[int] = []

        def plan(self, actions: list[Any]) -> None:
            super().plan(actions)
            self.handed += [round(float(action[0]) * CAP) for action in actions]

    env = Handed()
    clock = rlmesh.Clock.stepped(replan_every=16 if declared else 32, latency=2)
    Ticks().run(env, max_episode_steps=48, clock=clock)
    assert env.handed == list(range(48))


class _CountsChunks(Model):
    native_chunk = 32

    def __init__(self) -> None:
        super().__init__()
        self.chunks = 0

    def predict_chunk(self, observation: Any) -> Any:
        self.chunks += 1
        return np.zeros((32, 1), np.float32)


def test_the_low_level_bind_with_no_cadence_follows_the_envs_chunk() -> None:
    server = rlmesh.EnvServer(WorldModel(), ":0/world-model")
    server.start()
    model = _CountsChunks()
    try:
        binding = model._install_worker().bind(server.address)
        try:
            binding.reset(seed=1)
            for _ in range(CHUNK):
                binding.step()
        finally:
            binding.close()
    finally:
        server.shutdown()
    assert model.chunks == 1, (
        "16 steps from one chunk: the env's 16, not a cadence of 1"
    )
