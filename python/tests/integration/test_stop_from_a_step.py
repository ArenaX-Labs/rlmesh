from __future__ import annotations

import sys
import threading
from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
from rlmesh.numpy import Model


class Counted(gym.Env[np.ndarray, np.ndarray]):
    def __init__(self, on_step: Callable[[int], None] = lambda _: None) -> None:
        self.observation_space = gym.spaces.Box(-1e9, 1e9, (1,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.calls: list[str] = []
        self.on_step = on_step

    def reset(self, *, seed: int | None = None, options: Any = None) -> Any:
        self.calls.append("reset")
        return np.zeros(1, np.float32), {}

    def step(self, action: Any) -> Any:
        self.calls.append("step")
        ticks = self.calls.count("step")
        self.on_step(ticks)
        return np.full(1, ticks, np.float32), float(ticks), False, False, {}

    def close(self) -> None:
        self.calls.append("close")


class Chunked(Model):
    def predict_chunk(self, observation: Any) -> Any:
        return np.zeros((8, 1), np.float32)


class Seen(rlmesh.RunHooks):
    def __init__(self) -> None:
        self.rewards: dict[int, list[float]] = {}

    def on_step(self, event: rlmesh.StepEvent) -> None:
        self.rewards.setdefault(event.episode, []).append(event.reward)


@pytest.mark.parametrize("recorded", [False, True])
@pytest.mark.parametrize("lanes", [1, 3])
def test_a_step_that_stops_its_server_is_the_last_of_its_chunk(
    lanes: int, recorded: bool
) -> None:
    first = Counted(lambda ticks: server.shutdown() if ticks == 3 else None)
    envs = [first, *(Counted() for _ in range(lanes - 1))]
    server = rlmesh.EnvServer(envs if lanes > 1 else first, ":0/env")
    server.start()
    seen, recorder = Seen(), rlmesh.Recorder()
    hooks: list[rlmesh.RunHooks] = [seen]
    if recorded:
        hooks.append(recorder.capture(model="m", env="counted", cameras=[]))

    with pytest.raises(Exception, match=r"went away|session closed"):
        Chunked().run(
            server.address,
            episodes=lanes,
            max_episode_steps=16,
            clock=rlmesh.Clock.stepped(replan_every=8),
            hooks=hooks,
        )

    server.wait()
    assert first.calls == ["reset", "step", "step", "step", "close"]
    played = [env.calls.count("step") for env in envs]
    assert [seen.rewards.get(lane, []) for lane in range(lanes)] == [
        [float(tick + 1) for tick in range(ticks)] for ticks in played
    ]


def test_a_lane_that_waits_for_the_interpreter_while_another_stops_the_server_gets_no_step() -> (
    None
):
    stopped, late = threading.Event(), []

    def stop(ticks: int) -> None:
        if ticks == 3:
            server.shutdown()
            stopped.set()

    def look(ticks: int) -> None:
        if stopped.is_set():
            late.append(ticks)

    interval = sys.getswitchinterval()
    # So long that a step gives the interpreter up only where it blocks.
    sys.setswitchinterval(10)
    try:
        for _ in range(10):
            stopped.clear()
            envs = [Counted(stop), Counted(look), Counted(look)]
            server = rlmesh.EnvServer(envs, ":0/env")
            server.start()
            with pytest.raises(ConnectionError, match=r"went away|session closed"):
                Chunked().run(server.address, episodes=3, max_episode_steps=16)
            server.wait()
    finally:
        sys.setswitchinterval(interval)
    assert not late


def test_the_step_that_stops_its_server_is_answered() -> None:
    env = Counted(lambda _: server.shutdown())
    server = rlmesh.EnvServer(env, ":0/env")
    server.start()
    with rlmesh.RemoteEnv(server.address) as remote:
        remote.reset()
        observation = remote.step(np.zeros(1, np.float32))[0]
        assert np.asarray(observation)[0] == 1.0
        with pytest.raises(ConnectionError):
            remote.step(np.zeros(1, np.float32))

    server.wait()
    assert env.calls == ["reset", "step", "close"]


@pytest.mark.parametrize("serving", ["start", "serve"])
def test_wait_returns_only_once_the_env_has_closed(serving: str) -> None:
    closing, go = threading.Event(), threading.Event()

    class Slow(Counted):
        def close(self) -> None:
            closing.set()
            go.wait()
            super().close()

    env = Slow()
    server = rlmesh.EnvServer(env, ":0/env")
    threads = [threading.Thread(target=getattr(server, serving))]
    threads[0].start()
    with rlmesh.RemoteEnv(server.address) as remote:
        remote.reset()
    threads.append(threading.Thread(target=server.shutdown))
    threads[1].start()
    closing.wait()

    assert not server.wait(0)
    go.set()
    assert server.wait()
    assert env.calls == ["reset", "close"]
    for thread in threads:
        thread.join()
