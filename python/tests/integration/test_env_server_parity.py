from __future__ import annotations

import re
import threading

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
from live_support import wait_until

CLOSE_FAILED = (
    r"serve failed: close failed: boom \(test_env_server_parity\.py:\d+ in close\)"
)


class _Env:
    observation_space = gym.spaces.Discrete(4)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, close_error: Exception | None = None):
        self.close_error = close_error
        self.server: rlmesh.EnvServer | None = None

    def reset(self, *, seed=None, options=None):
        return 0, {}

    def step(self, action):
        if self.server is not None:
            self.server.shutdown()
        return 1, 0.0, False, False, {}

    def close(self):
        if self.close_error is not None:
            raise self.close_error


def test_a_failed_close_is_an_rlmesh_exception_with_the_serve_prefix():
    server = rlmesh.EnvServer(_Env(close_error=ValueError("boom")), ":0/env")
    server.start()
    with pytest.raises(rlmesh.RLMeshException) as raised:
        server.shutdown()
    assert re.fullmatch(CLOSE_FAILED, str(raised.value))


def test_a_foreground_serve_failure_has_the_serve_prefix(tmp_path, monkeypatch):
    ready = tmp_path / "ready.json"
    monkeypatch.setenv("RLMESH_READY_FILE", str(ready))
    server = rlmesh.EnvServer(_Env(close_error=ValueError("boom")), ":0/env")
    result: list[BaseException] = []

    def serve() -> None:
        try:
            server.serve()
        except BaseException as exc:
            result.append(exc)

    worker = threading.Thread(target=serve)
    worker.start()
    wait_until("the server to serve", lambda: ready.exists() or result)
    server.shutdown()
    worker.join(10)
    assert len(result) == 1
    assert isinstance(result[0], rlmesh.RLMeshException)
    assert re.fullmatch(CLOSE_FAILED, str(result[0]))


def test_shutdown_from_a_callback_under_start_only_triggers_the_drain():
    env = _Env()
    server = rlmesh.EnvServer(env, ":0/env")
    env.server = server
    server.start()
    remote = rlmesh.RemoteEnv(server.address)
    remote.reset(seed=0)
    remote.step(0)
    assert server.wait(10) is True
    remote.close()


class _Vector:
    num_envs = 2
    single_observation_space = gym.spaces.Discrete(4)
    single_action_space = gym.spaces.Discrete(2)

    def __init__(self):
        self.threads: list[int] = []

    def reset(self, *, seed=None, options=None):
        self.threads.append(threading.get_ident())
        return np.zeros(2, dtype=np.int64), {}

    def step(self, actions):
        self.threads.append(threading.get_ident())
        zeros = np.zeros(2, dtype=np.int64)
        return zeros, np.zeros(2), np.zeros(2, dtype=bool), np.zeros(2, dtype=bool), {}

    def close(self):
        self.threads.append(threading.get_ident())


def test_a_background_vector_env_runs_on_one_thread():
    env = _Vector()
    server = rlmesh.EnvServer(env, ":0/env")
    server.start()
    remote = rlmesh.RemoteVectorEnv(server.address)
    remote.reset(seed=[0, 1])
    for _ in range(5):
        remote.step([0, 1])
    remote.close()
    server.shutdown()
    assert len(env.threads) == 7
    assert len(set(env.threads)) == 1
    assert env.threads[0] != threading.get_ident()


def test_foreground_callback_shutdown_marks_stopped_before_serve_finishes():
    class Stops(_Env):
        def reset(self, *, seed=None, options=None):
            self.server.shutdown()
            assert self.server.wait(0) is True
            return 0, {}

    env = Stops()
    server = rlmesh.EnvServer(env, ":0/env")
    env.server = server
    worker = threading.Thread(target=server.serve)
    worker.start()
    remote = rlmesh.RemoteEnv(server.address)
    try:
        remote.reset()
    finally:
        remote.close()
        server.shutdown()
        worker.join(5)
    assert not worker.is_alive()
