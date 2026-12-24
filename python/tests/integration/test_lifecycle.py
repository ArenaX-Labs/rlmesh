from __future__ import annotations

import os
import re
import signal
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from live_support import wait_until

if TYPE_CHECKING:
    from rlmesh import EnvServer, ServeOptions
    from rlmesh._server import EnvLike as ServedEnv

    NumpyArray = np.ndarray[Any, Any]


class TinyEnv:
    def __init__(self) -> None:
        from rlmesh import spaces

        self.observation_space = spaces.Discrete(2)
        self.action_space = spaces.Discrete(2)
        self.close_calls = 0
        self.step_count = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ):
        self.step_count = 0
        return 0, {"seed": seed, "options": options}

    def step(self, action: object):
        self.step_count += 1
        return 1, 1.0, True, False, {"action": action}

    def close(self) -> None:
        self.close_calls += 1


class TinySpecEnv(TinyEnv):
    def __init__(self) -> None:
        super().__init__()
        self.spec = SimpleNamespace(id="TinySpecEnv-v0")


class FailingStepEnv(TinyEnv):
    def __init__(self) -> None:
        super().__init__()
        self.fail_with: BaseException | None = None

    def step(self, action: object):
        failure, self.fail_with = self.fail_with, None
        if failure is not None:
            raise failure
        self.step_count += 1
        return 1, 1.0, False, False, {}


class BlockingStepEnv(TinyEnv):
    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def step(self, action: object):
        self.entered.set()
        self.release.wait(10.0)
        return super().step(action)


class InfoKeyEnv(TinyEnv):
    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ):
        return 0, {"episode_ids": ["env-supplied"]}

    def step(self, action: object):
        return (
            1,
            1.0,
            True,
            False,
            {
                "episode_ids": ["env-supplied"],
                "completed_episodes": "env-value",
            },
        )


class RenderingEnv(TinyEnv):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.render_mode = "rgb_array"
        self._channels = channels

    def render(self) -> NumpyArray:
        if self._channels == 1:
            return np.arange(4 * 3, dtype=np.uint8).reshape(4, 3)
        return np.arange(4 * 3 * self._channels, dtype=np.uint8).reshape(
            4, 3, self._channels
        )


class TinyVectorEnv:
    def __init__(self) -> None:
        from rlmesh import spaces

        self.num_envs = 2
        self.single_observation_space = spaces.Discrete(2)
        self.single_action_space = spaces.Discrete(2)
        self.close_calls = 0

    def reset(
        self,
        *,
        seed: int | list[int] | None = None,
        options: dict[str, object] | None = None,
    ):
        return [0, 0], {"seed": seed, "options": options}

    def step(self, actions: object):
        return [1, 1], [1.0, 1.0], [True, True], [False, False], {"actions": actions}

    def close(self) -> None:
        self.close_calls += 1


class TinyOneVectorEnv:
    def __init__(self) -> None:
        from rlmesh import spaces

        self.num_envs = 1
        self.single_observation_space = spaces.Discrete(2)
        self.single_action_space = spaces.Discrete(2)
        self.close_calls = 0
        self.last_actions_shape: tuple[int, ...] | None = None

    def reset(
        self,
        *,
        seed: int | list[int] | None = None,
        options: dict[str, object] | None = None,
    ):
        return [0], {"seed": seed, "options": options}

    def step(self, actions: object):
        action_array = np.asarray(actions)
        self.last_actions_shape = action_array.shape
        return (
            [1],
            np.asarray([1.0], dtype=np.float64),
            np.asarray([False], dtype=np.bool_),
            np.asarray([False], dtype=np.bool_),
            {},
        )

    def close(self) -> None:
        self.close_calls += 1


class TinySpecVectorEnv(TinyVectorEnv):
    def __init__(self) -> None:
        super().__init__()
        self.spec = SimpleNamespace(id="TinySpecVectorEnv-v0")


class TinyBoxVectorEnv:
    def __init__(self) -> None:
        from rlmesh import spaces

        self.num_envs = 2
        self.single_observation_space = spaces.Box(
            -10.0,
            10.0,
            shape=(4,),
            dtype="float32",
        )
        self.single_action_space = spaces.Discrete(2)
        self.close_calls = 0
        self.last_actions_shape: tuple[int, ...] | None = None

    def reset(
        self,
        *,
        seed: int | list[int] | None = None,
        options: dict[str, object] | None = None,
    ):
        return np.zeros((2, 4), dtype=np.float32), {"seed": seed, "options": options}

    def step(self, actions: object):
        action_array = np.asarray(actions)
        self.last_actions_shape = action_array.shape
        return (
            np.ones((2, 4), dtype=np.float32),
            np.asarray([1.0, 2.0], dtype=np.float64),
            np.asarray([False, True], dtype=np.bool_),
            np.asarray([False, False], dtype=np.bool_),
            {"actions": action_array},
        )

    def close(self) -> None:
        self.close_calls += 1


class TinyLegacyGymEnv:
    def __init__(self, *, time_limit: bool = False) -> None:
        from rlmesh import spaces

        self.observation_space = spaces.Discrete(2)
        self.action_space = spaces.Discrete(2)
        self.close_calls = 0
        self.time_limit = time_limit

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ):
        return 0

    def step(self, action: object):
        info = {"action": action}
        if self.time_limit:
            info["TimeLimit.truncated"] = True
        return 1, 1.0, True, info

    def close(self) -> None:
        self.close_calls += 1


class TinyLegacyGymVectorEnv:
    def __init__(self) -> None:
        from rlmesh import spaces

        self.num_envs = 2
        self.single_observation_space = spaces.Discrete(2)
        self.single_action_space = spaces.Discrete(2)
        self.close_calls = 0

    def reset(
        self,
        *,
        seed: int | list[int] | None = None,
        options: dict[str, object] | None = None,
    ):
        return [0, 0]

    def step(self, actions: object):
        return (
            [1, 1],
            [1.0, 1.0],
            [True, True],
            {"TimeLimit.truncated": [True, False], "actions": actions},
        )

    def close(self) -> None:
        self.close_calls += 1


def env_server(env: object, options: ServeOptions | None = None) -> EnvServer:
    import rlmesh

    return rlmesh.EnvServer(cast("ServedEnv", env), ":0/env", options=options)


def test_remote_close_detaches_without_stopping_endpoint() -> None:
    import rlmesh

    env = TinyEnv()
    server = env_server(env)
    server.start()
    try:
        remote = rlmesh.RemoteEnv(server.address)
        with pytest.raises(AttributeError, match="shutdown"):
            remote.shutdown("an owner shutdown")
        remote.close()

        assert env.close_calls == 0

        second = rlmesh.RemoteEnv(server.address)
        try:
            observation, info = second.reset(seed=123)
            assert observation == 0
            assert info["seed"] == 123
        finally:
            second.close()
    finally:
        server.shutdown()

    assert env.close_calls == 1


def test_remote_space_properties_load_from_contract() -> None:
    import rlmesh
    from rlmesh import spaces

    env = TinyEnv()
    server = env_server(env)
    server.start()
    try:
        remote = rlmesh.RemoteEnv(server.address)
        try:
            assert isinstance(remote.observation_space, spaces.Discrete)
            assert remote.observation_space.n == 2
            assert isinstance(remote.action_space, spaces.Discrete)
            assert remote.action_space.n == 2
        finally:
            remote.close()
    finally:
        server.shutdown()


def test_env_server_shutdown_is_idempotent_and_closes_env() -> None:
    env = TinyEnv()
    server = env_server(env)
    server.start()
    server.shutdown()
    server.shutdown()

    assert env.close_calls == 1


def test_a_with_block_stops_its_env_server() -> None:
    env = TinyEnv()
    with env_server(env) as server:
        server.start()

    assert server.wait(0) is True
    assert env.close_calls == 1


def test_env_server_shutdown_before_start_closes_env_once() -> None:
    env = TinyEnv()
    server = env_server(env)
    server.shutdown()
    server.shutdown()

    assert env.close_calls == 1


def test_env_server_exposes_env_contract_before_and_after_lifecycle() -> None:
    from rlmesh.specs import EnvContract

    env = TinySpecEnv()
    server = env_server(env)

    try:
        assert isinstance(server.env_contract, EnvContract)
        assert isinstance(server.env_contract, EnvContract)
        assert server.env_contract.id == "TinySpecEnv-v0"
        assert server.env_contract.id == "TinySpecEnv-v0"

        server.start()
        server.shutdown()

        assert server.env_contract.id == "TinySpecEnv-v0"
        assert server.env_contract.id == "TinySpecEnv-v0"
    finally:
        server.shutdown()

    assert env.close_calls == 1


@pytest.mark.parametrize("spec_id", [None, 123, object()])
def test_env_contract_id_falls_back_for_non_string_spec_id(spec_id: object) -> None:
    env = TinyEnv()
    env.spec = SimpleNamespace(id=spec_id)  # type: ignore[attr-defined]
    server = env_server(env)
    try:
        assert server.env_contract.id == "UnknownEnv-v1"
    finally:
        server.shutdown()


def test_env_server_vector_contract_reports_num_envs() -> None:
    env = TinySpecVectorEnv()
    server = env_server(env)
    try:
        assert server.env_contract.id == "TinySpecVectorEnv-v0"
        assert server.env_contract.num_envs == 2
        assert server.env_contract.num_envs == 2
    finally:
        server.shutdown()

    assert env.close_calls == 1


def test_env_server_wait_timeout_returns_false_while_running() -> None:
    env = TinyEnv()
    server = env_server(env)
    server.start()
    try:
        assert server.wait(0.01) is False
    finally:
        server.shutdown()

    assert env.close_calls == 1


@pytest.mark.parametrize(
    ("channels", "expected_shape"),
    [(3, (4, 3, 3)), (4, (4, 3, 4)), (1, (4, 3))],
)
def test_remote_render_preserves_source_channel_count(
    channels: int, expected_shape: tuple[int, ...]
) -> None:
    import rlmesh

    env = RenderingEnv(channels)
    server = env_server(env)
    server.start()
    try:
        remote = rlmesh.RemoteEnv(server.address)
        try:
            remote.reset(seed=0)
            frame = remote.render()
            assert frame is not None
            array = np.asarray(frame)
            assert array.shape == expected_shape
            assert array.dtype == np.uint8
        finally:
            remote.close()
    finally:
        server.shutdown()


def test_client_logs_a_shadowed_runtime_info_key_to_stderr(
    capfd: pytest.CaptureFixture[str],
) -> None:
    from rlmesh._rlmesh import PyEnvClient

    env = InfoKeyEnv()
    server = env_server(env)
    server.start()
    try:
        client = PyEnvClient(server.address)
        try:
            client.reset()
            client.step(0)
        finally:
            client.close()
    finally:
        server.shutdown()

    assert "shadows the runtime-reserved info key" in capfd.readouterr().err


def test_client_constructor_default_timeout_applies() -> None:
    from rlmesh._rlmesh import PyEnvClient

    env = BlockingStepEnv()
    server = env_server(env)
    server.start()
    try:
        client = PyEnvClient(server.address, request_timeout_seconds=0.9)
        try:
            client.reset()
            with pytest.raises(
                TimeoutError, match=r"^operation timed out after 900ms waiting for "
            ):
                client.step(0)
        finally:
            env.release.set()
            client.close()
    finally:
        server.shutdown()


def test_recoverable_env_error_keeps_the_session() -> None:
    import rlmesh

    env = FailingStepEnv()
    server = env_server(env)
    server.start()
    try:
        remote = rlmesh.RemoteEnv(server.address)
        remote.reset(seed=0)

        env.fail_with = rlmesh.RecoverableEnvironmentException("solver hiccup")
        with pytest.raises(
            rlmesh.RecoverableEnvironmentException, match="solver hiccup"
        ) as recoverable:
            remote.step(0)
        assert recoverable.value.is_recoverable is True
        assert recoverable.value.code == "INTERNAL"
        assert re.fullmatch(
            r"\[INTERNAL\] step failed: solver hiccup \(test_lifecycle\.py:\d+ in step\)",
            str(recoverable.value),
        )
        remote.step(0)

        env.fail_with = RuntimeError("solver diverged")
        with pytest.raises(
            rlmesh.EnvironmentException, match="solver diverged"
        ) as fatal:
            remote.step(0)
        assert fatal.value.is_recoverable is False
        assert not isinstance(fatal.value, rlmesh.RecoverableEnvironmentException)

        remote.reset(seed=1)
        remote.step(0)
        assert env.step_count == 1
        remote.close()
    finally:
        server.shutdown()


def test_model_exception_raised_in_an_env_is_not_recoverable() -> None:
    import rlmesh

    env = FailingStepEnv()
    server = env_server(env)
    server.start()
    try:
        remote = rlmesh.RemoteEnv(server.address)
        remote.reset(seed=0)
        env.fail_with = rlmesh.ModelException("not an env failure", is_recoverable=True)
        with pytest.raises(
            rlmesh.EnvironmentException, match="not an env failure"
        ) as fatal:
            remote.step(0)
        assert fatal.value.is_recoverable is False
        assert not isinstance(fatal.value, rlmesh.RecoverableEnvironmentException)
        remote.close()
    finally:
        server.shutdown()


def test_close_is_best_effort_when_the_peer_is_already_gone() -> None:
    import rlmesh

    server = env_server(TinyEnv())
    server.start()
    remote = rlmesh.RemoteEnv(server.address)
    remote.reset(seed=0)
    server.shutdown()

    def noticed() -> bool:
        try:
            remote.step(0)
        except ConnectionError:
            return True
        return False

    wait_until("the client to notice the shut-down server", noticed, interval=0.05)

    remote.close()


def test_concurrent_client_calls_name_the_single_caller_rule() -> None:
    import rlmesh

    env = BlockingStepEnv()
    server = env_server(env)
    server.start()
    try:
        remote = rlmesh.RemoteEnv(server.address)
        remote.reset(seed=0)
        worker = threading.Thread(target=lambda: remote.step(0))
        worker.start()
        try:
            assert env.entered.wait(5.0), "the background step never reached the env"
            with pytest.raises(RuntimeError, match="one caller at a time"):
                remote.step(1)
        finally:
            env.release.set()
            worker.join(10.0)
        remote.close()
    finally:
        server.shutdown()


def test_a_step_that_timed_out_is_not_followed_by_another_until_a_reset() -> None:
    import rlmesh

    class CountingEnv(BlockingStepEnv):
        calls = 0

        def step(self, action: object):
            self.calls += 1
            return super().step(action)

    env = CountingEnv()
    server = env_server(env)
    server.start()
    try:
        remote = rlmesh.RemoteEnv(server.address, request_timeout_seconds=0.5)
        remote.reset(seed=0)
        with pytest.raises(TimeoutError, match=r"may have run, so reset the env"):
            remote.step(0)
        for _ in range(2):
            with pytest.raises(RuntimeError, match=r"needs a reset before it can step"):
                remote.step(0)
        env.release.set()
        assert remote.reset(seed=7)[1]["seed"] == 7
        assert env.calls == 1
        assert remote.step(0)[0] == 1
        assert env.calls == 2
        remote.close()
    finally:
        env.release.set()
        server.shutdown()


@pytest.mark.parametrize("lanes", [1, 2])
def test_an_interrupt_that_loses_a_steps_answer_needs_a_reset(lanes: int) -> None:
    import rlmesh

    class InterruptedEnv(TinyEnv):
        def step(self, action: object):
            if self.step_count == 0:
                signal.raise_signal(signal.SIGINT)
            return super().step(action)

    env: Any = InterruptedEnv()
    server = env_server(env if lanes == 1 else [env, TinyEnv()])
    server.start()
    try:
        if lanes == 1:
            remote: Any = rlmesh.RemoteEnv(server.address)
            action: Any = 0
        else:
            remote = rlmesh.RemoteVectorEnv(server.address)
            action = [0, 0]
        remote.reset(seed=0)
        with pytest.raises(KeyboardInterrupt):
            remote.step(action)
        with pytest.raises(RuntimeError, match=r"needs a reset before it can step"):
            remote.step(action)
        assert env.step_count == 1
        remote.reset(seed=0)
        remote.close()
    finally:
        server.shutdown()


_FORKS = """
import os, signal, sys, rlmesh
remote = rlmesh.RemoteEnv(sys.argv[1])
remote.reset(seed=0)
child = os.fork()
if child == 0:
    signal.alarm(20)  # a call that waits instead ends the child by this signal
    for call in (lambda: remote.step(0), remote.reset, remote.render):
        try:
            call()
        except RuntimeError as refused:
            print(refused, flush=True)
    remote.close()
    sys.exit(0)
print("child ended with", os.waitpid(child, 0)[1], flush=True)
print("parent stepped to", remote.step(0)[0], flush=True)
remote.close()
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork (POSIX)")
def test_a_forked_child_neither_uses_nor_ends_its_parents_connection() -> None:
    import subprocess
    import sys

    server = env_server(TinyEnv())
    server.start()
    try:
        ran = subprocess.run(
            [sys.executable, "-c", _FORKS, server.address],
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        server.shutdown()
    *refusals, ended, stepped = ran.stdout.splitlines()
    assert (ended, stepped) == ("child ended with 0", "parent stepped to 1"), ran
    assert len(refusals) == 3, ran
    for refusal in refusals:
        assert refusal.startswith("this RemoteEnv belongs to the process"), refusal
        assert "spawn or forkserver" in refusal, refusal


_FORKS_AFTER = """
import os, signal, sys, rlmesh
from rlmesh import spaces

class Env:
    observation_space = action_space = spaces.Discrete(2)
    def reset(self, *, seed=None, options=None):
        return 0, {}
    def step(self, action):
        return 1, 1.0, True, False, {}
    def close(self):
        pass

def run():
    assert rlmesh.Model(lambda _: 0).run(Env(), episodes=2).num_episodes == 2

def bind():
    with rlmesh.Model(lambda _: 0).bind(Env()) as binding:
        binding.reset()
        assert binding.step()[1] == 1.0

def connect():
    remote = rlmesh.RemoteEnv(sys.argv[3])
    remote.reset()
    remote.close()

before, after = globals()[sys.argv[1]], globals()[sys.argv[2]]
before()
child = os.fork()
if child == 0:
    signal.alarm(20)  # one that waits for ever ends the child by this signal
    after()
    grandchild = os.fork()
    if grandchild == 0:
        run()
        os._exit(0)
    os._exit(os.waitpid(grandchild, 0)[1])
print("child ended with", os.waitpid(child, 0)[1], flush=True)
before()
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork (POSIX)")
@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("run", "run"),
        ("run", "bind"),
        ("run", "connect"),
        ("bind", "run"),
        ("connect", "run"),
        ("connect", "bind"),
    ],
)
def test_a_forked_child_runs_models_whatever_its_parent_ran(
    before: str, after: str
) -> None:
    import subprocess
    import sys

    server = env_server(TinyEnv())
    server.start()
    try:
        ran = subprocess.run(
            [sys.executable, "-c", _FORKS_AFTER, before, after, server.address],
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        server.shutdown()
    assert (ran.returncode, ran.stdout) == (0, "child ended with 0\n"), ran


_FORKS_WITH_ITS_MODEL = """
import os, signal, sys, threading, time
import gymnasium as gym, numpy as np, rlmesh, rlmesh.numpy

class Env(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (1,), np.float32)
    action_space = gym.spaces.Discrete(2)
    def reset(self, **_):
        return np.zeros(1, np.float32), {}
    def step(self, action):
        return np.zeros(1, np.float32), 1.0, True, False, {}

in_predict, go = threading.Event(), threading.Event()

class Waits(rlmesh.numpy.Model):
    def predict(self, observation):
        if os.getpid() == parent:
            in_predict.set()
            go.wait(30)
        return 0

class Overlaps(rlmesh.numpy.Model):
    concurrency = 2
    def predict(self, observation):
        return np.int64(0)

class Asynchronous(rlmesh.numpy.Model):
    async def predict(self, observation):
        return np.int64(0)

class Prepares(rlmesh.numpy.Model):
    def preprocess(self, observation, *_):
        if os.getpid() == parent:
            in_predict.set()
            go.wait(30)
        return observation
    def predict(self, observation, *_):
        return 0

def run(model):
    lanes = gym.vector.SyncVectorEnv([Env, Env])
    assert model.run(lanes, episodes=2).num_episodes == 2

def run_one(model):
    assert model.run(Env(), episodes=1).num_episodes == 1

def bind(model):
    with model.bind(Env()) as binding:
        binding.reset()
        assert binding.step()[1] == 1.0

def close(model):
    model.close()

parent = os.getpid()
kind, use = globals()[sys.argv[1]], globals()[sys.argv[2]]
model = kind()
if kind in (Waits, Prepares):
    busy = threading.Thread(target=lambda: model.run(Env(), episodes=1))
    busy.start()
    assert in_predict.wait(20)
else:
    run(model)
child = os.fork()
if child == 0:
    signal.alarm(20)  # one that waits for ever ends the child by this signal
    use(model)
    sys.exit(0)
print("child ended with", os.waitpid(child, 0)[1], flush=True)
go.set()
if kind in (Waits, Prepares):
    busy.join()
model.run(Env(), episodes=1)
print("parent goes on", flush=True)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork (POSIX)")
@pytest.mark.parametrize("use", ["run", "bind", "close"])
@pytest.mark.parametrize("model", ["Overlaps", "Asynchronous", "Waits", "Prepares"])
def test_a_forked_child_uses_its_parents_model(model: str, use: str) -> None:
    import subprocess
    import sys

    if use == "run" and model in {"Waits", "Prepares"}:
        use = "run_one"
    ran = subprocess.run(
        [sys.executable, "-c", _FORKS_WITH_ITS_MODEL, model, use],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert ran.stdout.splitlines() == ["child ended with 0", "parent goes on"], ran


_FORKS_IN_A_FIRST_RUN = """
import importlib.abc, importlib.util, os, signal, sys, threading, time, rlmesh
from rlmesh import spaces

class Env:
    observation_space = action_space = spaces.Discrete(2)
    def reset(self, *, seed=None, options=None):
        return 0, {}
    def step(self, action):
        return 1, 1.0, True, False, {}
    def close(self):
        pass

started = threading.Event()

class Slowly(importlib.abc.MetaPathFinder):
    # The first import of ours that a model needs takes its time.
    def find_spec(self, name, path, target=None):
        if not name.startswith("rlmesh.") or started.is_set():
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        run_it = spec.loader.exec_module
        def slowly(module):
            started.set()
            time.sleep(0.5)
            run_it(module)
        spec.loader.exec_module = slowly
        return spec

def run():
    assert rlmesh.Model(lambda _: 0).run(Env(), episodes=2).num_episodes == 2

sys.meta_path.insert(0, Slowly())
first = threading.Thread(target=run)
first.start()
assert started.wait(20)
child = os.fork()
if child == 0:
    signal.alarm(20)  # one that waits for ever ends the child by this signal
    run()
    os._exit(0)
print("child ended with", os.waitpid(child, 0)[1], flush=True)
first.join()
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork (POSIX)")
def test_a_fork_during_the_first_run_waits_for_its_imports() -> None:
    import subprocess
    import sys

    ran = subprocess.run(
        [sys.executable, "-c", _FORKS_IN_A_FIRST_RUN],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert (ran.returncode, ran.stdout) == (0, "child ended with 0\n"), ran


_FORKS_WITH_A_LOCK = """
import importlib, importlib.machinery, logging, os, signal, sys, threading, rlmesh
from rlmesh import _exit

_exit._IMPORTS_S = 0.3
held = logging._lock if sys.argv[1] == "logging's lock" else threading.Lock()
began = threading.Event()

class Wants:
    def find_spec(self, name, path=None, target=None):
        return importlib.machinery.ModuleSpec(name, self) if name == "rlmesh.wants" else None
    def create_module(self, spec):
        return None
    def exec_module(self, module):
        began.set()
        with held:
            pass

sys.meta_path.insert(0, Wants())
signal.alarm(20)  # ends a fork that waits for ever
with held:
    wants = threading.Thread(target=importlib.import_module, args=("rlmesh.wants",))
    wants.start()
    assert began.wait(20)
    child = os.fork()
    if child == 0:
        os._exit(0)
wants.join()
print("child ended with", os.waitpid(child, 0)[1], flush=True)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork (POSIX)")
@pytest.mark.parametrize("lock", ["the program's lock", "logging's lock"])
def test_a_fork_ends_though_an_import_wants_a_lock_of_the_forking_thread(
    lock: str,
) -> None:
    import subprocess
    import sys

    ran = subprocess.run(
        [sys.executable, "-c", _FORKS_WITH_A_LOCK, lock],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert (ran.returncode, ran.stdout) == (0, "child ended with 0\n"), ran


_FORKS_AND_IS_TOLD_TO_END = """
import importlib, importlib.machinery, os, signal, sys, threading, rlmesh
from rlmesh import _exit

began, ends, told = threading.Event(), threading.Event(), []

class Slow:
    def find_spec(self, name, path=None, target=None):
        return importlib.machinery.ModuleSpec(name, self) if name == "rlmesh.slow" else None
    def create_module(self, spec):
        return None
    def exec_module(self, module):
        began.set()
        ends.wait(20)

def is_ours(name, is_ours=_exit._is_ours):
    if told:
        ends.set()
    else:
        told.append(True)
        signal.raise_signal(getattr(signal, sys.argv[1]))
    return is_ours(name)

sys.meta_path.insert(0, Slow())
for name in ("SIGUSR1", "SIGTERM"):
    signal.signal(getattr(signal, name), lambda *_: sys.exit(7))
os.register_at_fork(after_in_parent=lambda: [name for name in "a later hook"])
# A robot's loop in another thread sends this one too.
os.register_at_fork(after_in_parent=lambda: signal.raise_signal(signal.SIGURG))
threading.Thread(target=importlib.import_module, args=("rlmesh.slow",)).start()
assert began.wait(20)
_exit._is_ours = is_ours
signal.alarm(20)  # ends a fork that waits for ever
try:
    child = os.fork()
    if child == 0:
        signal.alarm(20)
        importlib.import_module("rlmesh.slow")
        os._exit(0)
    for _ in range(1000):
        threading.Event().wait(0.02)
    print("not told", flush=True)
except BaseException as error:
    print(repr(error), flush=True)
print("child ended with", os.wait()[1], flush=True)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork (POSIX)")
@pytest.mark.parametrize(
    ("signum", "raised"),
    [
        ("SIGINT", "KeyboardInterrupt()"),
        ("SIGUSR1", "SystemExit(7)"),
        ("SIGTERM", "SystemExit(7)"),
    ],
)
def test_a_signal_while_a_fork_waits_for_an_import_is_raised_after_the_fork(
    signum: str, raised: str
) -> None:
    import subprocess
    import sys

    ran = subprocess.run(
        [sys.executable, "-c", _FORKS_AND_IS_TOLD_TO_END, signum],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert ran.stdout == f"{raised}\nchild ended with 0\n", ran
    assert "Exception ignored" not in ran.stderr


@pytest.mark.skipif(not hasattr(signal, "SIGURG"), reason="needs SIGURG (POSIX)")
def test_an_exit_kept_in_a_hook_outlives_the_programs_own_handler() -> None:
    from rlmesh import _exit

    def own(*_: object) -> None:
        pass

    def hook() -> None:
        _exit.raise_after_hook(SystemExit(7))
        signal.signal(signal.SIGURG, own)

    before = signal.getsignal(signal.SIGURG)
    try:
        with pytest.raises(SystemExit):
            hook()
            for _ in range(1000):
                threading.Event().wait(0.01)
        assert signal.getsignal(signal.SIGURG) is own
    finally:
        signal.signal(signal.SIGURG, before)


def test_of_two_signals_in_one_fork_the_exit_is_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rlmesh import _exit

    exits, told = SystemExit(7), list[BaseException]()
    monkeypatch.setattr(_exit, "_raised", [KeyboardInterrupt(), exits])
    monkeypatch.setattr(_exit, "raise_after_hook", told.append)
    _exit._after_fork()
    _exit._after_fork()
    assert told == [exits]


_FORKS_AFTER_A_RUN_ELSEWHERE = """
import os, signal, sys, rlmesh

def run():
    rlmesh.Model(lambda _: 0).run(sys.argv[1], episodes=1, max_episode_steps=1)

run()
child = os.fork()
if child == 0:
    signal.alarm(20)
    try:
        run()
    except RuntimeError as refused:
        print(refused, flush=True)
    os._exit(0)
assert os.waitpid(child, 0)[1] == 0
run()
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork (POSIX)")
def test_a_forked_child_is_told_why_it_cannot_run_against_a_served_env() -> None:
    import subprocess
    import sys

    server = env_server(TinyEnv())
    server.start()
    try:
        ran = subprocess.run(
            [sys.executable, "-c", _FORKS_AFTER_A_RUN_ELSEWHERE, server.address],
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        server.shutdown()
    assert ran.returncode == 0, ran
    assert "cannot connect from a process forked" in ran.stdout, ran
    assert "spawn or forkserver" in ran.stdout, ran


_FORKS_WHILE_SERVING = """
import os, signal, sys, rlmesh
from rlmesh import spaces

class Env:
    observation_space = action_space = spaces.Discrete(2)
    def reset(self, *, seed=None, options=None):
        return 0, {}
    def step(self, action):
        return 1, 1.0, False, False, {}
    def close(self):
        pass

server = rlmesh.EnvServer(Env(), ":0/env")
if sys.argv[1] == "started":
    server.start()
child = os.fork()
if child == 0:
    signal.alarm(20)
    if sys.argv[2] == "shuts down":
        server.shutdown()
    if sys.argv[2] == "serves":
        for call in (server.start, server.serve, server.wait):
            try:
                call()
                os._exit(3)
            except RuntimeError as refused:
                if "this EnvServer belongs to the process" not in str(refused):
                    os._exit(4)
    sys.exit(0)
print("child ended with", os.waitpid(child, 0)[1], flush=True)
if sys.argv[1] != "started":
    server.start()
remote = rlmesh.RemoteEnv(server.address)
remote.reset()
print("parent serves", remote.step(0)[0], flush=True)
remote.close()
server.shutdown()
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork (POSIX)")
@pytest.mark.parametrize("child", ["exits", "shuts down", "serves"])
@pytest.mark.parametrize("server", ["started", "bound"])
def test_a_forked_child_exits_and_leaves_its_parents_server_running(
    server: str, child: str
) -> None:
    import subprocess
    import sys

    ran = subprocess.run(
        [sys.executable, "-c", _FORKS_WHILE_SERVING, server, child],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert ran.stdout.splitlines() == ["child ended with 0", "parent serves 1"], ran


@pytest.mark.parametrize("silent", ["env", "model"])
def test_an_interrupt_ends_a_run_that_waits_for_a_server_that_never_answers(
    silent: str,
) -> None:
    import socket

    import rlmesh.numpy

    class One(rlmesh.numpy.Model):
        def predict(self, observation: object) -> int:
            return 0

    server = env_server(TinyEnv())
    server.start()
    key = server.address.split("#")[1].split("/")[0]
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
        address = f"127.0.0.1:{port}#{key}/{silent}"

        def interrupt() -> None:
            listener.accept()
            signal.raise_signal(signal.SIGINT)

        dialled = threading.Thread(target=interrupt, daemon=True)
        dialled.start()
        try:
            # A signal seen only after the run gave up is a plain KeyboardInterrupt.
            with pytest.raises(rlmesh.Interrupted):
                if silent == "env":
                    One().run(address, episodes=1)
                else:
                    rlmesh.numpy.Model(address).run(server.address, episodes=1)
        finally:
            server.shutdown()


_FORKS_WITH_A_MODEL = """
import os, signal, sys, threading, rlmesh.numpy
from live_support import wait_until

class One(rlmesh.numpy.Model):
    def predict(self, observation):
        return 0

env, held = sys.argv[1:]
model = One()
if held == "serving":
    ports = []
    rlmesh._rlmesh.set_ready_hook(lambda ready: ports.append(ready["port"]))
    serve = threading.Thread(
        target=model.serve, args=("127.0.0.1:0",), kwargs={"name": "one"}
    )
    serve.start()
    wait_until("the model to serve", lambda: ports)
    address = f"127.0.0.1:{ports[0]}/one"
    rlmesh.numpy.Model(address).run(env, episodes=1)
else:
    binding = model.bind(env)
    binding.reset()
child = os.fork()
if child == 0:
    signal.alarm(20)
    if held == "closes":
        binding.close()
    sys.exit(0)
print("child ended with", os.waitpid(child, 0)[1], flush=True)
if held == "serving":
    rlmesh.numpy.Model(address).run(env, episodes=1)
    model.close()
    serve.join()
else:
    binding.step()
    binding.close()
print("parent went on", flush=True)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork (POSIX)")
@pytest.mark.parametrize("held", ["serving", "bound", "closes"])
def test_a_forked_child_exits_while_its_parent_serves_or_binds_a_model(
    held: str,
) -> None:
    import subprocess
    import sys

    server = env_server(TinyEnv())
    server.start()
    try:
        ran = subprocess.run(
            [
                sys.executable,
                "-c",
                _FORKS_WITH_A_MODEL,
                server.address,
                held,
            ],
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        server.shutdown()
    assert ran.stdout.splitlines() == ["child ended with 0", "parent went on"], ran


def test_a_server_that_never_started_closes_every_copy_whatever_one_does() -> None:
    class Balks(TinyEnv):
        def close(self) -> None:
            super().close()
            raise RuntimeError("no")

    copies = [Balks(), TinyEnv(), TinyEnv()]
    server = env_server(copies)
    with pytest.raises(Exception, match="no"):
        server.shutdown()
    assert [copy.close_calls for copy in copies] == [1, 1, 1]


def test_client_rejects_invalid_timeout() -> None:
    from rlmesh._rlmesh import PyEnvClient

    env = TinyEnv()
    server = env_server(env)
    server.start()
    try:
        with pytest.raises(ValueError):
            PyEnvClient(server.address, request_timeout_seconds=float("nan"))
    finally:
        server.shutdown()


def test_background_server_survives_unrelated_sigint() -> None:
    import signal as signal_module

    import rlmesh

    if not hasattr(signal_module, "SIGINT"):
        pytest.skip("SIGINT not available on this platform")

    env = TinyEnv()
    server = env_server(env)

    handled = threading.Event()
    previous_handler = signal_module.getsignal(signal_module.SIGINT)
    signal_module.signal(signal_module.SIGINT, lambda *_: handled.set())
    try:
        server.start()
        try:
            remote = rlmesh.RemoteEnv(server.address)
            remote.close()

            # Not os.kill: a starting thread may take the signal, and Python then wakes no main thread.
            signal_module.raise_signal(signal_module.SIGINT)
            assert handled.wait(10), "the SIGINT never reached its handler"

            survivor = rlmesh.RemoteEnv(server.address)
            try:
                observation, _ = survivor.reset(seed=7)
                assert observation == 0
            finally:
                survivor.close()
            assert server.wait(0.01) is False
        finally:
            server.shutdown()
    finally:
        signal_module.signal(signal_module.SIGINT, previous_handler)

    assert env.close_calls == 1


def test_env_server_wait_after_shutdown_returns_true() -> None:
    env = TinyEnv()
    server = env_server(env)
    server.start()
    server.shutdown()

    assert server.wait(0) is True
    assert env.close_calls == 1


def test_env_server_wait_before_start_raises() -> None:
    env = TinyEnv()
    server = env_server(env)
    try:
        with pytest.raises(RuntimeError, match="before start"):
            server.wait(0)
    finally:
        server.shutdown()

    assert env.close_calls == 1


@pytest.mark.parametrize("timeout", [-1.0, float("nan"), float("inf")])
def test_env_server_wait_rejects_invalid_timeout(timeout: float) -> None:
    env = TinyEnv()
    server = env_server(env)
    try:
        with pytest.raises(ValueError, match="timeout"):
            server.wait(timeout)
    finally:
        server.shutdown()

    assert env.close_calls == 1


def test_remote_vector_close_detaches_without_stopping_endpoint() -> None:
    import rlmesh

    env = TinyVectorEnv()
    server = env_server(env)
    server.start()
    try:
        remote = rlmesh.RemoteVectorEnv(server.address)
        with pytest.raises(AttributeError, match="shutdown"):
            remote.shutdown("an owner shutdown")
        remote.close()

        assert env.close_calls == 0

        second = rlmesh.RemoteVectorEnv(server.address)
        try:
            _observations, info = second.reset(seed=[1, 2])
            assert info["seed"] == [1, 2]
        finally:
            second.close()
    finally:
        server.shutdown()

    assert env.close_calls == 1


def test_env_server_serves_one_env_vector_shape_as_scalar() -> None:
    import rlmesh
    from rlmesh.numpy import RemoteEnv

    env = TinyOneVectorEnv()
    server = rlmesh.EnvServer(env, ":0/env")
    server.start()
    try:
        client = RemoteEnv(server.address)
        assert client.env_contract.num_envs == 1
        client.reset(seed=0)
        client.step(1)
        assert env.last_actions_shape == (1,)
        client.close()
    finally:
        server.shutdown()


def test_env_server_asserts_the_expected_contract_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rlmesh
    from rlmesh.adapters import ENV_BRANCH_METADATA_KEY

    env = TinyEnv()
    env.metadata = {ENV_BRANCH_METADATA_KEY: {"action_type": "abs"}}  # type: ignore[attr-defined]

    monkeypatch.setenv("RLMESH_EXPECTED_ENV_BRANCH", '{"action_type": "abs"}')
    server = rlmesh.EnvServer(env, ":0/env")
    server.shutdown()

    monkeypatch.setenv("RLMESH_EXPECTED_ENV_BRANCH", '{"action_type": "delta"}')
    with pytest.raises(ValueError, match="different contracts"):
        rlmesh.EnvServer(env, ":0/env")

    plain = TinyEnv()
    with pytest.raises(ValueError, match="published null"):
        rlmesh.EnvServer(plain, ":0/env")

    monkeypatch.delenv("RLMESH_EXPECTED_ENV_BRANCH")
    rlmesh.EnvServer(plain, ":0/env").shutdown()


def test_remote_vector_space_properties_load_from_contract() -> None:
    import rlmesh
    from rlmesh import spaces

    env = TinyVectorEnv()
    server = env_server(env)
    server.start()
    try:
        remote = rlmesh.RemoteVectorEnv(server.address)
        try:
            assert isinstance(remote.single_observation_space, spaces.Discrete)
            assert remote.single_observation_space.n == 2
            assert remote.observation_space is remote.single_observation_space
            assert isinstance(remote.single_action_space, spaces.Discrete)
            assert remote.single_action_space.n == 2
            assert remote.action_space is remote.single_action_space
        finally:
            remote.close()
    finally:
        server.shutdown()


def test_numpy_remote_vector_step_accepts_ndarray_action_batch() -> None:
    from rlmesh import numpy as rlmesh_numpy

    env = TinyBoxVectorEnv()
    server = env_server(env)
    server.start()
    try:
        remote = rlmesh_numpy.RemoteVectorEnv(server.address)
        try:
            observations, info = remote.reset(seed=[1, 2])
            assert isinstance(observations, np.ndarray)
            observation_array = cast("NumpyArray", observations)
            assert observation_array.shape == (2, 4)
            assert np.asarray(info["seed"]).tolist() == [1, 2]

            actions = np.zeros(2, dtype=np.int64)
            observations, rewards, terminated, truncated, info = remote.step(actions)

            assert isinstance(observations, np.ndarray)
            observation_array = cast("NumpyArray", observations)
            assert observation_array.shape == (2, 4)
            np.testing.assert_array_equal(rewards, np.asarray([1.0, 2.0]))
            np.testing.assert_array_equal(terminated, np.asarray([False, True]))
            np.testing.assert_array_equal(truncated, np.asarray([False, False]))
            assert np.asarray(info["actions"]).tolist() == [0, 0]
            assert env.last_actions_shape == (2,)
        finally:
            remote.close()
    finally:
        server.shutdown()


def test_legacy_gym_single_reset_and_step_shapes_are_normalized() -> None:
    import rlmesh

    env = TinyLegacyGymEnv(time_limit=True)
    server = env_server(env)
    server.start()
    try:
        remote = rlmesh.RemoteEnv(server.address)
        try:
            observation, info = remote.reset(seed=123)
            assert observation == 0
            episode_ids = info["episode_ids"]
            assert isinstance(episode_ids, list)
            assert len(episode_ids) == 1

            observation, reward, terminated, truncated, info = remote.step(0)
            assert observation == 1
            assert reward == 1.0
            assert terminated is False
            assert truncated is True
            assert info["TimeLimit.truncated"] is True
        finally:
            remote.close()
    finally:
        server.shutdown()


def test_legacy_gym_single_done_without_time_limit_is_terminated() -> None:
    import rlmesh

    env = TinyLegacyGymEnv(time_limit=False)
    server = env_server(env)
    server.start()
    try:
        remote = rlmesh.RemoteEnv(server.address)
        try:
            _observation, _info = remote.reset()
            _observation, _reward, terminated, truncated, _info = remote.step(0)
            assert terminated is True
            assert truncated is False
        finally:
            remote.close()
    finally:
        server.shutdown()


def test_legacy_gym_vector_reset_and_step_shapes_are_normalized() -> None:
    import rlmesh
    from rlmesh import numpy as rlmesh_numpy

    env = TinyLegacyGymVectorEnv()
    server = env_server(env)
    server.start()
    try:
        remote = rlmesh.RemoteVectorEnv(server.address)
        try:
            observations, info = remote.reset(seed=[1, 2])
            assert observations == [0, 0]
            episode_ids = info["episode_ids"]
            assert isinstance(episode_ids, list)
            assert len(episode_ids) == 2

            observations, rewards, terminated, truncated, info = remote.step([0, 1])
            assert observations == [1, 1]
            assert isinstance(rewards, rlmesh.Tensor)
            assert isinstance(terminated, rlmesh.Tensor)
            assert isinstance(truncated, rlmesh.Tensor)
            np.testing.assert_array_equal(
                rlmesh_numpy.asarray(rewards),
                np.asarray([1.0, 1.0], dtype=np.float64),
            )
            np.testing.assert_array_equal(
                rlmesh_numpy.asarray(terminated),
                np.asarray([False, True], dtype=np.bool_),
            )
            np.testing.assert_array_equal(
                rlmesh_numpy.asarray(truncated),
                np.asarray([True, False], dtype=np.bool_),
            )
            assert info["TimeLimit.truncated"] == [True, False]
        finally:
            remote.close()
    finally:
        server.shutdown()


_STALLED_DRIVER = """
import sys

import rlmesh
from rlmesh import spaces


class TinyEnv:
    def __init__(self):
        self.observation_space = spaces.Discrete(2)
        self.action_space = spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        return 0, {}

    def step(self, action):
        return 1, 1.0, True, False, {}

    def close(self):
        pass


server = None
address = sys.argv[1]
if not address:
    server = rlmesh.EnvServer(TinyEnv(), ":0/env")
    server.start()
    address = server.address
remote = rlmesh.RemoteEnv(address)
print("CONNECTED", flush=True)
sys.stdin.readline()
remote.reset(seed=1)
remote.step(1)
remote.close()
if server is not None:
    server.shutdown()
print("DROVE", flush=True)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs SIGSTOP (POSIX)")
@pytest.mark.parametrize(
    ("own_server", "stall_seconds"),
    [(True, 1.5), (False, 0.6)],
    ids=["host_and_driver", "driver_alone"],
)
def test_a_driver_keeps_its_env_through_a_process_stall(
    own_server: bool, stall_seconds: float
) -> None:
    import subprocess
    import sys

    import rlmesh

    server = None
    address = ""
    if not own_server:
        server = rlmesh.EnvServer(TinyEnv(), ":0/env")
        server.start()
        address = server.address
    child = subprocess.Popen(
        [sys.executable, "-c", _STALLED_DRIVER, address],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        connected = child.stdout.readline()
        if "CONNECTED" not in connected:
            _out, err = child.communicate(timeout=30)
            raise AssertionError(f"the driver did not connect: {err}")
        os.kill(child.pid, signal.SIGSTOP)
        time.sleep(stall_seconds)
        os.kill(child.pid, signal.SIGCONT)
        out, err = child.communicate("go\n", timeout=30)
        assert child.returncode == 0, err
        assert "DROVE" in out
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
        if server is not None:
            server.shutdown()


@pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="needs /dev/fd (POSIX)")
def test_repeated_evals_do_not_accumulate_fds_or_runtimes() -> None:
    import rlmesh

    def one_eval() -> None:
        server = env_server(TinyEnv())
        server.start()
        try:
            rlmesh.run(rlmesh.Model(lambda _o: 0), server.address, episodes=1)
        finally:
            server.shutdown()

    one_eval()
    baseline = len(os.listdir("/dev/fd"))
    for _ in range(5):
        one_eval()
    grown = len(os.listdir("/dev/fd")) - baseline
    assert grown <= 5, f"fd count grew by {grown} across 5 evals (leak)"


def test_a_closed_client_is_misuse_and_lanes_are_checked_before_any_request() -> None:
    import rlmesh

    env = TinyEnv()
    server = env_server(env)
    server.start()
    try:
        remote = rlmesh.RemoteEnv(server.address)
        with pytest.raises(ValueError, match="out of range"):
            remote.render(env_index=2**32)
        remote.close()
        remote.close()
        with pytest.raises(RuntimeError, match=r"^RemoteEnv is closed$"):
            remote.reset()
        assert remote.env_contract is not None
    finally:
        server.shutdown()
