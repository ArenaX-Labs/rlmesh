from __future__ import annotations

import gc
import os
import subprocess
import sys
import threading
import weakref
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest
import rlmesh
from live_support import served_model, wait_until
from rlmesh import adapters as adapt
from rlmesh.numpy import Model


class _Env:
    observation_space = rlmesh.spaces.Box(0, 1, (1,), "float32")
    action_space = rlmesh.spaces.Discrete(2)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        self.steps = 0
        return np.zeros(1, np.float32), {}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        self.steps += 1
        return np.zeros(1, np.float32), 0.0, self.steps >= 2, False, {}

    def close(self) -> None:
        return None


class _Factory(rlmesh.EnvFactory):
    def make(self) -> _Env:
        return _Env()


class _Hooks(rlmesh.RunHooks):
    def on_run_start(self, context: rlmesh.RunContext) -> None:
        self.context = context


class _Plain(Model):
    def predict(self, observation: Any) -> int:
        return 0


class _Chunked(Model):
    def preprocess(self, observation: Any) -> Any:
        return observation

    def predict_chunk(self, observation: Any, execution_horizon: int = 1) -> Any:
        return np.zeros(execution_horizon, np.int64)

    def on_episode_end(self, episode_id: str = "") -> None:
        return None

    def reset_options(self, episode: Any) -> dict[str, Any]:
        return {}


class _Batched(Model):
    def predict_batch(self, observations: Any, context: Any) -> Any:
        return np.zeros(len(context), np.int64)


class _Async(Model):
    async def predict(self, observation: Any) -> int:
        return 0


class _Threaded(_Plain):
    concurrency = 2


class _Outer(Model):
    def __init__(self) -> None:
        super().__init__()
        self.inner = _Plain()

    def predict(self, observation: Any) -> int:
        return self.inner.predict(observation)


class _Failing(Model):
    def predict(self, observation: Any) -> int:
        raise ValueError("no action")


class _Policy:
    def predict(self, observation: Any) -> int:
        return 0


@pytest.fixture(autouse=True)
def _no_collector() -> Iterator[None]:
    # Freed means by the last reference, not by a collection that happens to run.
    gc.collect()
    gc.disable()
    yield
    gc.enable()


@pytest.mark.parametrize(
    "make",
    [
        _Plain,
        _Chunked,
        _Batched,
        _Async,
        _Threaded,
        _Outer,
        lambda: Model(_Policy()),
        lambda: Model(lambda observation: 0),
    ],
    ids=[
        "plain",
        "chunked",
        "batched",
        "async",
        "threaded",
        "nested",
        "policy",
        "function",
    ],
)
def test_a_model_that_ran_goes_with_its_last_reference(
    make: Callable[[], Model],
) -> None:
    model = make()
    env, hooks, factory = _Env(), _Hooks(), _Factory()
    model.run(env, episodes=1, hooks=hooks)
    model.run(factory, episodes=1)
    with model.bind(env, hooks=hooks) as binding:
        binding.reset()
        binding.step()
    del binding
    gone = [weakref.ref(kept) for kept in (model, env, hooks, factory)]

    del model, env, hooks, factory

    assert [ref() for ref in gone] == [None] * 4


def test_a_model_whose_run_failed_goes_with_its_last_reference() -> None:
    model = _Failing()
    with pytest.raises(ValueError, match="no action") as failed:
        model.run(_Env(), episodes=1)
    gone = weakref.ref(model)

    # The traceback holds the frames of the run, and they hold the model.
    del model, failed

    assert gone() is None


def test_a_model_that_was_served_goes_with_its_last_reference() -> None:
    model = _Plain()
    with served_model(model) as address:
        Model(address).run(_Env(), episodes=1)
    gone = weakref.ref(model)

    del model

    wait_until("the serve's thread to let go", lambda: gone() is None)


def test_a_run_in_progress_keeps_its_model() -> None:
    entered, release = threading.Event(), threading.Event()

    class Held(_Plain):
        def predict(self, observation: Any) -> int:
            entered.set()
            assert release.wait(30)
            return 1

    model = Held()
    results: list[rlmesh.RunResult] = []
    second = threading.Thread(
        target=lambda run: results.append(run(_Env(), episodes=1)), args=(model.run,)
    )
    second.start()
    assert entered.wait(30)
    gone = weakref.ref(model)

    del model
    gc.collect()
    assert gone() is not None

    release.set()
    second.join(30)
    assert results[0].num_episodes == 1
    del second
    assert gone() is None


def test_a_binding_keeps_its_model() -> None:
    model = _Plain()
    gone = weakref.ref(model)
    binding = model.bind(_Env())
    del model
    gc.collect()

    binding.reset()
    binding.step()
    assert gone() is not None

    binding.close()
    del binding
    assert gone() is None


def test_a_policy_that_keeps_a_model_of_its_own_method_is_collected() -> None:
    class Agent:
        def __init__(self) -> None:
            self.model = Model(self.act)

        def act(self, observation: Any) -> int:
            return 0

    agent = Agent()
    agent.model.run(_Env(), episodes=1)
    gone = weakref.ref(agent)

    del agent
    gc.collect()

    assert gone() is None


def test_a_model_whose_spec_calls_its_own_method_is_collected() -> None:
    action = adapt.Action(adapt.Actuator(adapt.ACTION_JOINT_POS, dim=1))

    class Reach(_Env):
        observation_space = rlmesh.spaces.Dict({"joints": _Env.observation_space})
        action_space = rlmesh.spaces.Box(0, 1, (1,), "float32")

        def reset(self, **_: Any) -> tuple[Any, dict[str, Any]]:
            observation, info = super().reset()
            return {"joints": observation}, info

        def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
            observation, reward, ended, cut, info = super().step(action)
            return {"joints": observation}, reward, ended, cut, info

    class Policy(Model):
        def __init__(self) -> None:
            super().__init__()
            self.spec = adapt.ModelSpec(
                input={"twice": adapt.Custom(self.twice)}, output=action
            )

        def twice(self, observation: Any) -> Any:
            return observation["joints"] * 2

        def predict(self, observation: Any) -> Any:
            return observation["twice"]

    tags = adapt.EnvTags(
        observation={"joints": adapt.StateTag(adapt.JOINT_POS)}, action=action
    )
    model = Policy()
    model.run(adapt.tag(Reach(), tags), episodes=1)
    gone = weakref.ref(model)

    del model
    gc.collect()

    assert gone() is None


def test_the_thread_of_an_async_model_that_is_gone_ends() -> None:
    before = set(threading.enumerate())
    model = _Async()
    model.run(_Env(), episodes=1)
    (thread,) = set(threading.enumerate()) - before

    del model

    thread.join(30)
    assert not thread.is_alive()


def test_close_runs_once_and_only_when_asked() -> None:
    closed: list[str] = []

    class Closing(_Plain):
        def close(self) -> None:
            closed.append("close")

    model = Closing()
    model.run(_Env(), episodes=1)
    model.close()
    model.close()
    gone = weakref.ref(model)
    del model
    gc.collect()
    assert closed == ["close"]
    assert gone() is None

    model = Closing()
    model.run(_Env(), episodes=1)
    del model
    gc.collect()
    assert closed == ["close"]


_ENDS_WHILE_SERVING = """
import threading, rlmesh, rlmesh.numpy
from live_support import free_host_port, wait_until

class M(rlmesh.numpy.Model):
    def predict(self, observation): return 0
    def close(self): print("CLOSED", flush=True)

base = free_host_port()
def serve():
    M().serve(base, name="policy")
threading.Thread(target=serve, daemon=True).start()
from rlmesh._exit import serving_models
wait_until("the model to serve", lambda: len(serving_models))
"""


def test_a_program_that_ends_while_serving_closes_the_model_once() -> None:
    ended = subprocess.run(
        [sys.executable, "-c", _ENDS_WHILE_SERVING],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert ended.returncode == 0, ended.stderr
    assert ended.stdout.split() == ["CLOSED"]
