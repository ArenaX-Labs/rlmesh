from __future__ import annotations

import _thread
import signal
import threading
import time
from typing import Any, ClassVar

import pytest
import rlmesh


class _TwoStepEnv:
    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(self) -> None:
        self.observation_space = rlmesh.spaces.Discrete(1)
        self.action_space = rlmesh.spaces.Discrete(1)
        self.steps = 0

    def reset(self, *, seed: object = None, options: Any = None) -> tuple[int, dict]:
        self.steps = 0
        return 0, {}

    def step(self, action: object) -> tuple[int, float, bool, bool, dict]:
        self.steps += 1
        return 0, 1.0, self.steps >= 2, False, {}

    def close(self) -> None:
        pass


def test_ctrl_c_keeps_the_episodes_that_finished() -> None:
    calls = {"n": 0}

    def predict(obs: object) -> int:
        calls["n"] += 1
        if calls["n"] == 7:
            _thread.interrupt_main()
        if calls["n"] >= 7:
            time.sleep(0.01)
        return 0

    with pytest.raises(rlmesh.Interrupted) as caught:
        rlmesh.Model(predict).run(_TwoStepEnv(), episodes=1000)

    assert isinstance(caught.value, KeyboardInterrupt)
    done = caught.value.result.episodes
    assert 3 <= len(done) < 1000
    assert all(e.steps == 2 for e in done)


def test_ctrl_c_in_run_routes_keeps_the_routes_that_finished() -> None:
    ended = threading.Event()

    class Ends(_TwoStepEnv):
        def step(self, action: object) -> tuple[int, float, bool, bool, dict]:
            result = super().step(action)
            if result[2]:
                ended.set()
            return result

    class Interrupts(_TwoStepEnv):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def step(self, action: object) -> tuple[int, float, bool, bool, dict]:
            self.calls += 1
            if self.calls == 20:
                ended.wait(30)
                _thread.interrupt_main()
            if self.calls >= 20:
                time.sleep(0.01)
            return 0, 1.0, False, False, {}

    interrupts = Interrupts()
    servers = [
        rlmesh.EnvServer(env, f":0/interrupted-{i}")
        for i, env in enumerate([Ends(), interrupts])
    ]
    for server in servers:
        server.start()
    model = rlmesh.Model(rlmesh.RANDOM_SAMPLE)
    try:
        (finished, cut), interrupt = model._run_routes(  # pyright: ignore[reportPrivateUsage]
            [(server, {"episodes": 1}) for server in servers]
        )
        interrupts.calls = 0
        with pytest.raises(KeyboardInterrupt) as caught:
            model.run_routes(servers[1:])
    finally:
        for server in servers:
            server.shutdown()

    assert isinstance(finished, rlmesh.RunResult) and finished.num_episodes == 1
    assert type(cut) is KeyboardInterrupt and type(interrupt) is KeyboardInterrupt
    assert type(caught.value) is KeyboardInterrupt


class _InterruptsAtItsEnd(_TwoStepEnv):
    """Presses Ctrl-C at the last step of all, and answers once the program has taken it."""

    def __init__(self) -> None:
        super().__init__()
        self.taken = threading.Event()

    def step(self, action: object) -> tuple[int, float, bool, bool, dict]:
        if self.steps == 1:
            _thread.interrupt_main()
            assert self.taken.wait(30)
        return super().step(action)


def test_what_a_programs_handler_raises_as_a_run_waits_is_raised_by_the_run() -> None:
    env = _InterruptsAtItsEnd()

    def take(number: int, frame: object) -> None:
        env.taken.set()
        raise TimeoutError("the program's own")

    server = rlmesh.EnvServer(env, ":0/env")
    server.start()
    before = signal.signal(signal.SIGINT, take)
    try:
        with pytest.raises(TimeoutError, match="the program's own"):
            rlmesh.Model(lambda _: 0).run(server.address, episodes=1)
    finally:
        signal.signal(signal.SIGINT, before)
        server.shutdown()


class _RaisesOnReset(_TwoStepEnv):
    def reset(self, *, seed: object = None, options: Any = None) -> tuple[int, dict]:
        raise KeyboardInterrupt


def _raising_predict(obs: object) -> int:
    raise KeyboardInterrupt


@pytest.mark.parametrize(
    ("model", "env"),
    [
        (lambda: rlmesh.Model(rlmesh.RANDOM_SAMPLE), _RaisesOnReset),
        (lambda: rlmesh.Model(_raising_predict), _TwoStepEnv),
    ],
    ids=["env", "in-process-model"],
)
def test_a_routes_own_ctrl_c_is_raised_as_the_runs(model: Any, env: Any) -> None:
    model = model()
    (cut,), interrupt = model._run_routes([(env(), {"episodes": 1})])  # pyright: ignore[reportPrivateUsage]
    assert type(cut) is KeyboardInterrupt and interrupt is cut
    with pytest.raises(KeyboardInterrupt):
        model.run_routes([env()])


def test_a_routes_own_ctrl_c_stops_its_siblings() -> None:
    class Endless(_TwoStepEnv):
        def step(self, action: object) -> tuple[int, float, bool, bool, dict]:
            time.sleep(0.001)
            return 0, 1.0, time.monotonic() > deadline, False, {}

    deadline = time.monotonic() + 30
    model = rlmesh.Model(rlmesh.RANDOM_SAMPLE)
    (cut, stopped), interrupt = model._run_routes(  # pyright: ignore[reportPrivateUsage]
        [(_RaisesOnReset(), {"episodes": 1}), (Endless(), {"episodes": 1})]
    )
    assert time.monotonic() < deadline
    assert type(cut) is KeyboardInterrupt and interrupt is cut
    assert stopped is cut
