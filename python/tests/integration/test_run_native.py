from __future__ import annotations

import gc
import time
import weakref
from pathlib import Path
from typing import Any, cast

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
import rlmesh.adapters as adapt
import rlmesh.numpy
from live_support import wait_until


class CountEnv:
    def __init__(
        self, episode_len: int = 3, final_info: dict[str, Any] | None = None
    ) -> None:
        import gymnasium as gym

        self.observation_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.episode_len = episode_len
        self.final_info = final_info or {}
        self.seen_seeds: list[int | None] = []
        self._t = 0

    def reset(self, *, seed: Any = None, options: Any = None) -> tuple[Any, Any]:
        _ = options
        self.seen_seeds.append(seed)
        self._t = 0
        return np.zeros(2, np.float32), {}

    def step(self, action: Any) -> tuple[Any, Any, Any, Any, Any]:
        _ = action
        self._t += 1
        done = self.episode_len > 0 and self._t >= self.episode_len
        info = dict(self.final_info) if done else {}
        return np.zeros(2, np.float32), 1.0, done, False, info

    def close(self) -> None:
        return None


class _PosEnv(CountEnv):
    def __init__(self) -> None:
        import gymnasium as gym

        super().__init__(episode_len=1)
        self.observation_space = gym.spaces.Dict(
            {"pos": gym.spaces.Box(-1.0, 1.0, (3,), np.float32)}
        )
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)

    def reset(self, *, seed: Any = None, options: Any = None) -> tuple[Any, Any]:
        super().reset(seed=seed, options=options)
        return {"pos": np.array([0.25, -0.5, 0.75], np.float32)}, {}

    def step(self, action: Any) -> tuple[Any, Any, Any, Any, Any]:
        _, reward, done, truncated, info = super().step(action)
        return (
            {"pos": np.array([0.25, -0.5, 0.75], np.float32)},
            reward,
            done,
            truncated,
            info,
        )


def _model() -> Any:
    from rlmesh.numpy import Model

    return Model(lambda obs: np.zeros(2, np.float32))


def test_back_to_back_bindings_release_the_join_slot() -> None:
    server = rlmesh.EnvServer(CountEnv(), ":0/env")
    server.start()
    model = _model()
    try:
        for iteration in range(50):
            env = rlmesh.numpy.RemoteEnv(server.address)
            env.reset()
            if iteration % 2 == 0:
                env.close()
            del env
            with model.bind(server.address) as binding:
                binding.reset()
            assert model.run(server.address, episodes=1).num_episodes == 1
    finally:
        model.close()
        server.shutdown()


def test_run_seeds_set_episode_count_and_echo_on_result() -> None:
    env = CountEnv(episode_len=3)
    result = _model().run(env, seeds=[7, 8])

    assert result.num_episodes == 2
    assert [e.seed for e in result.episodes] == [7, 8]
    assert env.seen_seeds[:2] == [7, 8]
    assert all(e.steps == 3 and e.reward == 3.0 for e in result.episodes)
    assert all(e.terminated and not e.truncated for e in result.episodes)
    assert all(e.predict_ms > 0.0 and e.step_ms > 0.0 for e in result.episodes)


def test_run_surfaces_the_session_telemetry_aggregate() -> None:
    env = CountEnv(episode_len=3)
    result = _model().run(env, seeds=[7])

    series = {(row.op, row.metric) for row in result.telemetry}
    assert ("model.predict", "rpc.total") in series
    assert ("env.step", "rpc.total") in series
    assert ("runner.round", "rpc.total") in series
    for row in result.telemetry:
        assert row.count > 0
        assert row.unit in ("ms", "bytes", "count")
        assert row.avg >= 0.0 and row.p50 <= row.p95 <= row.p99
    table = result.format_telemetry()
    assert len(table.splitlines()) == len(result.telemetry) + 1
    assert table.splitlines()[0].split()[:2] == ["op", "metric"]


def test_run_empty_seeds_returns_an_empty_result() -> None:
    result = _model().run(CountEnv(), seeds=[])
    assert result.num_episodes == 0
    assert result.telemetry == ()
    assert "no telemetry" in result.format_telemetry()


def test_run_reports_the_envs_success_signal() -> None:
    failed = CountEnv(episode_len=2, final_info={"is_success": False})
    succeeded = CountEnv(episode_len=2, final_info={"success": 1})
    failed_result = _model().run(failed, episodes=1)
    succeeded_result = _model().run(succeeded, episodes=1)

    assert failed_result.episodes[0].success is False
    assert failed_result.success_rate == 0.0
    assert succeeded_result.episodes[0].success is True
    assert succeeded_result.success_rate == 1.0


def test_run_trust_entrypoints_is_scoped_to_the_call() -> None:
    model = _model()
    model.run(CountEnv(), episodes=1, trust_entrypoints=True)
    assert model._trust_entrypoints is False


def test_run_truncates_an_over_produced_dict_chunk_to_the_horizon() -> None:
    import gymnasium as gym
    from rlmesh.numpy import Model

    class DictActionEnv(CountEnv):
        def __init__(self) -> None:
            super().__init__(episode_len=3)
            self.action_space = gym.spaces.Dict(
                {"arm": gym.spaces.Box(-1.0, 1.0, (2,), np.float32)}
            )
            self.seen: list[Any] = []

        def step(self, action: Any) -> tuple[Any, Any, Any, Any, Any]:
            self.seen.append(action)
            return super().step(action)

    class ChunkPolicy(Model):
        def predict_chunk(self, obs: Any) -> Any:
            chunk = np.zeros((5, 2), np.float32)
            chunk[:, 0] = np.arange(5, dtype=np.float32) / 10.0
            return {"arm": chunk}

    env = DictActionEnv()
    result = ChunkPolicy().run(
        env, episodes=1, clock=rlmesh.Clock.stepped(replan_every=3)
    )

    assert result.episodes[0].steps == 3
    assert len(env.seen) == 3
    np.testing.assert_allclose(
        [action["arm"][0] for action in env.seen], [0.0, 0.1, 0.2], atol=1e-6
    )


def test_run_latency_computes_each_chunk_from_an_older_observation() -> None:
    import gymnasium as gym
    from rlmesh.numpy import Model

    class StepEnv(CountEnv):
        def __init__(self) -> None:
            super().__init__(episode_len=6, final_info={"is_success": True})
            self.observation_space = gym.spaces.Box(0.0, 100.0, (2,), np.float32)

        def reset(self, *, seed: Any = None, options: Any = None) -> tuple[Any, Any]:
            super().reset(seed=seed, options=options)
            return np.array([0.0, 0.0], np.float32), {}

        def step(self, action: Any) -> tuple[Any, Any, Any, Any, Any]:
            _, reward, done, truncated, info = super().step(action)
            return np.array([self._t, 0.0], np.float32), reward, done, truncated, info

    def run(delay: int) -> tuple[Any, list[int]]:
        seen: list[int] = []

        class ChunkPolicy(Model):
            native_chunk = 3 + delay

            def predict_chunk(self, obs: Any) -> Any:
                seen.append(int(obs[0]))
                return np.zeros((3 + delay, 2), np.float32)

        result = ChunkPolicy().run(
            StepEnv(),
            episodes=2,
            clock=rlmesh.Clock.stepped(replan_every=3, latency=delay),
        )
        return result, seen

    for delay in (0, 1, 2):
        result, seen = run(delay)
        assert [e.steps for e in result.episodes] == [6, 6]
        assert result.success_rate == 1.0
        in_flight_at_the_end = 6 - delay
        assert [obs for obs in seen if obs != in_flight_at_the_end] == [
            0,
            3 - delay,
            0,
            3 - delay,
        ], delay


def test_run_refuses_prefetch_lead_naming_the_clock_latency() -> None:
    model = _model()
    for call in (
        lambda: model.run("tcp://127.0.0.1:1", prefetch_lead=1),
        lambda: model.run_routes(["tcp://127.0.0.1:1"], prefetch_lead=1),
        lambda: rlmesh.run(model, "tcp://127.0.0.1:1", prefetch_lead=1),
    ):
        with pytest.raises(
            TypeError,
            match=r"prefetch_lead=\.\.\.\) is gone in rlmesh 0\.2: clock=rlmesh\.Clock\.stepped\(latency=",
        ):
            call()


def test_run_holds_a_declared_native_chunk_to_its_length() -> None:
    from rlmesh.numpy import Model

    class ShortChunk(Model):
        native_chunk = 8

        def predict_chunk(self, obs: Any) -> Any:
            return np.zeros((2, 2), np.float32)

    with pytest.raises(
        ValueError, match="native_chunk=8 but its chunk corner returned 2"
    ):
        ShortChunk().run(
            CountEnv(), episodes=1, clock=rlmesh.Clock.stepped(replan_every=4)
        )


def test_run_warns_once_per_episode_for_an_undeclared_short_chunk() -> None:
    from rlmesh.numpy import Model

    class Short(Model):
        def predict_chunk(self, obs: Any) -> Any:
            return np.zeros((2, 2), np.float32)

    with pytest.warns(RuntimeWarning, match="the model returned 2 actions") as record:
        Short().run(
            CountEnv(episode_len=6),
            episodes=2,
            clock=rlmesh.Clock.stepped(replan_every=4),
        )
    short = [w for w in record if "the model returned 2 actions" in str(w.message)]
    assert len(short) == 2, [str(w.message) for w in short]


def test_close_stops_a_running_serve_which_then_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    closes: list[str] = []
    model = rlmesh.Model(lambda obs: 0, on_close=lambda: closes.append("closed"))
    errors: list[BaseException] = []

    def serve() -> None:
        try:
            model.serve(":0", name="model")
        except BaseException as error:
            errors.append(error)

    ready = tmp_path / "ready.json"
    monkeypatch.setenv("RLMESH_READY_FILE", str(ready))
    thread = threading.Thread(target=serve)
    thread.start()
    wait_until("the model to serve", lambda: ready.exists() or errors)
    model.close()
    thread.join(timeout=15)
    assert not thread.is_alive()
    assert errors == []
    assert closes == ["closed"]
    with pytest.raises(RuntimeError, match="the model is closed"):
        model.serve(":0", name="model")


def test_an_env_failure_on_a_native_run_keeps_its_class_and_text() -> None:
    class FailsOnFourthStep(CountEnv):
        def step(self, action: Any) -> tuple[Any, Any, Any, Any, Any]:
            if self._t == 3:
                raise ValueError("scripted step failure")
            return super().step(action)

    with pytest.raises(ValueError, match="scripted step failure") as failed:
        _model().run(FailsOnFourthStep(episode_len=0), episodes=1)
    assert isinstance(failed.value, rlmesh.EnvironmentException)


def test_run_on_an_open_handle_explains_the_lease_conflict() -> None:
    server = rlmesh.EnvServer(CountEnv(), ":0/env")
    server.start()
    try:
        handle = rlmesh.numpy.RemoteEnv(server.address)
        with pytest.raises(TypeError, match=r"run\(address\)"):
            _model().run(handle, episodes=1)
        with pytest.raises(RuntimeError, match=r"close\(\) it before run"):
            _model().run(server.address, episodes=1)
        handle.close()
        assert _model().run(server.address, episodes=1).num_episodes == 1
    finally:
        server.shutdown()


class _ScriptedViewer:
    def __init__(
        self,
        skip_after: tuple[int, ...] = (),
        quit_after: int = 0,
        quit_once_fed: int = 1,
    ) -> None:
        self.skip_after, self.quit_after = skip_after, quit_after
        self.quit_once_fed = quit_once_fed
        self.steps = 0
        self.feeds: list[tuple[int, int]] = []
        self.speeds: list[tuple[float, float]] = []
        self.held: list[bool] = []

    def feed(
        self,
        *,
        obs: Any,
        steps: int,
        episode: int,
        sps: float,
        elapsed_s: float,
        **_hud: Any,
    ) -> None:
        assert obs.shape == (2,)
        self.feeds.append((episode, steps))
        self.speeds.append((sps, steps / elapsed_s))

    def pace(self) -> float:
        self.steps += 1
        return 0.0

    def consume_skip(self) -> bool:
        return self.steps in self.skip_after

    def quit_requested(self) -> bool:
        fed = {episode for episode, _ in self.feeds}
        return 0 < self.quit_after <= self.steps and len(fed) >= self.quit_once_fed

    def close(self, *, hold: bool = True) -> None:
        self.held.append(hold)


def _watch(monkeypatch: pytest.MonkeyPatch, viewer: _ScriptedViewer) -> None:
    import rlmesh._models._view as view_mod

    monkeypatch.setattr(view_mod, "ViewerDriver", lambda _view: viewer)


def test_a_viewer_skip_truncates_the_episode_and_the_run_goes_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    viewer = _ScriptedViewer(skip_after=(2, 5))
    _watch(monkeypatch, viewer)
    result = rlmesh.run(_model(), CountEnv(episode_len=0), episodes=2, view=True)
    assert [(e.steps, e.truncated) for e in result.episodes] == [(3, True), (3, True)]
    assert viewer.feeds[:3] == [(0, 0), (0, 1), (0, 2)]
    assert all(shown == pytest.approx(speed) for shown, speed in viewer.speeds)
    assert viewer.held == [True]


def test_a_viewer_quit_returns_the_partial_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    viewer = _ScriptedViewer(quit_after=2)
    _watch(monkeypatch, viewer)
    result = _model().run(CountEnv(episode_len=0), episodes=3, view="terminal")
    assert [(e.steps, e.truncated) for e in result.episodes] == [(3, True)]
    assert viewer.held == [True]


def test_a_viewer_quit_ends_every_lane_of_a_driver_reset_lane_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    viewer = _ScriptedViewer(quit_after=4, quit_once_fed=2)
    _watch(monkeypatch, viewer)
    lanes = [CountEnv(episode_len=0), CountEnv(episode_len=0)]
    server = rlmesh.EnvServer(cast("Any", lanes), ":0/env")
    server.start()
    try:
        result = _model().run(server.address, episodes=6, view="terminal")
    finally:
        server.shutdown()
    assert result.num_episodes == 2
    assert all(e.truncated for e in result.episodes)
    assert sum(e.steps for e in result.episodes) >= 4


class _BoomError(Exception):
    pass


class _Recorder(rlmesh.RunHooks):
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.events: list[rlmesh.StepEvent] = []
        self.episode_results: list[rlmesh.EpisodeResult] = []
        self.run_results: list[rlmesh.RunResult] = []
        self.contexts: list[Any] = []
        self.closed = False
        self.late: list[tuple[Any, ...]] = []

    def _note(self, *call: Any) -> None:
        if self.closed:
            self.late.append(call)
        self.calls.append(call)

    def on_run_start(self, context: rlmesh.RunContext) -> None:
        self.contexts.append(context)
        self._note("run_start")

    def on_episode_start(self, *, episode: int, seed: int | None) -> None:
        self._note("start", episode, seed)

    def on_step(self, event: rlmesh.StepEvent) -> None:
        self._note("step", event.episode, event.step)
        self.events.append(event)

    def on_episode_end(self, result: rlmesh.EpisodeResult) -> None:
        self._note("end", result.index)
        self.episode_results.append(result)

    def on_run_end(self, result: rlmesh.RunResult) -> None:
        self._note("run_end", result.num_episodes)
        self.run_results.append(result)


def _raising(hook: str, error: BaseException) -> _Recorder:
    recorder = _Recorder()
    original = getattr(recorder, hook)

    def raise_after(*args: Any, **kwargs: Any) -> None:
        original(*args, **kwargs)
        raise error

    setattr(recorder, hook, raise_after)
    return recorder


def _by_hand(binding: rlmesh.Binding[Any, Any], seeds: list[int | None]) -> None:
    for seed in seeds:
        binding.reset(seed=seed)
        while not binding.done:
            binding.step()


def _drive(
    model: Any,
    env: Any,
    path: str,
    *,
    seeds: list[int] | None = None,
    episodes: int | None = None,
    hooks: _Recorder | None = None,
    **kwargs: Any,
) -> rlmesh.RunResult:
    if path == "native":
        return model.run(env, seeds=seeds, episodes=episodes, hooks=hooks, **kwargs)
    assert hooks is not None and not kwargs
    with model.bind(env, hooks=hooks) as binding:
        _by_hand(binding, list(seeds) if seeds else [None] * (episodes or 0))
    return hooks.run_results[-1]


PATHS = ["bind", "native"]


@pytest.mark.parametrize("path", PATHS)
def test_hooks_fire_in_order_with_indices_and_seeds(path: str) -> None:
    recorder = _Recorder()
    result = _drive(
        _model(), CountEnv(episode_len=1), path, seeds=[7, 8], hooks=recorder
    )
    recorder.closed = True

    assert recorder.calls == [
        ("run_start",),
        ("start", 0, 7),
        ("step", 0, 0),
        ("end", 0),
        ("start", 1, 8),
        ("step", 1, 0),
        ("end", 1),
        ("run_end", 2),
    ]
    first = recorder.events[0]
    assert first.seed == 7 and first.reward == 1.0
    assert first.terminated and not first.truncated
    assert first.observation.shape == (2,) and first.action.shape == (2,)
    assert first.predict_ms >= 0.0 and first.step_ms >= 0.0
    assert recorder.run_results == [result]
    assert recorder.episode_results == list(result.episodes)
    assert all(
        e.predict_ms is not None and e.step_ms is not None and e.step_ms > 0.0
        for e in result.episodes
    )
    assert recorder.late == []


def test_hooks_carry_the_truncation_on_the_capped_step() -> None:
    recorder = _Recorder()
    _drive(
        _model(),
        CountEnv(episode_len=0),
        "native",
        episodes=1,
        max_episode_steps=3,
        hooks=recorder,
    )
    flags = [(e.step, e.terminated, e.truncated) for e in recorder.events]
    assert flags == [(0, False, False), (1, False, False), (2, False, True)]
    assert recorder.episode_results[0].truncated


@pytest.mark.parametrize("path", PATHS)
def test_hooks_read_a_role_off_the_observation(path: str) -> None:
    class _ArmEnv:
        def __init__(self) -> None:
            self.metadata: dict[str, Any] = {}
            self.observation_space = gym.spaces.Dict(
                {"eef_pos": gym.spaces.Box(-np.inf, np.inf, (3,), np.float32)}
            )
            self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)

        def reset(self, *, seed: object = None, options: object = None) -> Any:
            return {"eef_pos": np.array([0.1, 0.2, 0.3], np.float32)}, {}

        def step(self, action: object) -> Any:
            return (
                {"eef_pos": np.array([0.1, 0.2, 0.3], np.float32)},
                1.0,
                True,
                False,
                {},
            )

        def close(self) -> None:
            pass

    tags = adapt.EnvTags(
        observation={"eef_pos": adapt.StateTag(role=adapt.EEF_POS)},
        action=adapt.Action(adapt.Actuator(adapt.ACTION_GRIPPER, dim=1)),
    )
    from rlmesh.numpy import Model

    class _Reading(_Recorder):
        def on_step(self, event: rlmesh.StepEvent) -> None:
            super().on_step(event)
            self.values = [event.read(adapt.EEF_POS)]
            context = self.contexts[0]
            self.seen = (context.num_envs, context.frame_sources().roles)

    recorder = _Reading()
    _drive(
        Model(lambda obs: np.zeros(1, np.float32), spec=rlmesh.NO_ADAPTER),
        adapt.tag(_ArmEnv(), tags),
        path,
        episodes=1,
        hooks=recorder,
    )
    assert recorder.values[0].shape == (3,)
    assert recorder.seen == (1, ())


def test_hooks_read_roles_off_an_env_at_an_address() -> None:
    tags = adapt.EnvTags(
        observation={"pos": adapt.StateTag(role=adapt.EEF_POS)},
        action=adapt.Action(adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3)),
    )
    server = rlmesh.EnvServer(adapt.tag(_PosEnv(), tags), ":0/env")
    server.start()

    class _Reading(rlmesh.RunHooks):
        def on_episode_start(self, *, episode: int, seed: int | None) -> None:
            self.contract = self.context.contract

        def on_run_start(self, context: Any) -> None:
            self.context = context

        def on_step(self, event: rlmesh.StepEvent) -> None:
            self.value = event.read(adapt.EEF_POS)

    try:
        hooks = _Reading()
        rlmesh.Model(rlmesh.RANDOM_SAMPLE).run(server.address, episodes=1, hooks=hooks)
    finally:
        server.shutdown()
    assert hooks.contract is not None
    assert np.allclose(hooks.value, [0.25, -0.5, 0.75])


@pytest.mark.parametrize("path", PATHS)
def test_a_list_of_hooks_each_sees_every_event_in_order(path: str) -> None:
    first, second = _Recorder(), _Recorder()
    model = _model()
    if path == "native":
        model.run(CountEnv(episode_len=1), seeds=[7], hooks=[first, second])
    else:
        with model.bind(CountEnv(episode_len=1), hooks=[first, second]) as binding:
            _by_hand(binding, [7])
    expected = [
        ("run_start",),
        ("start", 0, 7),
        ("step", 0, 0),
        ("end", 0),
        ("run_end", 1),
    ]
    assert first.calls == expected
    assert second.calls == expected


def test_every_listed_hook_sees_the_run_end_when_one_raises() -> None:
    raising, after = _raising("on_run_end", _BoomError("end")), _Recorder()
    with pytest.raises(_BoomError):
        _model().run(CountEnv(episode_len=1), episodes=1, hooks=[raising, after])
    assert after.calls[-1] == ("run_end", 1)


@pytest.mark.parametrize(
    "hook", ["on_run_start", "on_episode_start", "on_step", "on_episode_end"]
)
def test_a_hook_exception_aborts_the_native_run_with_its_own_type(hook: str) -> None:
    recorder = _raising(hook, _BoomError(hook))
    model = _model()
    with pytest.raises(_BoomError, match=hook):
        _drive(model, CountEnv(episode_len=2), "native", seeds=[1, 2], hooks=recorder)
    recorder.closed = True
    time.sleep(0.05)

    run_ends = [call for call in recorder.calls if call[0] == "run_end"]
    assert len(run_ends) == 1 and recorder.calls[-1] == run_ends[0]
    assert (
        recorder.calls[-2][0]
        == {
            "on_run_start": "run_start",
            "on_episode_start": "start",
            "on_step": "step",
            "on_episode_end": "end",
        }[hook]
    )
    assert run_ends[0][1] == len(recorder.episode_results)
    assert run_ends[0][1] <= 1, "the run stopped at the raising episode"
    assert recorder.late == []
    assert model._run_instruction is None  # pyright: ignore[reportPrivateUsage]
    assert model._native_run is None  # pyright: ignore[reportPrivateUsage]


def test_a_keyboard_interrupt_in_a_hook_propagates_from_the_native_run() -> None:
    recorder = _raising("on_step", KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        _drive(
            _model(), CountEnv(episode_len=2), "native", seeds=[1, 2], hooks=recorder
        )
    assert [c for c in recorder.calls if c[0] == "run_end"] == [("run_end", 0)]


def test_the_original_hook_exception_wins_over_a_raising_on_run_end() -> None:
    recorder = _raising("on_step", _BoomError("original"))
    recorder.on_run_end = _raising("on_run_end", _BoomError("run_end")).on_run_end  # type: ignore[method-assign]
    with pytest.raises(_BoomError, match="original"):
        _drive(_model(), CountEnv(episode_len=2), "native", episodes=1, hooks=recorder)

    lone = _raising("on_run_end", _BoomError("lone"))
    with pytest.raises(_BoomError, match="lone"):
        _drive(_model(), CountEnv(episode_len=2), "native", episodes=1, hooks=lone)


def test_hooks_fire_on_an_empty_native_run() -> None:
    recorder = _Recorder()
    result = _drive(_model(), CountEnv(), "native", episodes=0, hooks=recorder)
    assert result.num_episodes == 0
    assert recorder.calls == [("run_start",), ("run_end", 0)]


class _NextStepVectorEnv:
    def __init__(self, lengths: tuple[int, ...] = (1, 1)) -> None:
        from rlmesh import spaces

        self.num_envs = len(lengths)
        self.single_observation_space = spaces.Box(
            0.0, 1.0, shape=(2,), dtype="float32"
        )
        self.single_action_space = spaces.Box(0.0, 1.0, shape=(2,), dtype="float32")
        self.metadata = {"autoreset_mode": "NextStep"}
        self._lengths = lengths
        self._t = [0] * self.num_envs
        self._pending = [False] * self.num_envs

    def reset(self, *, seed: Any = None, options: Any = None) -> tuple[Any, Any]:
        self._t = [0] * self.num_envs
        self._pending = [False] * self.num_envs
        return np.zeros((self.num_envs, 2), dtype=np.float32), {}

    def step(self, action: Any) -> tuple[Any, Any, Any, Any, Any]:
        rewards: list[float] = []
        terminated: list[bool] = []
        for lane in range(self.num_envs):
            if self._pending[lane]:
                self._pending[lane] = False
                self._t[lane] = 0
                rewards.append(0.0)
                terminated.append(False)
            else:
                self._t[lane] += 1
                done = self._t[lane] >= self._lengths[lane]
                self._pending[lane] = done
                rewards.append(1.0)
                terminated.append(done)
        obs = np.zeros((self.num_envs, 2), dtype=np.float32)
        return obs, rewards, terminated, [False] * self.num_envs, {}

    def close(self) -> None:
        return None


def _episodes_by_index(recorder: _Recorder) -> dict[int, list[tuple[Any, ...]]]:
    by_episode: dict[int, list[tuple[Any, ...]]] = {}
    for call in recorder.calls:
        if call[0] in ("start", "step", "end"):
            by_episode.setdefault(call[1], []).append(call)
    return by_episode


def _assert_interleaved_episodes_are_well_formed(
    recorder: _Recorder, result: rlmesh.RunResult
) -> None:
    assert len(recorder.episode_results) == result.num_episodes
    assert recorder.run_results == [result]
    steps_of = {r.index: r.steps for r in recorder.episode_results}
    last_events = {e.episode: e for e in recorder.events}
    for index, calls in _episodes_by_index(recorder).items():
        assert index in steps_of, index
        kinds = [c[0] for c in calls]
        assert kinds == ["start"] + ["step"] * steps_of[index] + ["end"], (index, kinds)
        assert [c[2] for c in calls if c[0] == "step"] == list(range(steps_of[index]))
        assert last_events[index].terminated, index
    assert all(e.reward == 1.0 for e in recorder.events), "no autoreset roll surfaces"


def test_hooks_on_a_next_step_vector_env() -> None:
    from rlmesh.numpy import Model

    recorder = _Recorder()
    stacked = Model(lambda obs: np.zeros((2, 2), np.float32))
    result = _drive(stacked, _NextStepVectorEnv(), "native", episodes=2, hooks=recorder)
    assert result.num_episodes == 2
    assert recorder.contexts[0].num_envs == 2
    _assert_interleaved_episodes_are_well_formed(recorder, result)


def test_an_uneven_budget_is_exact_on_driver_reset_lanes() -> None:
    lanes = [CountEnv(episode_len=1), CountEnv(episode_len=3)]
    server = rlmesh.EnvServer(cast("Any", lanes), ":0/env")
    server.start()
    recorder = _Recorder()
    try:
        result = _model().run(server.address, seeds=[3, 4, 5], hooks=recorder)
    finally:
        server.shutdown()
    assert result.num_episodes == 3
    assert sorted(e.seed for e in result.episodes) == [3, 4, 5]
    assert sorted(e.trial for e in result.episodes) == [0, 1, 2]
    _assert_interleaved_episodes_are_well_formed(recorder, result)


def test_the_episode_budget_is_validated_before_any_episode() -> None:
    model = _model()
    with pytest.raises(ValueError, match="episodes must be >= 0"):
        model.run(CountEnv(episode_len=1), episodes=-1)
    with pytest.raises(ValueError, match="does not match len\\(seeds\\)"):
        model.run(CountEnv(episode_len=1), episodes=2, seeds=[1, 2, 3])
    assert model.run(CountEnv(episode_len=1), episodes=0).num_episodes == 0
    assert (
        model.run(CountEnv(episode_len=1), episodes=2, seeds=[1, 2]).num_episodes == 2
    )


@pytest.mark.parametrize(
    ("options", "text"),
    [
        (
            {"clock": rlmesh.Clock.stepped(replan_every=1025)},
            "replan_every=1025 ticks is above the most a run replans after, 1024",
        ),
        (
            {"clock": rlmesh.Clock.stepped(latency=2)},
            "latency=2 ticks exceeds replan_every=1 ticks",
        ),
        ({"max_episode_steps": 0}, "max_episode_steps must be >= 1, got 0"),
        (
            {"max_episode_steps": 2**63},
            f"max_episode_steps must be <= {2**63 - 1}, got {2**63}",
        ),
        ({"max_episode_seconds": 0.0}, "max_episode_seconds must be > 0, got 0.0"),
        (
            {"max_episode_seconds": float("nan")},
            "max_episode_seconds must be > 0, got nan",
        ),
    ],
)
def test_run_options_fail_before_anything_dials(
    options: dict[str, Any], text: str
) -> None:
    import re

    with pytest.raises(ValueError, match=re.escape(text)):
        _model().run("tcp://127.0.0.1:1", episodes=0, **options)
    with pytest.raises(ValueError, match=re.escape(text)):
        rlmesh.run(rlmesh.RANDOM_SAMPLE, "tcp://127.0.0.1:1", **options)


def test_a_native_chunk_bounds_the_horizon_before_dialing() -> None:
    from rlmesh.numpy import Model

    class Chunked(Model):
        native_chunk = 2

        def predict_chunk(self, observation: Any, horizon: int) -> Any:
            _ = observation
            return np.zeros((horizon, 2), np.float32)

    with pytest.raises(
        ValueError, match="replan_every=3 ticks exceeds the model's chunk of 2 actions"
    ):
        Chunked().run("tcp://127.0.0.1:1", clock=rlmesh.Clock.stepped(replan_every=3))


def test_an_infinite_time_cap_is_no_cap_on_a_next_step_env() -> None:
    from rlmesh.numpy import Model

    stacked = Model(lambda obs: np.zeros((2, 2), np.float32))
    result = _drive(
        stacked,
        _NextStepVectorEnv(),
        "native",
        episodes=2,
        max_episode_seconds=float("inf"),
    )
    assert result.num_episodes == 2


def test_a_served_env_binding_carries_stable_episode_identity() -> None:
    from rlmesh.numpy import Model

    seen: list[dict[str, Any]] = []

    def predict(observation: Any, context: dict[str, Any]) -> Any:
        seen.append(dict(context))
        return np.zeros(2, np.float32)

    server = rlmesh.EnvServer(CountEnv(episode_len=3), ":0/env")
    server.start()
    try:
        with Model(predict).bind(server.address) as binding:
            _by_hand(binding, [7])
    finally:
        server.shutdown()

    assert len(seen) == 3
    episode_ids = {str(context["episode_id"]) for context in seen}
    assert len(episode_ids) == 1, f"episode_id changed mid-episode: {seen}"
    assert all(episode_ids), f"episode_id blank on some step: {seen}"
    assert [context["episode_seed"] for context in seen] == [7, 7, 7]


def test_run_feeds_a_previous_action_part_the_frame_executed_the_step_before() -> None:
    import gymnasium as gym
    import rlmesh.adapters as adapt
    from rlmesh.numpy import Model

    sdk = tuple(
        f"{leg}_{joint}_joint"
        for leg in ("FR", "FL", "RR", "RL")
        for joint in ("hip", "thigh", "calf")
    )
    default_pose = (0.0, 0.8, -1.5) * 4

    class Go2Env:
        observation_space = gym.spaces.Dict(
            {
                "ang_vel": gym.spaces.Box(-20.0, 20.0, (3,), np.float32),
                "base_quat": gym.spaces.Box(-1.0, 1.0, (4,), np.float32),
                "command": gym.spaces.Box(-3.0, 3.0, (3,), np.float32),
                "joint_pos": gym.spaces.Box(-10.0, 10.0, (12,), np.float32),
                "joint_vel": gym.spaces.Box(-30.0, 30.0, (12,), np.float32),
            }
        )
        action_space = gym.spaces.Box(-10.0, 10.0, (12,), np.float32)

        def __init__(self) -> None:
            self.n = 0

        def _obs(self) -> dict[str, Any]:
            return {
                "ang_vel": np.zeros(3, np.float32),
                "base_quat": np.array([1.0, 0.0, 0.0, 0.0], np.float32),
                "command": np.zeros(3, np.float32),
                "joint_pos": np.full(12, self.n, np.float32),
                "joint_vel": np.zeros(12, np.float32),
            }

        def reset(self, *, seed: Any = None, options: Any = None) -> tuple[Any, Any]:
            self.n = 0
            return self._obs(), {}

        def step(self, action: Any) -> tuple[Any, Any, Any, Any, Any]:
            self.n += 1
            return self._obs(), 1.0, self.n >= 15, False, {}

        def close(self) -> None:
            return None

    tags = adapt.EnvTags(
        observation={
            "ang_vel": adapt.StateTag(adapt.BASE_ANG_VEL, frame="robot_base"),
            "base_quat": adapt.StateTag(
                adapt.BASE_ROT, encoding="quat_wxyz", frame="world"
            ),
            "command": adapt.StateTag(adapt.COMMAND_BASE_VEL, frame="robot_base"),
            "joint_pos": adapt.StateTag(adapt.JOINT_POS, labels=sdk),
            "joint_vel": adapt.StateTag(adapt.JOINT_VEL, labels=sdk),
        },
        action=adapt.Action(adapt.Actuator(adapt.ACTION_JOINT_POS, dim=12, labels=sdk)),
    )

    class Walk(Model):
        native_chunk = 7
        spec = adapt.ModelSpec(
            input={
                "obs": adapt.Concat(
                    adapt.State(adapt.BASE_ANG_VEL, frame="robot_base", scale=0.25),
                    adapt.State(adapt.BASE_ROT, encoding="gravity_xyz", frame="world"),
                    adapt.State(adapt.COMMAND_BASE_VEL, frame="robot_base"),
                    adapt.State(
                        adapt.JOINT_POS,
                        labels=sdk,
                        offset=tuple(-q for q in default_pose),
                    ),
                    adapt.State(adapt.JOINT_VEL, labels=sdk, scale=0.05),
                    adapt.Previous(adapt.ACTION_JOINT_POS),
                    clip=(-100.0, 100.0),
                )
            },
            output=adapt.Action(
                adapt.Actuator(
                    adapt.ACTION_JOINT_POS,
                    dim=12,
                    labels=sdk,
                    scale=(0.125, 0.25, 0.25) * 4,
                    offset=default_pose,
                )
            ),
        )

        def load(self) -> None:
            self.previous: list[float] = []
            self.calls = 0

        def predict_chunk(self, observation: Any) -> Any:
            obs = observation["obs"]
            assert obs.shape == (45,)
            assert len(set(obs[33:].tolist())) == 1
            self.previous.append(float(obs[33]))
            chunk = np.full((7, 12), 5 * self.calls + 1, np.float32)
            chunk += np.arange(7, dtype=np.float32)[:, None]
            self.calls += 1
            return chunk

    def previous(path: str, horizon: int) -> list[float]:
        model = Walk()
        env = adapt.tag(Go2Env(), tags)
        if path == "bind":
            with model.bind(env, replan_every=horizon) as binding:
                _by_hand(binding, [None])
        else:
            model.run(env, episodes=1, clock=rlmesh.Clock.stepped(replan_every=horizon))
        return model.previous

    every_step = [0.0] + [5.0 * call + 1 for call in range(14)]
    assert previous("native", 1) == every_step
    assert previous("bind", 1) == every_step
    assert previous("native", 7) == [0.0, 7.0, 12.0]
    assert previous("bind", 7) == [0.0, 7.0, 12.0]


def test_a_model_is_reusable_after_a_predict_failure_and_an_interrupt() -> None:
    from rlmesh.numpy import Model

    closes: list[int] = []
    calls = {"n": 0}

    def predict(observation: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise _BoomError("first predict fails")
        return np.zeros(2, np.float32)

    model = Model(predict, on_close=lambda: closes.append(1))
    env = CountEnv(episode_len=2)
    with pytest.raises(Exception, match="first predict fails"):
        _drive(model, env, "native", episodes=1)
    assert _drive(model, env, "native", episodes=1).num_episodes == 1
    with pytest.raises(KeyboardInterrupt):
        _drive(
            model,
            env,
            "native",
            episodes=1,
            hooks=_raising("on_step", KeyboardInterrupt()),
        )
    assert _drive(model, env, "native", episodes=2).num_episodes == 2
    with model.bind(env) as binding:
        _by_hand(binding, [None])
    assert _drive(model, env, "native", episodes=1).num_episodes == 1
    assert closes == []
    model.close()
    assert closes == [1]


def test_an_open_remote_env_serves_and_runs_as_a_local_env() -> None:
    class Relay:
        def __init__(self, env: Any) -> None:
            self.env = env
            self.observation_space = env.observation_space
            self.action_space = env.action_space

        def reset(self, *, seed: Any = None, options: Any = None) -> Any:
            return self.env.reset(seed=seed, options=options)

        def step(self, action: Any) -> Any:
            return self.env.step(action)

        def close(self) -> None:
            return None

    inner = rlmesh.EnvServer(CountEnv(episode_len=2), ":0/env")
    inner.start()
    try:
        with rlmesh.numpy.RemoteEnv(inner.address) as remote:
            assert _model().run(Relay(remote), episodes=2).total_steps == 4
            relay = rlmesh.EnvServer(remote, ":0/relay")
            relay.start()
            try:
                assert _model().run(relay.address, episodes=2).total_steps == 4
            finally:
                relay.shutdown()
    finally:
        inner.shutdown()


def test_a_borrowed_env_is_left_open_by_the_native_run() -> None:
    closed: list[int] = []

    class _ClosingEnv(CountEnv):
        def close(self) -> None:
            closed.append(1)

    env = _ClosingEnv(episode_len=1)
    _drive(_model(), env, "native", episodes=2)
    _drive(_model(), env, "native", episodes=1)
    assert closed == []
    _drive(_model(), env, "native", episodes=1, close_env=True)
    assert closed == [1]


def test_a_predict_exception_keeps_its_own_type_on_the_native_run() -> None:
    def predict(obs: Any) -> Any:
        raise KeyError("missing_key")

    model = rlmesh.numpy.Model(predict, spec=rlmesh.NO_ADAPTER)
    with pytest.raises(KeyError, match="missing_key"):
        _drive(model, CountEnv(episode_len=2), "native", seeds=[1])


def test_a_spec_less_predict_batch_takes_the_vector_batch() -> None:
    from rlmesh.numpy import Model

    seen: list[tuple[str, tuple[int, ...]]] = []

    class Batched(Model):
        def predict(self, observation: Any) -> Any:
            seen.append(("predict", np.shape(observation)))
            return np.zeros(2, np.float32)

        def predict_batch(self, observations: Any) -> Any:
            seen.append(("batch", np.shape(observations)))
            return np.zeros((len(observations), 2), np.float32)

    result = _drive(Batched(), _NextStepVectorEnv(), "native", episodes=2)
    assert result.num_episodes == 2
    assert seen and all(kind == "batch" for kind, _ in seen)
    assert seen[0][1] == (2, 2)


def test_a_scalar_predict_on_a_vector_env_is_refused_with_direction() -> None:
    from rlmesh.numpy import Model

    with pytest.raises(TypeError, match="predict_batch"):
        _drive(Model(lambda obs: 0), _NextStepVectorEnv(), "native", episodes=2)


def test_a_second_run_on_a_running_model_fails_at_once() -> None:
    model = _model()
    errors: list[BaseException] = []

    class Reenter(rlmesh.RunHooks):
        def on_episode_start(self, *, episode: int, seed: int | None) -> None:
            _ = episode, seed
            try:
                model.run(CountEnv(episode_len=1))
            except RuntimeError as exc:
                errors.append(exc)

    result = _drive(model, CountEnv(episode_len=1), "native", hooks=Reenter())
    assert result.num_episodes == 1
    assert len(errors) == 1
    assert "already in progress" in str(errors[0])
    assert model.run(CountEnv(episode_len=1)).num_episodes == 1


def test_native_run_hooks_run_on_the_calling_thread() -> None:
    import threading

    threads: set[int] = set()

    class Where(rlmesh.RunHooks):
        def on_episode_start(self, *, episode: int, seed: int | None) -> None:
            _ = episode, seed
            threads.add(threading.get_ident())

        def on_step(self, event: rlmesh.StepEvent) -> None:
            _ = event
            threads.add(threading.get_ident())

        def on_episode_end(self, result: rlmesh.EpisodeResult) -> None:
            _ = result
            threads.add(threading.get_ident())

    result = _drive(
        _model(), CountEnv(episode_len=2), "native", episodes=2, hooks=Where()
    )
    assert result.num_episodes == 2
    assert threads == {threading.get_ident()}


class _Signals(_Recorder):
    def __init__(self, **at: tuple[int, int, BaseException]) -> None:
        super().__init__()
        self.at = at

    def _signal(self, hook: str, episode: int, step: int) -> None:
        planned = self.at.get(hook)
        if planned is not None and planned[:2] == (episode, step):
            raise planned[2]

    def on_episode_start(self, *, episode: int, seed: int | None) -> None:
        super().on_episode_start(episode=episode, seed=seed)
        self._signal("on_episode_start", episode, 0)

    def on_step(self, event: rlmesh.StepEvent) -> None:
        super().on_step(event)
        self._signal("on_step", event.episode, event.step)

    def on_episode_end(self, result: rlmesh.EpisodeResult) -> None:
        super().on_episode_end(result)
        self._signal("on_episode_end", result.index, 0)

    def transform_observation(
        self, observation: Any, *, episode: int, step: int
    ) -> Any:
        self._signal("transform_observation", episode, step)
        return None

    def transform_action(self, action: Any, *, episode: int, step: int) -> Any:
        self._signal("transform_action", episode, step)
        return None


def _outcomes(result: rlmesh.RunResult) -> list[tuple[Any, ...]]:
    return [(e.steps, e.truncated, e.end_reason) for e in result.episodes]


def test_a_hook_ends_one_episode_and_stops_the_run_without_raising() -> None:
    hooks = _Signals(
        on_step=(0, 1, rlmesh.EndEpisode("unsafe")),
        on_episode_start=(2, 0, rlmesh.StopRun("enough")),
    )
    result = _model().run(CountEnv(episode_len=3), episodes=5, hooks=hooks)
    assert _outcomes(result) == [
        (2, True, "unsafe"),
        (3, False, None),
        (0, True, "enough"),
    ]
    assert result.stop_reason == "enough"
    assert hooks.run_results == [result]
    assert hooks.episode_results == list(result.episodes)


@pytest.mark.parametrize(
    ("hook", "signal", "expected", "stop_reason"),
    [
        (
            "transform_observation",
            rlmesh.EndEpisode("seen"),
            [(1, True, "seen"), (3, False, None)],
            None,
        ),
        (
            "transform_action",
            rlmesh.EndEpisode(),
            [(1, True, "ended by a run hook"), (3, False, None)],
            None,
        ),
        ("transform_action", rlmesh.StopRun("held"), [(1, True, "held")], "held"),
    ],
)
def test_a_transform_raises_a_signal_for_its_lane(
    hook: str, signal: BaseException, expected: list[Any], stop_reason: str | None
) -> None:
    hooks = _Signals(**{hook: (0, 1, signal)})
    result = _model().run(CountEnv(episode_len=3), episodes=2, hooks=hooks)
    assert _outcomes(result) == expected
    assert result.stop_reason == stop_reason


@pytest.mark.parametrize(
    ("hook", "expected"),
    [
        ("on_episode_start", [(0, True, "enough")]),
        ("on_step", [(1, True, "enough")]),
        ("on_episode_end", [(3, False, None)]),
    ],
)
def test_every_listed_hook_gets_the_event_that_stops_the_run(
    hook: str, expected: list[Any]
) -> None:
    ends = _Signals(**{hook: (0, 0, rlmesh.EndEpisode("later"))})
    stops = _Signals(**{hook: (0, 0, rlmesh.StopRun("enough"))})
    also = _Signals(**{hook: (0, 0, rlmesh.StopRun("too late"))})
    last = _Recorder()
    hooks = [ends, stops, also, last]
    result = _model().run(CountEnv(episode_len=3), episodes=2, hooks=hooks)
    assert _outcomes(result) == expected
    assert result.stop_reason == "enough"
    assert last.calls[-1] == ("run_end", 1)
    assert ends.calls == stops.calls == also.calls == last.calls
    assert last.episode_results == list(result.episodes)


def test_the_first_listed_hook_to_end_an_episode_gives_the_reason() -> None:
    first = _Signals(on_step=(0, 0, rlmesh.EndEpisode("first")))
    second = _Signals(on_step=(0, 0, rlmesh.EndEpisode("second")))
    result = _model().run(CountEnv(episode_len=3), episodes=2, hooks=[first, second])
    assert _outcomes(result) == [(1, True, "first"), (3, False, None)]
    assert result.stop_reason is None
    assert first.calls == second.calls


@pytest.mark.parametrize("error", [ValueError("broken"), KeyboardInterrupt()])
def test_an_error_is_raised_at_once_also_after_a_signal(error: BaseException) -> None:
    stops = _Signals(on_step=(0, 0, rlmesh.StopRun("enough")))
    broken = _Signals(on_step=(0, 0, error))
    last = _Recorder()
    raised = rlmesh.Interrupted if isinstance(error, KeyboardInterrupt) else ValueError
    with pytest.raises(raised):
        _model().run(CountEnv(episode_len=3), hooks=[stops, broken, last])
    assert ("step", 0, 0) in broken.calls
    assert ("step", 0, 0) not in last.calls


def test_a_signal_of_a_listed_hook_keeps_nothing_of_its_run_alive() -> None:
    events: list[weakref.ref[rlmesh.StepEvent]] = []

    class Sees(rlmesh.RunHooks):
        def on_step(self, event: rlmesh.StepEvent) -> None:
            events.append(weakref.ref(event))

    class Ends(rlmesh.RunHooks):
        def on_step(self, event: rlmesh.StepEvent) -> None:
            raise rlmesh.StopRun if event.episode else rlmesh.EndEpisode

    model = _model()
    kept = weakref.ref(model)
    gc.disable()
    try:
        model.run(CountEnv(episode_len=3), episodes=3, hooks=[Sees(), Ends()])
        del model
        assert kept() is None
        assert [event() for event in events] == [None, None]
    finally:
        gc.enable()


def test_every_listed_hook_of_a_binding_gets_the_step_that_ends_its_episode() -> None:
    ends = _Signals(on_step=(0, 1, rlmesh.EndEpisode("unsafe")))
    stops = _Signals(on_step=(0, 1, rlmesh.StopRun("enough")))
    last = _Recorder()
    with _model().bind(CountEnv(episode_len=3), hooks=[ends, stops, last]) as binding:
        _by_hand(binding, [1, 2])
    result = last.run_results[-1]
    assert _outcomes(result) == [(2, True, "enough"), (3, False, None)]
    assert result.stop_reason == "enough"
    assert ends.calls == stops.calls == last.calls
    assert ("step", 0, 1) in last.calls


def test_a_signal_ends_a_bindings_episode_and_leaves_it_open() -> None:
    hooks = _Signals(
        on_step=(0, 0, rlmesh.EndEpisode("unsafe")),
        transform_action=(1, 1, rlmesh.StopRun("enough")),
    )
    with _model().bind(CountEnv(episode_len=3), hooks=hooks) as binding:
        binding.reset(seed=1)
        assert binding.step()[2:4] == (False, True)
        assert binding.done
        binding.reset(seed=2)
        binding.step()
        assert binding.step()[1:4] == (0.0, False, True)
        assert binding.done
        _by_hand(binding, [3])
    result = hooks.run_results[-1]
    assert _outcomes(result) == [
        (1, True, "unsafe"),
        (1, True, "enough"),
        (3, False, None),
    ]
    assert result.stop_reason == "enough"


_BIG = 2**53 + 1
_INT64 = gym.spaces.Box(-(2**62), 2**62, (), np.int64)
_PAIR = gym.spaces.Box(-(2**62), 2**62, (2,), np.int64)
_MIXED = gym.spaces.Dict(
    {"n": gym.spaces.Discrete(2**60), "x": gym.spaces.Box(-9, 9, (), np.float32)}
)


@pytest.mark.parametrize(
    ("space", "given"),
    [
        (gym.spaces.Discrete(2**60), _BIG),
        (gym.spaces.Discrete(2**60), np.int64(_BIG)),
        (gym.spaces.Discrete(2), True),
        (_INT64, np.int64(_BIG)),
        (_PAIR, [_BIG, 3]),
        (_MIXED, {"n": _BIG, "x": 1}),
    ],
    ids=["int", "np.int64", "bool", "Box of shape ()", "list", "Dict"],
)
def test_a_hook_replaces_a_value_by_the_very_number_it_returns(
    space: gym.Space[Any], given: Any
) -> None:
    played: list[Any] = []

    class Echo(gym.Env[Any, Any]):
        observation_space = action_space = space

        def reset(self, **_: Any) -> tuple[Any, dict[str, Any]]:
            return space.sample(), {}

        def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
            played.append(action)
            return space.sample(), 0.0, True, False, {}

    class Replaces(rlmesh.RunHooks):
        def transform_observation(self, observation: Any, **_: Any) -> Any:
            return given

        def transform_action(self, action: Any, **_: Any) -> Any:
            return given

        def on_step(self, event: rlmesh.StepEvent) -> None:
            seen.extend((event.observation, event.action))

    seen: list[Any] = []
    read: list[Any] = []
    model = rlmesh.numpy.Model(lambda observation: read.append(observation) or given)
    model.run(Echo(), episodes=1, hooks=Replaces())
    for value in (*read, *seen, *played):
        np.testing.assert_equal(value, given)


@pytest.mark.parametrize("given", [[0, 1, 2], 1, True, [1, 0.5]], ids=str)
def test_a_run_gives_a_custom_inputs_numbers_as_transform_obs_does(given: Any) -> None:
    space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
    action = adapt.Action(adapt.Actuator(adapt.ACTION_JOINT_POS, dim=2))
    tags = adapt.EnvTags(observation=adapt.StateTag(adapt.JOINT_POS), action=action)
    spec = adapt.ModelSpec({"c": adapt.Custom(lambda observation: given)}, action)
    read: list[Any] = []

    class Reads(rlmesh.numpy.Model):
        def predict(self, observation: Any) -> Any:
            read.append(observation["c"])
            return np.zeros(2, np.float32)

    Reads(spec=spec).run(adapt.tag(CountEnv(), tags), episodes=1, max_episode_steps=1)
    adapter = adapt.resolve(tags, space, space, spec)
    direct = adapter.transform_obs(np.zeros(2, np.float32))["c"]
    assert repr(read) == repr([direct]) == repr([given])
