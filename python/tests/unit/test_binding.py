from __future__ import annotations

import _thread
import subprocess
import sys
import threading
from collections.abc import Callable
from typing import Any, cast

import gymnasium  # noqa: F401
import numpy as np
import pytest
import rlmesh
import rlmesh.numpy
from rlmesh._models._view import ViewerDriver


class _TinyEnv:
    def __init__(self) -> None:
        from rlmesh import spaces

        self.observation_space = spaces.Discrete(1)
        self.action_space = spaces.Discrete(1)

    def reset(
        self, *, seed: object = None, options: object = None
    ) -> tuple[int, dict[str, object]]:
        return 0, {"seed": seed}

    def step(self, action: object) -> tuple[int, float, bool, bool, dict[str, object]]:
        return 0, 1.0, True, False, {"action": action}

    def close(self) -> None:
        pass


def test_run_drives_a_model_against_a_local_env() -> None:
    result = rlmesh.run(rlmesh.Model(lambda obs: 0), _TinyEnv(), seeds=[0, 1])
    assert isinstance(result, rlmesh.RunResult)
    assert result.num_episodes == 2
    assert result.mean_reward == 1.0


def test_run_refuses_a_bare_callable_and_takes_a_framework_model() -> None:
    with pytest.raises(TypeError, match=r"takes a Model.*rlmesh\.numpy\.Model"):
        rlmesh.run(lambda obs: 0, _TinyEnv())
    result = rlmesh.run(rlmesh.numpy.Model(lambda obs: 0), _TinyEnv())
    assert result.num_episodes == 1


def test_a_binding_steps_the_env_by_hand() -> None:
    binding = rlmesh.Model(lambda obs: 0).bind(_TinyEnv())
    assert isinstance(binding, rlmesh.Binding)
    assert binding.done is True
    _obs, info = binding.reset(seed=0)
    assert info["seed"] == 0
    assert binding.done is False
    _obs, reward, terminated, _trunc, info = binding.step()
    assert (reward, terminated, info["action"]) == (1.0, True, 0)
    assert binding.done is True
    with pytest.raises(RuntimeError, match="reset to start the next"):
        binding.step()
    binding.reset()
    assert binding.step(0)[2] is True
    binding.close()


def test_ctrl_c_interrupts_a_step_the_env_is_stuck_in() -> None:
    entered, release = threading.Event(), threading.Event()

    class _StuckEnv(_TinyEnv):
        def step(
            self, action: object
        ) -> tuple[int, float, bool, bool, dict[str, object]]:
            entered.set()
            while not release.wait(0.05):
                pass
            return super().step(action)

    def press() -> None:
        entered.wait()
        if not release.is_set():
            _thread.interrupt_main()

    with rlmesh.Model(lambda obs: 0).bind(_StuckEnv()) as binding:
        binding.reset()
        ctrl_c = threading.Thread(target=press)
        watchdog = threading.Timer(10, release.set)
        ctrl_c.start()
        watchdog.start()
        try:
            with pytest.raises(KeyboardInterrupt):
                binding.step()
            assert not release.is_set(), "the step ran to its end"
        finally:
            watchdog.cancel()
            release.set()
            entered.set()
            ctrl_c.join()


def test_a_predict_exception_keeps_its_own_type() -> None:
    def predict(obs: object) -> int:
        raise KeyError("missing_key")

    with rlmesh.Model(predict).bind(_TinyEnv()) as binding:
        binding.reset()
        with pytest.raises(KeyError, match="missing_key"):
            binding.step()


class _ForeverEnv:
    def __init__(self) -> None:
        from rlmesh import spaces

        self.observation_space = spaces.Discrete(1)
        self.action_space = spaces.Discrete(1)

    def reset(
        self, *, seed: object = None, options: object = None
    ) -> tuple[int, dict[str, object]]:
        return 0, {}

    def step(self, action: object) -> tuple[int, float, bool, bool, dict[str, object]]:
        return 0, 0.0, False, False, {}

    def close(self) -> None:
        pass


class _SkipDriver:
    def __init__(self) -> None:
        self._steps = 0

    def feed(self, *, steps: int, **_: Any) -> None:
        self._steps = steps

    def consume_skip(self) -> bool:
        return self._steps >= 1

    def quit_requested(self) -> bool:
        return False

    def pace(self) -> float:
        return 0.0

    def close(self, *, hold: bool = True) -> None:
        pass


class _QuitDriver(_SkipDriver):
    def consume_skip(self) -> bool:
        return False

    def quit_requested(self) -> bool:
        return self._steps >= 1


def test_viewer_skip_truncates_episode_without_failing() -> None:
    binding = rlmesh.Model(lambda obs: 0).bind(_ForeverEnv())
    binding._view = cast(ViewerDriver, _SkipDriver())
    binding.reset(seed=0)
    assert binding.step()[3] is False
    _obs, _reward, terminated, truncated, _info = binding.step()
    assert truncated is True
    assert terminated is False
    assert binding.done is True
    binding.close()


def test_viewer_quit_truncates_the_episode() -> None:
    binding = rlmesh.Model(lambda obs: 0).bind(_ForeverEnv())
    binding._view = cast(ViewerDriver, _QuitDriver())
    binding.reset()
    assert binding.step()[3] is False
    assert binding.step()[3] is True
    assert binding.done is True
    binding.close()


def test_a_binding_is_a_context_manager() -> None:
    with rlmesh.Model(lambda obs: 0).bind(_TinyEnv()) as binding:
        binding.reset()
        binding.step()
        assert binding.done is True


def test_a_closed_binding_rejects_any_further_use() -> None:
    binding = rlmesh.Model(lambda obs: 0).bind(_TinyEnv())
    binding.reset()
    binding.close()
    binding.close()
    with pytest.raises(RuntimeError, match="binding is closed"):
        binding.reset()
    with pytest.raises(RuntimeError, match="binding is closed"):
        binding.step(0)


def test_closing_a_binding_leaves_its_model_open() -> None:
    closes: list[int] = []
    model = rlmesh.Model(lambda obs: 0, on_close=lambda: closes.append(1))
    with model.bind(_TinyEnv()) as binding:
        binding.reset()
        binding.step()
    assert closes == []
    with model.bind(_TinyEnv()) as binding:
        binding.reset()
    model.close()
    assert closes == [1]


def test_one_shot_run_borrows_a_model_instance() -> None:
    closes: list[int] = []
    model = rlmesh.Model(lambda obs: 0, on_close=lambda: closes.append(1))
    rlmesh.run(model, _TinyEnv())
    model.run(_TinyEnv())
    assert closes == []
    model.close()
    assert closes == [1]


def test_run_and_bind_release_a_factory_built_env() -> None:
    closed: list[int] = []

    class _Env(_TinyEnv):
        def close(self) -> None:
            closed.append(1)

    class _Factory(rlmesh.EnvFactory):
        def make(self) -> object:
            return _Env()

    model = rlmesh.Model(lambda obs: 0)
    model.run(_Factory())
    assert closed == [1]
    with model.bind(_Factory()) as binding:
        binding.reset()
    assert closed == [1, 1]
    env = _Env()
    model.run(env)
    with model.bind(env) as binding:
        binding.reset()
    assert closed == [1, 1]
    model.run(env, close_env=True)
    with model.bind(env, close_env=True) as binding:
        binding.reset()
    assert closed == [1, 1, 1, 1]
    with model.bind(_Factory(), close_env=True) as binding:
        binding.reset()
    model.run(_Factory(), close_env=True)
    assert closed == [1, 1, 1, 1, 1, 1]


def test_as_model_rejects_a_non_model_source() -> None:
    from rlmesh._models.base import as_model

    with pytest.raises(TypeError, match="takes a Model"):
        as_model(object())
    with pytest.raises(TypeError, match="takes a Model"):
        as_model(lambda obs: 0)


def _spec(input_tree: Any) -> object:
    import rlmesh.adapters as adapt

    return adapt.ModelSpec(
        input=input_tree,
        output=adapt.Action(
            adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(-1.0, 1.0))
        ),
    )


def test_text_placements_covers_every_placement_and_container() -> None:
    import rlmesh.adapters as adapt
    from rlmesh._models._instruction import TextPlacement, text_placements

    assert text_placements(_spec(adapt.Text(role=adapt.INSTRUCTION))) == (
        TextPlacement((), False),
    )
    assert text_placements(
        _spec({"prompt": adapt.Text(role=adapt.INSTRUCTION, container="str")})
    ) == (TextPlacement(("prompt",), False),)
    assert text_placements(
        _spec({"prompt": adapt.Text(role=adapt.INSTRUCTION, container="list")})
    ) == (TextPlacement(("prompt",), True),)
    assert text_placements(
        _spec({"lang": {"instr": adapt.Text(role=adapt.INSTRUCTION)}})
    ) == (TextPlacement(("lang", "instr"), False),)
    assert text_placements(_spec((adapt.Text(role=adapt.INSTRUCTION),))) == (
        TextPlacement((0,), False),
    )


def test_text_placements_empty_for_specless_models() -> None:
    from rlmesh import NO_ADAPTER
    from rlmesh._models._instruction import text_placements

    assert text_placements(None) == ()
    assert text_placements(NO_ADAPTER) == ()


class _Recorder(rlmesh.RunHooks):
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.events: list[rlmesh.StepEvent] = []
        self.episode_results: list[rlmesh.EpisodeResult] = []
        self.run_results: list[rlmesh.RunResult] = []

    def on_episode_start(self, *, episode: int, seed: int | None) -> None:
        self.calls.append(("start", episode, seed))

    def on_step(self, event: rlmesh.StepEvent) -> None:
        self.calls.append(("step", event.episode, event.step))
        self.events.append(event)

    def on_episode_end(self, result: rlmesh.EpisodeResult) -> None:
        self.calls.append(("end", result.index))
        self.episode_results.append(result)

    def on_run_end(self, result: rlmesh.RunResult) -> None:
        self.calls.append(("run_end", result.num_episodes))
        self.run_results.append(result)


def test_binding_hooks_fire_in_order_with_indices_and_seeds() -> None:
    recorder = _Recorder()
    with rlmesh.Model(lambda obs: 0).bind(_TinyEnv(), hooks=recorder) as binding:
        for seed in (7, 8):
            binding.reset(seed=seed)
            binding.step()
        binding.reset(seed=9)

    assert recorder.calls == [
        ("start", 0, 7),
        ("step", 0, 0),
        ("end", 0),
        ("start", 1, 8),
        ("step", 1, 0),
        ("end", 1),
        ("start", 2, 9),
        ("end", 2),
        ("run_end", 3),
    ]
    event = recorder.events[0]
    assert event.seed == 7
    assert event.reward == 1.0
    assert event.terminated is True
    assert event.truncated is False
    assert event.observation == 0
    assert event.action == 0
    assert event.info["action"] == 0
    assert event.predict_ms >= 0.0
    assert event.step_ms >= 0.0
    first, _, last = recorder.episode_results
    assert recorder.run_results[0].episodes == tuple(recorder.episode_results)
    assert first.duration_s > 0.0 and first.predict_ms is not None
    assert last.truncated is True and last.steps == 0


def test_max_episode_steps_caps_and_truncates_each_episode() -> None:
    result = rlmesh.Model(lambda obs: 0).run(
        _ForeverEnv(), seeds=[0, 1], max_episode_steps=3
    )

    assert result.num_episodes == 2
    assert all(e.steps == 3 for e in result.episodes)
    assert all(e.truncated and not e.terminated for e in result.episodes)


def test_step_event_read_resolves_roles_against_a_tagged_env() -> None:
    import gymnasium as gym
    import numpy as np
    import rlmesh.adapters as adapt

    class _ArmEnv:
        def __init__(self) -> None:
            self.metadata: dict[str, Any] = {}
            self.observation_space = gym.spaces.Dict(
                {"eef_pos": gym.spaces.Box(-np.inf, np.inf, (3,), np.float32)}
            )
            self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)

        def reset(
            self, *, seed: object = None, options: object = None
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            return {"eef_pos": np.array([0.1, 0.2, 0.3], np.float32)}, {}

        def step(
            self, action: object
        ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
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

    class _ReadHook(rlmesh.RunHooks):
        def __init__(self) -> None:
            self.values: list[Any] = []

        def on_step(self, event: rlmesh.StepEvent) -> None:
            self.values.append(event.read(adapt.EEF_POS))

    hook = _ReadHook()
    rlmesh.run(rlmesh.RANDOM_SAMPLE, adapt.tag(_ArmEnv(), tags), hooks=hook)
    assert len(hook.values) == 1
    assert hook.values[0].shape == (3,)


def test_step_event_read_is_lazy_and_never_resolves_unless_called(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rlmesh._models._binding as binding_mod

    monkeypatch.setattr(
        binding_mod,
        "resolve_read_adapter",
        lambda *_a, **_kw: pytest.fail("read resolution must stay lazy"),
    )
    recorder = _Recorder()
    with rlmesh.Model(lambda obs: 0).bind(_TinyEnv(), hooks=recorder) as binding:
        binding.reset()
        binding.step()
    assert len(recorder.events) == 1


def _chunk4() -> rlmesh.Model:
    class _Chunky(rlmesh.Model):
        native_chunk = 4

        def predict(self, observation: object) -> int:
            return 0

        def predict_chunk(self, observation: object) -> list[int]:
            return [0, 1, 2, 3]

    return _Chunky()


@pytest.mark.parametrize(
    ("call", "message"),
    [
        pytest.param(
            lambda: rlmesh.Model(lambda obs: 0).bind(_TinyEnv(), replan_every=0),
            "replan_every must be at least 1 tick, got 0",
            id="bind-zero",
        ),
        pytest.param(
            lambda: rlmesh.run(
                rlmesh.Model(lambda obs: 0),
                _TinyEnv(),
                clock=rlmesh.Clock.stepped(replan_every=0),
            ),
            "replan_every must be at least 1 tick, got 0",
            id="run-negative",
        ),
        pytest.param(
            lambda: rlmesh.Model(lambda obs: 0).bind(_TinyEnv(), replan_every=1025),
            "replan_every=1025 ticks is above the most a run replans after, 1024",
            id="bind-over-the-bound",
        ),
        pytest.param(
            lambda: _chunk4().bind(_ForeverEnv(), replan_every=8),
            "exceeds the model's chunk of 4 actions",
            id="bind-over-the-declared-chunk",
        ),
    ],
)
def test_an_invalid_replan_every_is_rejected_at_entry(
    call: Callable[[], object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        call()


def test_a_negative_setting_is_refused_when_the_clock_is_built() -> None:
    with pytest.raises(ValueError, match="latency must be between 0 and"):
        rlmesh.Clock.stepped(latency=-1)
    with pytest.raises(ValueError, match="replan_every must be between 0 and"):
        rlmesh.Clock.stepped(replan_every=-2)
    with pytest.raises(ValueError, match="replan_every must be between 1 and"):
        rlmesh.Model(lambda obs: 0).bind(_TinyEnv(), replan_every=-2)


def test_unchunked_warning_points_at_the_caller() -> None:
    import warnings as warnings_mod

    with warnings_mod.catch_warnings(record=True) as caught:
        warnings_mod.simplefilter("always")
        binding = rlmesh.Model(lambda obs: 0).bind(_TinyEnv(), replan_every=4)
    (warning,) = [w for w in caught if "running un-chunked" in str(w.message)]
    assert warning.filename == __file__
    binding.close()


class _ShortChunk:
    def predict(self, observation: object) -> int:
        return 0

    def predict_chunk(self, observation: object, execution_horizon: int) -> list[int]:
        return [0]


@pytest.mark.parametrize(
    ("model", "category", "text"),
    [
        pytest.param(
            lambda: rlmesh.Model(lambda obs: 0),
            UserWarning,
            "replan_every=2 was requested but the model defines no "
            "predict_chunk(); running un-chunked.",
            id="unchunked",
        ),
        pytest.param(
            lambda: rlmesh.Model(_ShortChunk()),
            RuntimeWarning,
            "the model returned 1 actions where the run asked for 2, so the run replans "
            "early. Declare the model's native_chunk so a run can check its clock before "
            "it starts.",
            id="short-chunk",
        ),
    ],
)
@pytest.mark.parametrize("fail", [False, True])
def test_a_horizon_warning_is_shown_once_on_the_calling_thread(
    model: Callable[[], rlmesh.Model],
    category: type[Warning],
    text: str,
    fail: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    import warnings as warnings_mod

    shown: list[tuple[type[Warning], str, bool]] = []

    def show(message: Warning | str, category: type[Warning], *_: object) -> None:
        shown.append((category, str(message), threading.get_ident() == caller))
        if fail:
            raise TypeError("warning abort")

    caller = threading.get_ident()
    with warnings_mod.catch_warnings():
        warnings_mod.simplefilter("always")
        monkeypatch.setattr(warnings_mod, "showwarning", show)
        if fail:
            with pytest.raises(TypeError) as raised:
                model().run(_TinyEnv(), clock=rlmesh.Clock.stepped(replan_every=2))
            assert str(raised.value) == "warning abort"
        else:
            assert (
                model()
                .run(_TinyEnv(), clock=rlmesh.Clock.stepped(replan_every=2))
                .num_episodes
                == 1
            )
    assert shown == [(category, text, True)]


def test_tree_set_preserves_tuple_payloads() -> None:
    from rlmesh._models._instruction import tree_set

    out = tree_set(("keep", {"instr": "x"}), (1, "instr"), "do the task")
    assert out == ("keep", {"instr": "do the task"})
    assert isinstance(out, tuple)


class _ScalarActionEnv:
    def __init__(self) -> None:
        from rlmesh import spaces

        self.observation_space = spaces.Discrete(1)
        self.action_space = spaces.Discrete(2)
        self.actions: list[object] = []

    def reset(
        self, *, seed: object = None, options: object = None
    ) -> tuple[int, dict[str, object]]:
        self.actions = []
        return 0, {}

    def step(self, action: object) -> tuple[int, float, bool, bool, dict[str, object]]:
        self.actions.append(action)
        return 0, 1.0, len(self.actions) >= 8, False, {}

    def close(self) -> None:
        pass


def test_numpy_chunk_runs_over_a_scalar_action_space() -> None:
    import numpy as np

    class _NumpyChunky:
        def predict(self, observation: object) -> int:
            return 0

        def predict_chunk(self, observation: object, execution_horizon: int = 1) -> Any:
            return np.zeros(execution_horizon, dtype=np.int64)

    env = _ScalarActionEnv()
    result = rlmesh.run(
        rlmesh.numpy.Model(_NumpyChunky()),
        env,
        episodes=1,
        clock=rlmesh.Clock.stepped(replan_every=4),
    )
    assert result.num_episodes == 1
    assert len(env.actions) == 8
    assert all(isinstance(action, int) for action in env.actions)


def test_closed_model_is_collectable_after_a_native_run() -> None:
    import gc
    import weakref

    model = rlmesh.Model(lambda obs: 0)
    model.run(_TinyEnv(), episodes=1)
    ref = weakref.ref(model)
    model.close()
    del model
    gc.collect()

    assert ref() is None


class _ClosingEnv(_TinyEnv):
    def __init__(self, closed: list[int]) -> None:
        super().__init__()
        self._closed = closed

    def close(self) -> None:
        self._closed.append(1)


def _closing_factory(closed: list[int]) -> rlmesh.EnvFactory:
    class Factory(rlmesh.EnvFactory):
        def make(self) -> _ClosingEnv:
            return _ClosingEnv(closed)

    return Factory()


def test_run_closes_a_factory_env_when_adapter_resolution_fails() -> None:
    from rlmesh.adapters import AdapterResolutionError

    closed: list[int] = []
    model = rlmesh.Model(lambda obs: 0, spec=cast(Any, object()))
    with pytest.raises(AdapterResolutionError):
        model.run(_closing_factory(closed), episodes=1)

    assert closed == [1]


def test_bind_closes_a_factory_env_when_adapter_resolution_fails() -> None:
    from rlmesh.adapters import AdapterResolutionError

    closed: list[int] = []
    model = rlmesh.Model(lambda obs: 0, spec=cast(Any, object()))
    with pytest.raises(AdapterResolutionError):
        model.bind(_closing_factory(closed))

    assert closed == [1]


def test_closing_a_binding_releases_the_env_when_episode_end_raises() -> None:
    def fail(*_: object) -> None:
        raise ValueError("end hook failed")

    closed: list[int] = []
    model = rlmesh.Model(lambda obs: 0, on_episode_end=fail)
    binding = model.bind(_closing_factory(closed))
    binding.reset()
    with pytest.raises(Exception, match="end hook failed"):
        binding.close()
    binding.close()

    assert closed == [1]


_UR5E_JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)


@pytest.mark.parametrize(("shape", "dtype"), [((2, 3), "float32"), ((6,), "float64")])
def test_adapted_bind_and_run_hand_the_env_its_box_action(
    shape: tuple[int, ...], dtype: str
) -> None:
    import rlmesh.adapters as adapt
    from rlmesh import spaces

    class Env:
        def __init__(self) -> None:
            self.observation_space = spaces.Dict(
                {"q": spaces.Box(-np.inf, np.inf, (6,))}
            )
            self.action_space = spaces.Box(-1, 1, shape, dtype=dtype)
            self.seen: list[tuple[tuple[int, ...], str]] = []

        def reset(self, *, seed: object = None, options: object = None) -> object:
            return {"q": np.zeros(6, np.float32)}, {}

        def step(self, action: Any) -> object:
            self.seen.append((tuple(action.shape), str(action.dtype)))
            return {"q": np.zeros(6, np.float32)}, 0.0, True, False, {}

        def close(self) -> None:
            pass

    action = adapt.Action(
        adapt.Actuator(adapt.ACTION_JOINT_POS, dim=6, labels=_UR5E_JOINTS)
    )
    spec = adapt.ModelSpec(
        input={"q": adapt.State(adapt.JOINT_POS, labels=_UR5E_JOINTS)},
        output=action,
    )
    tags = adapt.EnvTags(
        observation={"q": adapt.StateTag(adapt.JOINT_POS, labels=_UR5E_JOINTS)},
        action=action,
    )

    def model() -> rlmesh.numpy.Model[Any, Any]:
        return rlmesh.numpy.Model(
            lambda payload: np.arange(6, dtype=np.float32) / 10.0, spec=spec
        )

    bound_env = adapt.tag(Env(), tags)
    with model().bind(bound_env) as binding:
        binding.reset()
        binding.step()
    run_env = adapt.tag(Env(), tags)
    model().run(run_env, episodes=1)

    assert bound_env.seen == run_env.seen == [(shape, dtype)]


def test_an_authored_close_fires_once_and_drops_the_worker() -> None:
    import gc
    import weakref

    calls: list[str] = []

    class WithSuper(rlmesh.Model[Any, Any]):
        def predict(self, obs: Any) -> Any:
            return 0

        def close(self) -> None:
            calls.append("with")
            super().close()

    class WithoutSuper(rlmesh.Model[Any, Any]):
        def predict(self, obs: Any) -> Any:
            return 0

        def close(self) -> None:
            calls.append("without")

    for cls, expected in ((WithSuper, ["with"]), (WithoutSuper, ["without"])):
        calls.clear()
        model = cls()
        model.run(_TinyEnv(), episodes=1)
        ref = weakref.ref(model)
        model.close()
        assert calls == expected
        del model
        gc.collect()
        assert ref() is None, cls.__name__


@pytest.mark.parametrize("value", [0.75, 130.0])
def test_adapted_bind_and_run_refuse_an_action_the_env_int_box_cannot_hold(
    value: float,
) -> None:
    import rlmesh.adapters as adapt
    from rlmesh import spaces

    class Env:
        def __init__(self) -> None:
            self.observation_space = spaces.Dict(
                {"q": spaces.Box(-np.inf, np.inf, (6,))}
            )
            self.action_space = spaces.Box(-128, 127, (6,), dtype="int8")

        def reset(self, *, seed: object = None, options: object = None) -> object:
            return {"q": np.zeros(6, np.float32)}, {}

        def step(self, action: Any) -> object:
            raise AssertionError(f"env stepped with {action!r}")

        def close(self) -> None:
            pass

    action = adapt.Action(
        adapt.Actuator(adapt.ACTION_JOINT_POS, dim=6, labels=_UR5E_JOINTS)
    )
    spec = adapt.ModelSpec(
        input={"q": adapt.State(adapt.JOINT_POS, labels=_UR5E_JOINTS)},
        output=action,
    )
    tags = adapt.EnvTags(
        observation={"q": adapt.StateTag(adapt.JOINT_POS, labels=_UR5E_JOINTS)},
        action=action,
    )
    model = rlmesh.numpy.Model(
        lambda payload: np.full(6, value, dtype=np.float32), spec=spec
    )
    with model.bind(adapt.tag(Env(), tags)) as binding:
        binding.reset()
        with pytest.raises(Exception):
            binding.step()
    with pytest.raises(Exception):
        model.run(adapt.tag(Env(), tags), episodes=1)


def test_random_sample_seeds_its_sampler_with_each_episode_seed() -> None:
    from rlmesh import spaces

    class _WideEnv(_ForeverEnv):
        def __init__(self) -> None:
            super().__init__()
            self.action_space = spaces.Discrete(1_000_000)
            self.actions: list[object] = []

        def step(
            self, action: object
        ) -> tuple[int, float, bool, bool, dict[str, object]]:
            self.actions.append(action)
            return super().step(action)

    def actions(seed: int) -> list[object]:
        env = _WideEnv()
        with rlmesh.Model(rlmesh.RANDOM_SAMPLE).bind(env) as binding:
            binding.reset(seed=seed)
            for _ in range(4):
                binding.step()
        return env.actions

    assert actions(11) == actions(11)
    assert actions(11) != actions(12)


@pytest.mark.parametrize("operation", ["run", "model_run", "model_bind"])
@pytest.mark.parametrize(
    ("entrypoint", "cause_type"),
    [
        ("_rlmesh_missing_entrypoint_module:transform", ImportError),
        ("builtins:_rlmesh_missing_transform", AttributeError),
    ],
)
def test_model_run_and_bind_wrap_custom_entrypoint_lookup_failure(
    operation: str, entrypoint: str, cause_type: type[Exception]
) -> None:
    import rlmesh.adapters as adapt

    class TaggedEnv(_TinyEnv):
        def __init__(self) -> None:
            self.observation_space = rlmesh.spaces.Box(-1, 1, [1])
            self.action_space = rlmesh.spaces.Box(-1, 1, [1])

    action = adapt.Action(adapt.Actuator(adapt.ACTION_GRIPPER, dim=1))
    env = adapt.tag(
        TaggedEnv(),
        adapt.EnvTags(observation=adapt.StateTag(adapt.JOINT_POS), action=action),
    )
    spec = adapt.ModelSpec(input=adapt.Custom(entrypoint=entrypoint), output=action)
    model = rlmesh.Model(lambda obs: 0, spec=spec, trust_entrypoints=True)
    try:
        with pytest.raises(adapt.AdapterResolutionError, match=entrypoint) as caught:
            if operation == "run":
                rlmesh.run(model, env)
            elif operation == "model_run":
                model.run(env)
            else:
                model.bind(env).close()
        assert isinstance(caught.value.__cause__, cause_type)
    finally:
        model.close()


def test_a_binding_replays_a_chunk_and_ends_each_episode_on_the_model() -> None:
    calls: list[str] = []

    class Chunky(rlmesh.Model):
        def predict(self, observation: object) -> int:
            return 0

        def predict_chunk(self, observation: object) -> list[int]:
            calls.append("chunk")
            return [0, 0, 0]

        def on_episode_end(self, episode_id: str = "") -> None:
            calls.append("end")

    with Chunky().bind(_ForeverEnv(), replan_every=3) as binding:
        binding.reset()
        for _ in range(4):
            binding.step()
        binding.step(0)
        binding.step()
        binding.reset()
    assert calls == ["chunk", "chunk", "chunk", "end", "end"]


def test_reset_options_reach_the_env_under_the_callers() -> None:
    received: list[object] = []

    class OptionsEnv(_TinyEnv):
        def reset(
            self, *, seed: object = None, options: object = None
        ) -> tuple[int, dict[str, object]]:
            received.append(options)
            return 0, {}

    class Perturb(rlmesh.Model):
        def predict(self, observation: object) -> int:
            return 0

        def reset_options(self, episode: Any) -> dict[str, Any]:
            return {"friction": 0.5, "mass": 1.0}

    with Perturb().bind(OptionsEnv()) as binding:
        binding.reset(options={"mass": 2.0})
    assert received == [{"friction": 0.5, "mass": 2.0}]


def test_a_binding_drives_one_lane() -> None:
    class VectorEnv:
        num_envs = 2

        def __init__(self) -> None:
            from rlmesh import spaces

            self.single_observation_space = spaces.Discrete(1)
            self.single_action_space = spaces.Discrete(1)

        def reset(self, *, seed: object = None, options: object = None) -> object:
            return [0, 0], {}

        def step(self, actions: object) -> object:
            return [0, 0], [0.0, 0.0], [True, True], [False, False], {}

        def close(self) -> None:
            pass

    with pytest.raises(ValueError, match="drives one env lane"):
        rlmesh.Model(lambda obs: 0).bind(VectorEnv())


def test_the_0_1_session_shapes_name_bind() -> None:
    model = rlmesh.Model(lambda obs: 0)
    for call in (
        lambda: model.session(_TinyEnv()),
        lambda: rlmesh.session(model, _TinyEnv()),
        lambda: rlmesh.Session(),
        lambda: rlmesh.SandboxModel("image://m:latest").session(_TinyEnv()),
    ):
        with pytest.raises(TypeError, match=r"bind\(target\)"):
            call()


@pytest.mark.parametrize("second", ["the same binding", "another binding"])
def test_two_calls_that_fail_at_once_each_raise_their_own_error(second: str) -> None:
    class MineError(Exception):
        pass

    class TheirsError(Exception):
        pass

    class Raises(rlmesh.RunHooks):
        def __init__(self, error: type[Exception]) -> None:
            self.error = error

        def transform_action(self, action: Any, *, episode: int, step: int) -> Any:
            if self.error is TheirsError:
                answered.set()
            raise self.error

    kept, answered = threading.Event(), threading.Event()

    class Slow(rlmesh.Model):
        def predict(self, observation: Any) -> Any:
            return 0

        def on_episode_end(self, episode_id: str = "") -> None:
            # A failed step ends the episode before it raises.
            if stepping and not kept.is_set():
                kept.set()
                answered.wait(20)

    stepping = False
    model = Slow()
    mine = model.bind(_TinyEnv(), hooks=Raises(MineError))
    theirs = model.bind(_TinyEnv(), hooks=Raises(TheirsError))
    mine.reset()
    theirs.reset()
    raised: list[BaseException] = []

    def call() -> None:
        assert kept.wait(20)
        try:
            (mine if second == "the same binding" else theirs).step(0)
        except Exception as error:
            raised.append(error)
        answered.set()

    thread = threading.Thread(target=call)
    thread.start()
    stepping = True
    try:
        with pytest.raises(MineError):
            mine.step()
        thread.join()
    finally:
        mine.close()
        theirs.close()
    refused = second == "the same binding"
    assert type(raised[0]) is (RuntimeError if refused else TheirsError)
    assert not refused or "already in progress" in str(raised[0])


@pytest.mark.parametrize("call", ["step", "run", "routes"])
def test_a_binding_is_called_while_another_call_makes_its_error(call: str) -> None:
    program = """
import builtins, sys, threading
import gymnasium as gym
import rlmesh

class Oops(Exception):
    # Runs while the error an env's Oops arrives as is made.
    def __init_subclass__(cls):
        making.set()
        assert called.wait(20)
Oops.__module__ = "builtins"
builtins.Oops = Oops
making, called = threading.Event(), threading.Event()

class Env(gym.Env):
    observation_space = action_space = gym.spaces.Discrete(3)
    def __init__(self, fails):
        self.fails = fails
    def reset(self, **_):
        return 0, {}
    def step(self, action):
        if self.fails:
            raise Oops
        return 0, 0.0, False, False, {}

failing, fine = (rlmesh.EnvServer(Env(fails), "127.0.0.1:0") for fails in (True, False))
failing.start()
fine.start()
model = rlmesh.Model(lambda _: 1)
other = model.bind(fine.address)
other.reset()
def call_other():
    making.wait()
    other.step(1)
    called.set()
threading.Thread(target=call_other, daemon=True).start()
try:
    if sys.argv[1] == "step":
        binding = model.bind(failing.address)
        binding.reset()
        binding.step(1)
    elif sys.argv[1] == "run":
        model.run(failing.address, episodes=1)
    else:
        raise model.run_routes([failing.address], episodes=1)[0]
except Oops:
    assert called.is_set()
else:
    raise AssertionError("no error")
"""
    # A process of its own: a deadlock over Python's lock could not be timed out from within.
    subprocess.run([sys.executable, "-c", program, call], check=True, timeout=60)


@pytest.mark.parametrize("env", ["Env()", "server.address"])
def test_a_program_that_fails_with_a_binding_open_ends(env: str) -> None:
    ended = _fails_with_a_binding_open(env, step="pass", ends="pass")
    assert ended.returncode == 1
    assert ended.stdout == "episode end\n"
    assert ended.stderr.endswith("KeyError: 'mine'\n"), ended.stderr


@pytest.mark.parametrize(
    ("step", "ends"),
    [("pass", "threading.Event().wait()"), ("stuck.set(); time.sleep(1000)", "pass")],
)
def test_a_program_does_not_wait_for_a_binding_that_does_not_close(
    step: str, ends: str
) -> None:
    ended = _fails_with_a_binding_open("server.address", step=step, ends=ends)
    assert "KeyError: 'mine'\n" in ended.stderr


def _fails_with_a_binding_open(
    env: str, *, step: str, ends: str
) -> subprocess.CompletedProcess[str]:
    program = f"""
import threading, time
import gymnasium as gym
import rlmesh
from rlmesh._models import _serving

stuck = threading.Event()
class Env(gym.Env):
    observation_space = action_space = gym.spaces.Discrete(3)
    def reset(self, **_):
        return 0, {{}}
    def step(self, action):
        {step}
        return 0, 0.0, False, False, {{}}
class Model(rlmesh.Model):
    def predict(self, observation):
        return 1
    def on_episode_end(self, episode_id=""):
        print("episode end", flush=True)
        {ends}
def main():
    server = rlmesh.EnvServer(Env(), "127.0.0.1:0")
    server.start()
    binding = Model().bind({env})
    binding.reset()
    if {"stuck" in step}:
        threading.Thread(target=binding.step, daemon=True).start()
        assert stuck.wait(20)
    else:
        binding.step()
    raise KeyError("mine")
_serving._LIMIT_S = 0.5 if {"wait" in ends} else 5.0
main()
"""
    # A process of its own, as it is about its end.
    return subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, timeout=60
    )
