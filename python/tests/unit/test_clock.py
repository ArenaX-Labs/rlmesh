from __future__ import annotations

import dataclasses
import datetime
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
from rlmesh import adapters as adapt
from rlmesh.numpy import Model


class _Env(gym.Env[Any, Any]):
    def __init__(self, tick_hz: float | None = 50) -> None:
        self.observation_space = gym.spaces.Box(0.0, 100.0, (1,), np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self.metadata = {} if tick_hz is None else {rlmesh.ENV_TICK_HZ_KEY: tick_hz}
        self._t = 0

    def reset(self, *, seed: Any = None, options: Any = None) -> tuple[Any, Any]:
        super().reset(seed=seed)
        self._t = 0
        return np.array([0.0], np.float32), {}

    def step(self, action: Any) -> tuple[Any, Any, Any, Any, Any]:
        self._t += 1
        return np.array([self._t], np.float32), 1.0, self._t >= 16, False, {}


class _Chunks(Model):
    native_chunk = 16

    def predict_chunk(self, observation: Any) -> Any:
        return np.zeros(16, np.int64)


def test_each_clock_takes_only_its_own_settings() -> None:
    assert repr(rlmesh.Clock.stepped()) == "Clock.stepped()"
    assert (
        repr(rlmesh.Clock.stepped(replan_every=8, latency=2))
        == "Clock.stepped(replan_every=8, latency=2)"
    )
    assert (
        repr(rlmesh.Clock.wall(replan_every="100ms"))
        == 'Clock.wall(replan_every="100ms")'
    )
    assert repr(rlmesh.Clock.stepped(latency=datetime.timedelta(milliseconds=40))) == (
        'Clock.stepped(latency="40ms")'
    )
    assert rlmesh.Clock.stepped().name == "stepped"
    assert rlmesh.Clock.wall().name == "wall"
    with pytest.raises(TypeError):
        rlmesh.Clock.wall(latency=2)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        rlmesh.Clock.stepped(8)  # type: ignore[misc]


def test_equal_clocks_compare_and_hash_equal() -> None:
    a = rlmesh.Clock.stepped(replan_every=8, latency=2)
    b = rlmesh.Clock.stepped(replan_every=8, latency=2)
    assert a == b
    assert hash(a) == hash(b)
    assert a != rlmesh.Clock.stepped(replan_every=8)
    assert rlmesh.Clock.stepped(replan_every="100ms") == rlmesh.Clock.stepped(
        replan_every=datetime.timedelta(seconds=0.1)
    )


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"replan_every": True}, TypeError, "got a bool"),
        ({"replan_every": 1.5}, TypeError, "got float"),
        ({"latency": -1}, ValueError, "latency must be between 0 and"),
        ({"latency": "2 ticks"}, ValueError, "is neither ticks nor a time"),
        (
            {"latency": datetime.timedelta(seconds=-1)},
            ValueError,
            "latency must be a time of at least 0",
        ),
    ],
)
def test_a_setting_that_is_neither_ticks_nor_a_time_is_refused(
    kwargs: dict[str, Any], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        rlmesh.Clock.stepped(**kwargs)


def test_a_run_reports_the_clock_it_followed() -> None:
    result = _Chunks().run(
        _Env(), clock=rlmesh.Clock.stepped(replan_every=8, latency=2)
    )
    assert result.clock is not None
    assert str(result.clock) == (
        "clock     stepped, 50 Hz ticks (env)\n"
        "replan    every 8 ticks (160 ms); model chunk 16; env chunk 1\n"
        "latency   2 ticks simulated (40 ms), elapsed actions dropped\n"
        f"env       {result.clock.transport}\n"
        "late      never (the world waits)"
    )
    transport = result.clock.transport
    assert transport is not None and (transport.kind, transport.reason) == (
        "plays",
        None,
    )
    assert transport.plays > 0
    assert (result.clock.replan_every, result.clock.latency) == (8, 2)
    assert (result.clock.tick_hz, result.clock.model_chunk) == (50.0, 16)


def test_a_run_transport_is_an_env_transport_matched_by_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rlmesh import EnvTransport

    monkeypatch.setenv("RLMESH_ENV_PLAY", "0")
    result = _Chunks().run(_Env(), clock=rlmesh.Clock.stepped(replan_every=8))
    assert result.clock is not None
    match result.clock.transport:
        case EnvTransport(kind="per_tick", reason="switch", plays=0) as transport:
            assert transport.stepped_ticks == 16
        case other:
            pytest.fail(f"unexpected transport {other!r}")


def test_a_time_resolves_at_the_env_tick_rate() -> None:
    clock = rlmesh.Clock.stepped(replan_every="160ms", latency="40ms")
    result = _Chunks().run(_Env(), clock=clock)
    assert result.clock is not None
    assert (result.clock.replan_every, result.clock.latency) == (8, 2)


def test_a_time_is_refused_against_an_env_with_no_tick_rate() -> None:
    with pytest.raises(ValueError, match="the env declares no tick rate"):
        _Chunks().run(
            _Env(tick_hz=None), clock=rlmesh.Clock.stepped(replan_every="100ms")
        )


def test_no_clock_is_a_stepped_run_at_the_model_cadence_with_no_latency() -> None:
    result = _Chunks().run(_Env(tick_hz=None))
    assert result.clock is not None
    assert str(result.clock) == (
        "clock     stepped, ticks at no declared rate\n"
        "replan    every 1 tick; model chunk 16; env chunk 1\n"
        "latency   none (the model is charged no ticks)\n"
        "env       one request per tick: the run replans every tick\n"
        "late      never (the world waits)"
    )
    transport = result.clock.transport
    assert transport is not None
    assert (transport.kind, transport.reason) == ("per_tick", "replans_every_tick")


def test_the_schedule_rules_refuse_naming_both_numbers() -> None:
    with pytest.raises(ValueError, match="latency=9 ticks exceeds replan_every=8"):
        _Chunks().run(_Env(), clock=rlmesh.Clock.stepped(replan_every=8, latency=9))
    with pytest.raises(
        ValueError, match="replan_every=32 ticks exceeds the model's chunk of 16"
    ):
        _Chunks().run(_Env(), clock=rlmesh.Clock.stepped(replan_every=32))


def test_the_wall_clock_refuses_an_env_and_what_the_stepped_clock_owns() -> None:
    wall = rlmesh.Clock.wall(replan_every="100ms")
    with pytest.raises(ValueError, match=r"this is an\s+env object: .*stepped clock"):
        _Chunks().run(_Env(), clock=wall)
    for setting in (
        {"episodes": 2},
        {"seeds": [1]},
        {"max_episode_steps": 5},
        {"max_episode_seconds": 1.0},
        {"trial_index_base": 3},
        {"suites": ["classical"]},
        {"post_quantum_integrity": True},
        {"close_env": True},
        {"view": "http"},
    ):
        (name,) = setting
        with pytest.raises(ValueError, match=rf"{name} is refused: .*wall clock"):
            _Chunks().run("127.0.0.1:1/arm", clock=wall, **setting)  # type: ignore[arg-type]


def test_the_stepped_clock_refuses_what_the_wall_clock_owns() -> None:
    for setting in (
        {"duration": 1.0},
        {"mode": "shadow"},
        {"priority": "operator"},
        {"resume": "auto"},
    ):
        (name,) = setting
        with pytest.raises(ValueError, match=rf"{name} is refused: .*wall clock"):
            _Chunks().run(_Env(), **setting)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="scripted, model or operator"):
        _Chunks().run(_Env(), priority="boss")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="duration is a time above 0"):
        _Chunks().run(_Env(), duration=0)


def test_max_age_is_a_time() -> None:
    assert (
        repr(rlmesh.Clock.wall(tick_hz=10, max_age="200ms"))
        == 'Clock.wall(tick_hz=10, max_age="200ms")'
    )
    for wrong in (3, "0ms"):
        with pytest.raises(ValueError, match="max_age takes a time above 0"):
            rlmesh.Clock.wall(max_age=wrong)  # type: ignore[arg-type]


def test_the_old_run_settings_are_gone() -> None:
    with pytest.raises(TypeError):
        _Chunks().run(_Env(), execution_horizon=2)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        _Chunks().run(_Env(), inference_delay=1)  # type: ignore[call-arg]


class _Swing(Model):
    native_chunk = 4

    def predict_chunk(self, observation: Any) -> Any:
        return np.zeros((4, 1), np.float32)


def test_render_fps_is_a_display_rate_and_never_turns_a_time_into_ticks() -> None:
    pendulum = gym.make("Pendulum-v1")
    assert pendulum.metadata["render_fps"] == 30
    with pytest.raises(ValueError, match="the env declares no tick rate") as refused:
        _Swing().run(
            pendulum,
            episodes=1,
            max_episode_steps=4,
            clock=rlmesh.Clock.stepped(replan_every="100ms"),
        )
    assert "Ticks always work" in str(refused.value)
    assert rlmesh.ENV_TICK_HZ_KEY in str(refused.value)


def test_a_wrapped_gymnasium_env_declares_its_step_rate_in_its_metadata() -> None:
    pendulum = gym.make("Pendulum-v1")
    pendulum.metadata = {**pendulum.metadata, rlmesh.ENV_TICK_HZ_KEY: 20}
    result = _Swing().run(
        pendulum,
        episodes=1,
        max_episode_steps=4,
        clock=rlmesh.Clock.stepped(replan_every="100ms"),
    )
    assert result.clock is not None
    assert (result.clock.replan_every, result.clock.tick_hz) == (2, 20.0)


def test_an_env_factory_declares_its_step_rate_as_tick_hz() -> None:
    class Pendulum(rlmesh.EnvFactory):
        tick_hz: ClassVar[float | None] = 20

        def make(self) -> Any:
            return gym.make("Pendulum-v1")

    env = Pendulum().make()
    assert env.metadata[rlmesh.ENV_TICK_HZ_KEY] == 20.0
    result = _Swing().run(
        Pendulum(),
        episodes=1,
        max_episode_steps=4,
        clock=rlmesh.Clock.stepped(replan_every="100ms"),
    )
    assert result.clock is not None
    assert result.clock.replan_every == 2
    with pytest.raises(TypeError, match="tick_hz must be a positive number"):

        class _Bad(rlmesh.EnvFactory):
            tick_hz: ClassVar[float | None] = 0

            def make(self) -> Any:
                return gym.make("Pendulum-v1")


def test_an_env_factory_declares_its_chunk() -> None:
    class Chunked(rlmesh.EnvFactory):
        chunk: ClassVar[int | None] = 16

        def make(self) -> Any:
            return gym.make("Pendulum-v1")

    assert Chunked().make().metadata[rlmesh.ENV_CHUNK_KEY] == 16
    for bad in (0, 2.0, True, 1025):
        with pytest.raises(
            TypeError, match="chunk must be a whole number of actions from 1 to 1024"
        ):
            type(
                "_Bad",
                (rlmesh.EnvFactory,),
                {"chunk": bad, "make": lambda self: gym.make("Pendulum-v1")},
            )


@pytest.mark.parametrize(("bad", "shown"), [(1025, "=1025,"), ("4", '="4",')])
def test_a_run_refuses_an_env_whose_metadata_declares_no_usable_chunk(
    bad: object, shown: str
) -> None:
    pendulum = gym.make("Pendulum-v1")
    pendulum.metadata = {**pendulum.metadata, rlmesh.ENV_CHUNK_KEY: bad}
    with pytest.raises(ValueError, match="from 1 to 1024") as refused:
        rlmesh.Model(rlmesh.RANDOM_SAMPLE).run(pendulum, episodes=1)
    assert shown in str(refused.value)
    assert not str(refused.value).startswith("serve failed")


def test_a_served_env_carries_its_step_rate_to_the_driver() -> None:
    pendulum = gym.make("Pendulum-v1")
    pendulum.metadata = {**pendulum.metadata, rlmesh.ENV_TICK_HZ_KEY: 20}
    server = rlmesh.EnvServer(pendulum, ":0/env")
    server.start()
    try:
        result = _Swing().run(
            server.address,
            episodes=1,
            max_episode_steps=4,
            clock=rlmesh.Clock.stepped(replan_every="100ms"),
        )
    finally:
        server.shutdown()
    assert result.clock is not None
    assert (result.clock.replan_every, result.clock.tick_hz) == (2, 20.0)


def test_a_run_gives_the_step_rate_of_an_env_that_declares_none() -> None:
    clock = rlmesh.Clock.stepped(replan_every="100ms", tick_hz=20)
    assert repr(clock) == 'Clock.stepped(replan_every="100ms", tick_hz=20)'
    result = _Chunks().run(_Env(tick_hz=None), clock=clock)
    assert result.clock is not None
    assert (result.clock.replan_every, result.clock.tick_hz_given) == (2, True)
    assert str(result.clock).startswith("clock     stepped, 20 Hz ticks (given)\n")
    with pytest.raises(ValueError, match="tick_hz=20 contradicts the env's declared"):
        _Chunks().run(_Env(tick_hz=30), clock=clock)
    with pytest.raises(ValueError, match="tick_hz must be a positive number"):
        rlmesh.Clock.stepped(tick_hz=0)


def test_a_time_a_caller_can_type_resolves_and_a_refusal_suggests_ticks() -> None:
    clock = rlmesh.Clock.stepped(replan_every="33.333ms")
    result = _Chunks().run(_Env(tick_hz=30), clock=clock)
    assert result.clock is not None
    assert result.clock.replan_every == 1
    third = rlmesh.Clock.stepped(replan_every=datetime.timedelta(seconds=1 / 3))
    result = _Chunks().run(_Env(tick_hz=30), clock=third)
    assert result.clock is not None
    assert result.clock.replan_every == 10
    with pytest.raises(ValueError) as refused:
        _Chunks().run(_Env(tick_hz=30), clock=rlmesh.Clock.stepped(replan_every="20ms"))
    assert str(refused.value) == (
        "replan_every=20 ms is shorter than one tick at 30 Hz; "
        "give replan_every=1 (33.333 ms)"
    )


_ACTION = adapt.Action(adapt.Actuator(adapt.ACTION_JOINT_POS, dim=1))
_TAGS = adapt.EnvTags(adapt.StateTag(adapt.JOINT_POS), _ACTION)


class _Joint(gym.Env[Any, Any]):
    metadata: ClassVar[dict[str, Any]] = {rlmesh.ENV_TICK_HZ_KEY: 50}

    def __init__(self) -> None:
        self.observation_space = gym.spaces.Box(-10.0, 10.0, (1,), np.float32)
        self.action_space = gym.spaces.Box(-10.0, 10.0, (1,), np.float32)
        self._t = 0

    def reset(self, *, seed: Any = None, options: Any = None) -> tuple[Any, Any]:
        super().reset(seed=seed)
        self._t = 0
        return np.zeros(1, np.float32), {}

    def step(self, action: Any) -> tuple[Any, Any, Any, Any, Any]:
        self._t += 1
        return np.zeros(1, np.float32), 0.0, self._t >= 16, False, {}


def _declared(execution: int) -> Model:
    class Declared(Model):
        native_chunk = 8
        spec = adapt.ModelSpec(
            adapt.State(adapt.JOINT_POS, dim=1),
            _ACTION,
            timing=adapt.Timing(execution=execution),
        )

        def predict_chunk(self, observation: Any, execution_horizon: int) -> Any:
            return np.zeros((8, 1), np.float32)

    return Declared()


def test_with_no_clock_a_run_follows_the_model_declared_cadence() -> None:
    result = _declared(4).run(adapt.tag(_Joint(), _TAGS), episodes=1)
    assert result.clock is not None
    assert result.clock.replan_every == 4


def test_a_stepped_run_takes_no_rate_and_no_advisory_from_the_spec_s_tick_hz() -> None:
    model = _declared(4)
    spec = model.spec
    assert isinstance(spec, adapt.ModelSpec)
    plain = model.run(adapt.tag(_Joint(), _TAGS), episodes=1)
    timing = adapt.Timing(execution=4, tick_hz=3)
    model.spec = dataclasses.replace(spec, timing=timing)
    timed = model.run(adapt.tag(_Joint(), _TAGS), episodes=1)
    assert str(timed.clock) == str(plain.clock)
    assert timed.advisories == plain.advisories


def test_a_stepped_run_adapts_by_the_spec_the_model_has_when_it_starts() -> None:
    model = _declared(4)
    model.run(adapt.tag(_Joint(), _TAGS), episodes=1)
    other = adapt.State("proprio/nothing", dim=1)
    model.spec = adapt.ModelSpec(other, _ACTION)
    with pytest.raises(adapt.AdapterResolutionError, match="proprio/nothing"):
        model.run(adapt.tag(_Joint(), _TAGS), episodes=1)


def test_an_explicit_replan_every_wins_over_an_invalid_declared_cadence() -> None:
    model = _declared(16)
    with pytest.raises(ValueError, match="exceeds the model's declared native_chunk=8"):
        model.run(adapt.tag(_Joint(), _TAGS), episodes=1)
    result = model.run(
        adapt.tag(_Joint(), _TAGS),
        episodes=1,
        clock=rlmesh.Clock.stepped(replan_every=4),
    )
    assert result.clock is not None
    assert result.clock.replan_every == 4


class _Single(Model):
    def predict(self, observation: Any) -> Any:
        return 0


def test_a_model_with_no_chunked_predict_reports_the_cadence_it_ran() -> None:
    with pytest.warns(UserWarning, match="replan_every=8 was requested"):
        result = _Single().run(
            _Env(), clock=rlmesh.Clock.stepped(replan_every=8, latency=2)
        )
    assert result.clock is not None
    assert (result.clock.replan_every, result.clock.latency) == (1, 1)
    assert result.clock.note == (
        "the model defines no predict_chunk(), so it replanned every tick: "
        "replan_every=8 ran as 1 and latency=2 as 1"
    )
    assert str(result.clock).endswith("\nnote      " + result.clock.note)


def test_a_time_gets_the_same_warning_and_checks_as_ticks() -> None:
    with pytest.warns(UserWarning, match="replan_every=8 was requested"):
        _Single().run(_Env(), clock=rlmesh.Clock.stepped(replan_every="160ms"))
    with pytest.raises(ValueError, match="exceeds the model's chunk of 16"):
        _Chunks().run(_Env(), clock=rlmesh.Clock.stepped(replan_every="400ms"))


def test_a_refused_time_closes_the_env_when_asked() -> None:
    closed: list[bool] = []

    class Closing(_Env):
        def close(self) -> None:
            closed.append(True)

    with pytest.raises(ValueError, match="exceeds the model's chunk of 16"):
        _Chunks().run(
            Closing(),
            close_env=True,
            clock=rlmesh.Clock.stepped(replan_every="400ms"),
        )
    assert closed == [True]


def test_close_env_on_an_address_is_refused_before_the_clock_is_resolved() -> None:
    server = rlmesh.EnvServer(_Env(), ":0/env")
    server.start()
    try:
        with pytest.raises(
            ValueError, match="close_env=True on a session address is gone"
        ):
            _Chunks().run(
                server.address,
                close_env=True,
                clock=rlmesh.Clock.stepped(replan_every="400ms"),
            )
    finally:
        server.shutdown()


def test_merged_results_keep_each_route_clock() -> None:
    a = _Chunks().run(_Env(tick_hz=20), clock=rlmesh.Clock.stepped(replan_every=2))
    b = _Chunks().run(_Env(tick_hz=30), clock=rlmesh.Clock.stepped(replan_every=3))
    twice = rlmesh.RunResult.merge([a, a]).clock
    assert twice is not None and a.clock is not None
    assert str(twice).split("\n")[:3] == str(a.clock).split("\n")[:3]
    assert twice.note is None
    assert twice.transport is not None and a.clock.transport is not None
    assert twice.transport.kind == a.clock.transport.kind
    assert twice.transport.played_ticks == 2 * a.clock.transport.played_ticks
    merged = rlmesh.RunResult.merge([a, b]).clock
    assert merged is not None
    assert merged.replan_every == 2
    assert merged.note == (
        "the routes followed different clocks, so this is the first one's: "
        "route 0: replan every 2 ticks, latency 0 ticks at 20 Hz; "
        "route 1: replan every 3 ticks, latency 0 ticks at 30 Hz"
    )


def test_the_wall_clock_is_experimental() -> None:
    assert "Experimental" in (rlmesh.Clock.wall.__doc__ or "")


class _Ticks(_Env):
    """A 16-step episode that records the action played on each tick."""

    def __init__(self) -> None:
        super().__init__()
        self.played: list[int] = []

    def step(self, action: Any) -> tuple[Any, Any, Any, Any, Any]:
        self.played.append(int(action))
        return super().step(action)


class _Observing(Model):
    """Chunk ``k`` of an episode is 16 actions of ``k % 2``, computed from tick ``observed[k]``."""

    native_chunk = 16

    def __init__(self, execution_horizon: int | None = None) -> None:
        super().__init__()
        self.execution_horizon = execution_horizon
        self.observed: list[int] = []

    def predict_chunk(self, observation: Any) -> Any:
        self.observed.append(int(observation[0]))
        return np.full(16, (len(self.observed) - 1) % 2, np.int64)


def test_a_timed_clock_plays_each_chunk_from_the_tick_its_latency_names() -> None:
    env, model = _Ticks(), _Observing()
    clock = rlmesh.Clock.stepped(replan_every="160ms", latency="40ms")
    model.run(env, clock=clock)
    assert model.observed == [0, 6, 14]
    assert env.played == [0] * 8 + [1] * 8


def test_with_no_clock_a_run_plays_the_model_declared_cadence() -> None:
    env, model = _Ticks(), _Observing(execution_horizon=4)
    result = model.run(env)
    assert result.clock is not None
    assert result.clock.replan_every == 4
    assert model.observed == [0, 4, 8, 12]
    assert env.played == ([0] * 4 + [1] * 4) * 2


@pytest.mark.parametrize(
    "key", ["inference_delay", "execution_horizon", "prefetch_lead"]
)
def test_a_removed_setting_in_a_route_dict_is_refused_naming_its_replacement(
    key: str,
) -> None:
    with pytest.raises(
        TypeError, match=rf"{key} is gone in rlmesh 0\.2: .*Clock\.stepped"
    ):
        _Chunks()._run_routes([(_Env(), {"episodes": 1, key: 1})])  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("flag", [True, False])
def test_bind_refuses_a_boolean_cadence_as_the_clock_does(flag: bool) -> None:
    with pytest.raises(TypeError) as clock_refusal:
        rlmesh.Clock.stepped(replan_every=flag)
    with pytest.raises(TypeError) as bind_refusal:
        _Chunks().bind(_Env(), replan_every=flag)
    assert str(bind_refusal.value) == str(clock_refusal.value)
