from __future__ import annotations

import warnings
from typing import Any, cast

import gymnasium as gym
import pytest
import rlmesh
from gymnasium.vector import AutoresetMode, SyncVectorEnv


class Walk(gym.Env[Any, Any]):
    observation_space = gym.spaces.Discrete(2)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed: int | None = None, options: Any = None) -> Any:
        super().reset(seed=seed)
        return 0, {}

    def step(self, action: Any) -> Any:
        return 0, 1.0, True, False, {}


MODEL = cast("Any", rlmesh.Model(lambda observation: 0))


@pytest.mark.parametrize("setting", ["replan_every", "latency"])
def test_a_setting_of_the_clock_names_the_clock(setting: str) -> None:
    for call in (
        lambda **given: MODEL.run(Walk(), **given),
        lambda **given: MODEL.run_routes([Walk()], **given),
        lambda **given: rlmesh.run(MODEL, Walk(), **given),
    ):
        with pytest.raises(TypeError, match=rf"clock=rlmesh.Clock.stepped\({setting}="):
            call(**{setting: 1})


@pytest.mark.parametrize("setting", ["clock", "latency"])
def test_a_binding_names_the_one_setting_that_it_takes(setting: str) -> None:
    with pytest.raises(TypeError, match=r"pass replan_every=\.\.\."):
        MODEL.bind(Walk(), **{setting: 1})


@pytest.mark.parametrize(
    ("hooks", "way_out"),
    [
        (lambda event: None, "not a function: subclass rlmesh.RunHooks"),
        (rlmesh.Recorder(), r"not a Recorder: record with hooks=recorder\.capture\("),
    ],
)
def test_hooks_of_another_kind_are_told_what_hooks_are(
    hooks: Any, way_out: str
) -> None:
    with pytest.raises(TypeError, match=way_out):
        MODEL.run(Walk(), hooks=hooks)


def test_a_misspelt_hook_is_warned_about_and_a_method_of_its_own_is_not() -> None:
    class Misspelt(rlmesh.RunHooks):
        def on_episode_begin(self, episode: Any) -> None: ...

    class Own(rlmesh.RunHooks):
        def on_step(self, step: Any) -> None: ...

        def on_battery_low(self) -> None: ...

        def summary(self) -> None: ...

    with pytest.warns(
        UserWarning,
        match="does not call Misspelt.on_episode_begin: the hooks are on_run_start, "
        "on_episode_start, on_step, on_episode_end, on_run_end",
    ) as seen:
        MODEL.run(Walk(), hooks=[Misspelt()])
    assert seen[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        MODEL.run(Walk(), hooks=Own())


def test_an_env_class_is_refused_by_name() -> None:
    for call in (MODEL.run, MODEL.bind, rlmesh.EnvServer):
        with pytest.raises(
            TypeError, match=r"Walk is an env class: pass an env, Walk\(\)"
        ):
            call(Walk)
    with pytest.raises(TypeError, match="env must have 'observation_space'"):
        rlmesh.EnvServer(cast("Any", rlmesh.Model))


class Walks(rlmesh.EnvFactory):
    def make(self, **kwargs: Any) -> Any:
        return Walk()


@pytest.mark.parametrize("factory", [Walks, Walks()])
def test_a_factory_given_to_a_server_is_told_to_make_its_env(factory: Any) -> None:
    with pytest.raises(
        TypeError, match=r"Walks is an env factory: .* EnvServer"
    ) as refused:
        rlmesh.EnvServer(factory)
    advice = str(refused.value).partition("makes, ")[2]
    names = {"EnvServer": rlmesh.EnvServer, "Walks": Walks, "address": ":0"}
    with eval(advice, names) as server:
        server.start()
        assert MODEL.run(server.address).num_episodes == 1


def _follow(advice: str) -> rlmesh.RunResult:
    code = advice.partition("address: ")[2].replace("...", "seeds=range(4)")
    start, _, run = code.rpartition("; ")
    names = {"EnvServer": rlmesh.EnvServer, "make_env": Walk, "model": MODEL}
    exec(start, names)
    try:
        return eval(run, names)
    finally:
        cast("Any", names["server"]).shutdown()


def test_every_refusal_of_several_copies_shows_how_to_serve_them() -> None:
    for mode in (AutoresetMode.NEXT_STEP, AutoresetMode.DISABLED):
        vector = SyncVectorEnv([Walk] * 2, autoreset_mode=mode)
        with pytest.raises(ValueError, match=r"in range\(2\)") as refused:
            MODEL.run(vector, seeds=range(4))
        assert "episode_seeds" not in str(refused.value)
        assert _follow(str(refused.value)).num_episodes == 4
    with pytest.raises(TypeError, match=r"in range\(2\)") as several:
        MODEL.run([Walk(), Walk()])
    assert _follow(str(several.value)).num_episodes == 4


def test_an_action_outside_its_space_is_called_an_action() -> None:
    with pytest.raises(ValueError, match="an action that doesn't fit"):
        rlmesh.Model(lambda observation: 7).run(Walk())
    with rlmesh.Model(lambda observation: 0).bind(Walk()) as binding:
        binding.reset(seed=0)
        with pytest.raises((TypeError, ValueError), match="action does not fit"):
            binding.step(cast("Any", "left"))
