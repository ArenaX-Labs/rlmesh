"""Drive a C#-served env through the supported Python surface."""

import builtins
import sys

import rlmesh
import rlmesh.numpy

address, scenario, *expected_text = sys.argv[1:]


def remote_env() -> rlmesh.numpy.RemoteEnv:
    return rlmesh.numpy.RemoteEnv(address)


def random_episodes(count: int) -> None:
    with remote_env() as env:
        for _ in range(count):
            env.reset()
            done = False
            while not done:
                _, _, terminated, truncated, _ = env.step(env.action_space.sample())
                done = terminated or truncated


if scenario == "normal":
    random_episodes(3)
elif scenario == "dict":
    import numpy as np

    with remote_env() as env:
        observation, info = env.reset()
        assert info["z"] == 9 and info["a"] == 8, info
        step = env.step(0)
        assert step[4]["z"] == 9 and step[4]["a"] == 8, step[4]
        for value in (observation, step[0]):
            assert list(value) == ["image", "state"], list(value)
            np.testing.assert_array_equal(
                value["image"], np.array([1, 2, 3, 4], dtype=np.uint8).reshape(2, 2, 1)
            )
            np.testing.assert_array_equal(
                value["state"], np.array([5, 6], dtype=np.uint8)
            )
    random_episodes(2)
elif scenario == "undeclared":
    with remote_env() as env:
        assert env.env_contract.id == "UnknownEnv-v1", env.env_contract
        assert env.render_mode is None, env.render_mode
        assert not env.metadata, env.metadata
        env.reset()
        assert env.render() is None
elif scenario == "described":
    import numpy as np

    with remote_env() as env:
        assert env.env_contract.id == "Described-v0", env.env_contract
        assert env.render_mode == "rgb_array", env.render_mode
        assert env.metadata["author"] == "test", env.metadata
        assert env.reset()[1] == {"seed": None}
        assert env.reset(seed=7)[1] == {"seed": 7}
        assert env.render() is None
        observation, reward, *_ = env.step(np.array([0.25, -0.5], np.float32))
        np.testing.assert_array_equal(observation, np.array([0.5, -1.0], np.float32))
        assert reward == 0.25
        np.testing.assert_array_equal(
            env.render(), np.array([[[1, 2, 3], [4, 5, 1]]], np.uint8)
        )

    class Hold(rlmesh.numpy.Model):
        def predict_chunk(self, observation: object) -> object:
            return np.full((3, 2), 0.5, np.float32)

    # 150 ms is 3 ticks only at the 20 Hz the env declares.
    clock = rlmesh.Clock.stepped(replan_every="150ms")
    result = Hold().run(address, episodes=2, clock=clock)
    assert result.clock.tick_hz == 20, result.clock
    assert result.clock.replan_every == 3, result.clock
    assert [episode.steps for episode in result.episodes] == [6, 6], result
    assert [episode.reward for episode in result.episodes] == [3.0, 3.0], result
elif scenario == "lanes":
    with rlmesh.numpy.RemoteVectorEnv(address) as env:
        assert env.num_envs == 2, env.num_envs
        observations, _ = env.reset()
        assert list(observations) == [0, 0], observations
        observations, rewards, *_ = env.step(env.action_space.sample())
        assert list(observations) == [1, 1] and list(rewards) == [1, 1]
elif scenario == "tags":
    from rlmesh.adapters import EnvTags

    with remote_env() as env:
        published = EnvTags.from_metadata(env.metadata)
        assert published == EnvTags.from_json(expected_text[0]), published
        assert env.metadata["author"] == "test", env.metadata
else:
    with remote_env() as env:
        env.reset()
        try:
            env.step(0)
        except rlmesh.EnvironmentException as error:
            assert error.code == "INTERNAL", error.code
            assert error.is_recoverable == (scenario == "recoverable")
            assert isinstance(error, rlmesh.RecoverableEnvironmentException) == (
                scenario == "recoverable"
            )
            expected = expected_text[0]
            builtin = getattr(builtins, scenario, None)
            if builtin is not None:
                assert isinstance(error, builtin), type(error).__mro__
                assert str(error) == expected and error.phase == "step", str(error)
            else:
                assert str(error) == f"[INTERNAL] step failed: {expected}", str(error)
        else:
            raise AssertionError("expected an environment failure")
