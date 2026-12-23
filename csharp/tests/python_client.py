"""Drive a C#-served env through the Python API."""

import builtins
import os
import sys

import numpy as np
import rlmesh
import rlmesh.numpy

address, scenario, *expected = sys.argv[1:]


def random_episodes(count: int) -> None:
    with rlmesh.numpy.RemoteEnv(address) as env:
        for _ in range(count):
            env.reset()
            done = False
            while not done:
                _, _, terminated, truncated, _ = env.step(env.action_space.sample())
                done = terminated or truncated


if scenario == "defaults":
    with rlmesh.numpy.RemoteEnv(address) as env:
        assert env.env_contract.id == "UnknownEnv-v1", env.env_contract
        assert env.render_mode is None and not env.metadata, env.metadata
        assert env.reset() == (0, {})
        assert env.render() is None
    random_episodes(3)
elif scenario == "full":
    with rlmesh.numpy.RemoteEnv(address) as env:
        assert env.env_contract.id == "Full-v0", env.env_contract
        assert env.render_mode == "rgb_array", env.render_mode
        assert env.metadata["author"] == "test", env.metadata
        assert env.reset()[1] == {"seed": None, "options": 0}
        assert env.reset(seed=7, options={"a": 1})[1] == {"seed": 7, "options": 1}
        assert env.render() is None
        observation, reward, *_ = env.step(np.array([0.25, -0.5], np.float32))
        np.testing.assert_array_equal(observation, np.array([0.5, -1.0], np.float32))
        assert reward == 0.25
        np.testing.assert_array_equal(
            env.render(), np.array([[[1, 2, 3], [4, 5, 1]]], np.uint8)
        )

    class Push(rlmesh.numpy.Model):
        def predict_chunk(self, observation: object) -> object:
            return np.array([[0.5, 0], [0.25, 0], [0, 0]], np.float32)

    # 150 ms is 3 ticks only at the 20 Hz the env declares.
    clock = rlmesh.Clock.stepped(replan_every="150ms")
    result = Push().run(address, episodes=2, clock=clock)
    assert (result.clock.tick_hz, result.clock.replan_every) == (20, 3), result.clock
    assert result.clock.env_chunk == 3, result.clock
    episodes = [(episode.steps, episode.reward) for episode in result.episodes]
    assert episodes == [(6, 1.5), (6, 1.5)], result
elif scenario == "copies":
    with rlmesh.numpy.RemoteVectorEnv(address) as env:
        assert env.num_envs == 8, env.num_envs
        observations, _ = env.reset()
        assert list(observations) == [0] * 8, observations
        observations, rewards, *_ = env.step(env.action_space.sample())
        assert list(observations) == [1] * 8 and list(rewards) == [1] * 8
elif scenario == "tagged":
    from rlmesh import adapters

    class Reach(rlmesh.numpy.Model):
        spec = adapters.ModelSpec(
            input={
                "arm": adapters.State(adapters.JOINT_POS),
                "say": adapters.Text(adapters.INSTRUCTION),
            },
            output=adapters.Action(adapters.Actuator(adapters.ACTION_JOINT_POS, 1)),
        )

        def predict(self, observation: dict[str, object]) -> object:
            assert list(observation) == ["arm", "say"], observation
            assert observation["say"] == "go", observation
            return np.array([0.75], np.float32)

    result = Reach().run(address, episodes=1)
    assert [episode.steps for episode in result.episodes] == [3], result
    with rlmesh.numpy.RemoteEnv(address) as env:
        published = adapters.EnvTags.from_metadata(env.metadata)
        assert published is not None and env.metadata["author"] == "test"
        assert published.observation_roles.images == ("image/primary",), published
elif scenario == "other-layout":
    with rlmesh.numpy.RemoteEnv(address) as env:
        sent = np.arange(48, dtype=np.uint8).reshape(3, 4, 4)
        np.testing.assert_array_equal(env.reset()[0]["camera"], sent.transpose(1, 2, 0))
elif scenario == "other-shape":
    with rlmesh.numpy.RemoteEnv(address) as env:
        try:
            env.reset()
        except Exception as error:
            wrong = (
                "$.camera: the value's shape is (4, 3, 4), and the space's is (4, 4, 3)"
            )
            assert wrong in str(error), error
        else:
            raise AssertionError("a camera of another shape was not refused")
elif scenario == "protected":
    os.environ["RLMESH_PAIR_MIN_PROTECTION"] = "encrypted"
    try:
        random_episodes(1)
    except Exception as error:
        assert expected == ["integrity"] and "integrity" in str(error), error
    else:
        assert expected == ["encrypted"], expected
else:
    with rlmesh.numpy.RemoteEnv(address) as env:
        env.reset()
        try:
            env.step(0)
        except rlmesh.EnvironmentException as error:
            assert error.is_recoverable == (scenario == "recoverable"), error
            builtin = getattr(builtins, scenario, None)
            if builtin is not None:
                assert isinstance(error, builtin), type(error).__mro__
                assert (error.phase, str(error)) == ("step", expected[0]), str(error)
            else:
                assert str(error) == f"[INTERNAL] step failed: {expected[0]}", error
        else:
            raise AssertionError("expected an environment failure")
