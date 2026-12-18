from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
import rlmesh.adapters as adapt
from rlmesh.numpy import Model

EPISODE_STEPS = 6
NUM_ENVS = 3


def _tags() -> Any:
    return adapt.EnvTags(
        observation={"eef_pos": adapt.StateTag(role=adapt.EEF_POS)},
        action=adapt.Action(adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3)),
    )


def _spec() -> Any:
    return adapt.ModelSpec(
        input={"state": adapt.State(role=adapt.EEF_POS)},
        output=adapt.Action(adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3)),
    )


class Drift:
    """A vector env whose observation is the running sum of its actions."""

    def __init__(self, lanes: int = NUM_ENVS) -> None:
        self.num_envs = lanes
        self.single_observation_space = gym.spaces.Dict(
            {"eef_pos": gym.spaces.Box(-np.inf, np.inf, (3,), np.float32)}
        )
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.metadata = {"autoreset_mode": "NextStep"}
        self._pos = np.zeros((lanes, 3), np.float32)
        self._t = 0
        self.actions: list[Any] = []

    def reset(self, *, seed: Any = None, options: Any = None) -> tuple[Any, Any]:
        _ = options
        self._t = 0
        start = np.arange(self.num_envs, dtype=np.float32)[:, None] * 0.1
        self._pos = np.repeat(start, 3, axis=1) + np.float32((seed or 0) % 7) * 0.01
        return {"eef_pos": self._pos.copy()}, {}

    def step(self, actions: Any) -> tuple[Any, Any, Any, Any, Any]:
        actions = np.asarray(actions, np.float32)
        self.actions.append(actions.copy())
        self._pos = self._pos + actions
        self._t += 1
        done = self._t >= EPISODE_STEPS
        return (
            {"eef_pos": self._pos.copy()},
            self._pos.sum(axis=1).tolist(),
            [done] * self.num_envs,
            [False] * self.num_envs,
            {},
        )

    def close(self) -> None:
        return None


class Preprocessed:
    def __init__(self, state: Any) -> None:
        self.state = state


def _act(state: Any) -> Any:
    return np.tanh(state * 0.5 - 0.1).astype(np.float32)


class Plain(Model):
    spec = _spec()

    def predict_batch(self, observations: Any) -> Any:
        return _act(observations["state"])

    def predict_chunk_batch(self, observations: Any) -> Any:
        first = _act(observations["state"])
        return np.stack([first, first * 0.5], axis=1)


class Staged(Model):
    spec = _spec()

    def __init__(self) -> None:
        super().__init__()
        self.preprocessed: list[tuple[int, ...]] = []
        self.forwards = 0

    def preprocess_batch(self, observations: Any) -> Any:
        self.preprocessed.append(observations["state"].shape)
        return Preprocessed(observations["state"])

    def predict_batch(self, observations: Any) -> Any:
        assert isinstance(observations, Preprocessed)
        self.forwards += 1
        return _act(observations.state)

    def predict_chunk_batch(self, observations: Any) -> Any:
        assert isinstance(observations, Preprocessed)
        self.forwards += 1
        first = _act(observations.state)
        return np.stack([first, first * 0.5], axis=1)


def _run(model: Model, clock: Any = None) -> tuple[Any, list[Any]]:
    env = Drift()
    result = model.run(
        adapt.tag(env, _tags(), validate=False), episodes=NUM_ENVS, clock=clock
    )
    return result, env.actions


@pytest.mark.parametrize("replan_every", [1, 2])
def test_a_batched_preprocess_feeds_the_forward_and_changes_no_action(
    replan_every: int,
) -> None:
    clock = rlmesh.Clock.stepped(replan_every=replan_every)
    expected, expected_actions = _run(Plain(), clock)
    staged = Staged()
    result, actions = _run(staged, clock)

    assert staged.preprocessed, "preprocess_batch ran"
    assert all(shape == (NUM_ENVS, 3) for shape in staged.preprocessed)
    assert staged.forwards == len(staged.preprocessed)
    assert result.mean_reward == expected.mean_reward
    assert len(actions) == len(expected_actions)
    for got, want in zip(actions, expected_actions, strict=True):
        np.testing.assert_array_equal(got, want)


class RowStaged(Model):
    spec = _spec()

    def __init__(self) -> None:
        super().__init__()
        self.preprocessed = 0

    def preprocess(self, observation: Any) -> Any:
        self.preprocessed += 1
        return Preprocessed(observation["state"])

    def predict(self, observation: Any) -> Any:
        assert isinstance(observation, Preprocessed)
        return _act(observation.state)


def test_a_row_preprocess_feeds_each_lanes_predict() -> None:
    model = RowStaged()
    result, actions = _run(model)
    assert model.preprocessed == EPISODE_STEPS * NUM_ENVS
    expected, expected_actions = _run(Plain())
    assert result.mean_reward == expected.mean_reward
    np.testing.assert_array_equal(actions[0], expected_actions[0])


class Counter(gym.Env[Any, Any]):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (2,), np.float32)
    action_space = gym.spaces.Discrete(2)

    def __init__(self) -> None:
        self._t = 0

    def reset(self, *, seed: Any = None, options: Any = None) -> tuple[Any, Any]:
        super().reset(seed=seed)
        self._t = 0
        return np.zeros(2, np.float32), {}

    def step(self, action: Any) -> tuple[Any, Any, Any, Any, Any]:
        self._t += 1
        obs = np.array([self._t, int(action)], np.float32)
        return obs, float(action), self._t >= 5, False, {}


class SpecLessStaged(Model):
    def __init__(self) -> None:
        super().__init__()
        self.preprocessed = 0

    def preprocess(self, observation: Any) -> Any:
        self.preprocessed += 1
        return Preprocessed(observation)

    def predict(self, observation: Any) -> Any:
        assert isinstance(observation, Preprocessed)
        return int(observation.state[0]) % 2


def test_a_model_without_a_spec_preprocesses_too() -> None:
    model = SpecLessStaged()
    result = model.run(Counter(), episodes=1)
    assert model.preprocessed == 5
    assert result.mean_reward == 2.0


class BadPreprocess(Staged):
    def preprocess_batch(self, observations: Any) -> Any:
        raise ValueError("this batch cannot be preprocessed")


def test_a_preprocess_error_fails_the_run_as_a_predict_error_would() -> None:
    with pytest.raises(ValueError, match="this batch cannot be preprocessed"):
        _run(BadPreprocess())


def test_a_preprocess_no_forward_receives_is_refused() -> None:
    class Orphan(Model):
        def predict(self, observation: Any) -> Any:
            return 0

        def preprocess_batch(self, observations: Any) -> Any:
            return observations

    with pytest.raises(TypeError, match="preprocess_batch preprocesses the batch"):
        Orphan()

    class OrphanRow(Model):
        def predict_batch(self, observations: Any) -> Any:
            return observations

        def preprocess(self, observation: Any) -> Any:
            return observation

    with pytest.raises(TypeError, match="preprocess preprocesses the observation"):
        OrphanRow()


def test_an_async_preprocess_is_refused() -> None:
    class AsyncPreprocess(Model):
        async def preprocess(self, observation: Any) -> Any:
            return observation

        def predict(self, observation: Any) -> Any:
            return 0

    with pytest.raises(TypeError, match="cannot be async"):
        AsyncPreprocess()


def test_preprocess_with_overlapping_predicts_is_refused() -> None:
    class Overlapping(SpecLessStaged):
        concurrency = 4

    with pytest.raises(TypeError, match="overlaps its preprocess with one forward"):
        Overlapping().run(Counter(), episodes=1)


def test_a_wrapped_policy_preprocess_is_used() -> None:
    class Policy:
        def __init__(self) -> None:
            self.preprocessed = 0

        def preprocess(self, observation: Any) -> Any:
            self.preprocessed += 1
            return Preprocessed(observation)

        def predict(self, observation: Any) -> Any:
            assert isinstance(observation, Preprocessed)
            return 1

    policy = Policy()
    result = rlmesh.Model(policy).run(Counter(), episodes=1)
    assert policy.preprocessed == 5
    assert result.mean_reward == 5.0


def test_a_served_model_preprocesses_the_batches_its_routes_fuse() -> None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from live_support import served_model

    def lanes() -> list[Any]:
        return [adapt.tag(Drift(1), _tags(), validate=False) for _ in range(3)]

    expected = Plain()
    with served_model(expected) as address:
        want = rlmesh.Model(address).run_routes(lanes(), episodes=3)
    staged = Staged()
    batching = rlmesh.BatchOptions(max_batch_size=3, batch_window_ms=1000)
    with served_model(staged, batching=batching) as address:
        got = rlmesh.Model(address).run_routes(lanes(), episodes=3)

    assert max(shape[0] for shape in staged.preprocessed) > 1, "routes fused"
    assert staged.forwards == len(staged.preprocessed)
    assert [r.mean_reward for r in got] == [r.mean_reward for r in want]
