from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
from PIL import Image
from rlmesh._single_lane import SingleLaneEnv, _info0
from rlmesh.numpy import Model, RemoteEnv


class _Success(gym.Wrapper):
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated, truncated, {**info, "is_success": terminated}


def _one_lane(mode=gym.vector.AutoresetMode.NEXT_STEP):
    return gym.vector.SyncVectorEnv(
        [lambda: _Success(gym.make("CartPole-v1"))], autoreset_mode=mode
    )


def test_served_unbatched_over_the_wire():
    server = rlmesh.EnvServer(_one_lane(), ":0/env")
    server.start()
    try:
        env = RemoteEnv(server.address)
        assert env.env_contract.num_envs == 1
        obs, _ = env.reset(seed=0)
        assert np.asarray(obs).shape == (4,)
        obs, reward, terminated, truncated, _ = env.step(0)
        assert np.asarray(obs).shape == (4,)
        assert isinstance(reward, float)
        env.close()
    finally:
        server.shutdown()


def test_run_gets_driver_owned_seeds_and_episode_cap():
    result = Model(lambda obs: 0).run(_one_lane(), seeds=[1, 2, 3], max_episode_steps=5)
    assert [episode.seed for episode in result.episodes] == [1, 2, 3]
    assert all(episode.steps <= 5 for episode in result.episodes)
    assert all(episode.success is not None for episode in result.episodes)


def test_info_takes_lane_zero_and_honors_masks():
    info = {
        "is_success": np.array([True]),
        "_is_success": np.array([True]),
        "hidden": np.array([7]),
        "_hidden": np.array([False]),
    }
    assert _info0(info) == {"is_success": True}


def test_same_step_is_refused():
    with pytest.raises(ValueError, match="SAME_STEP"):
        SingleLaneEnv(_one_lane(gym.vector.AutoresetMode.SAME_STEP))


class _Meta:
    num_envs = 1

    def __init__(self, metadata):
        self.metadata = metadata
        self.single_observation_space = gym.spaces.Discrete(2)
        self.single_action_space = gym.spaces.Discrete(2)


@pytest.mark.parametrize(
    "mode", [None, 3, "SameStep", "Bogus", gym.vector.AutoresetMode.SAME_STEP]
)
def test_an_invalid_autoreset_mode_is_refused(mode):
    with pytest.raises(ValueError):
        SingleLaneEnv(_Meta({"autoreset_mode": mode}))


@pytest.mark.parametrize(
    "mode", ["NextStep", "Disabled", gym.vector.AutoresetMode.NEXT_STEP]
)
def test_a_valid_autoreset_mode_is_stripped(mode):
    view = SingleLaneEnv(_Meta({"autoreset_mode": mode, "render_fps": 30}))
    assert view.metadata == {"render_fps": 30}


FRAME = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)


@pytest.mark.parametrize(
    "rendered",
    [
        FRAME,
        FRAME.tolist(),
        (FRAME,),
        [FRAME],
        Image.fromarray(FRAME),
        [Image.fromarray(FRAME)],
        FRAME[None],
        FRAME[None].tolist(),
        FRAME[..., 0],
        FRAME[None, ..., 0],
    ],
    ids=[
        "frame",
        "nested",
        "tuple",
        "list",
        "pil",
        "pil-list",
        "stack",
        "nested-stack",
        "grey",
        "grey-stack",
    ],
)
def test_the_one_lane_renders_its_whole_frame(rendered):
    vector = _one_lane()
    vector.render = lambda: rendered
    server = rlmesh.EnvServer(vector, ":0/env")
    server.start()
    try:
        with RemoteEnv(server.address) as env:
            env.reset(seed=0)
            shown = np.asarray(env.render())
    finally:
        server.shutdown()
    grey = np.ndim(rendered) == 2 or np.shape(rendered) == (1, 4, 6)
    np.testing.assert_array_equal(shown, FRAME[..., 0] if grey else FRAME)


def test_a_one_lane_env_with_nothing_to_render_gives_no_frame():
    for rendered in (None, (None,)):
        vector = _one_lane()
        vector.render = lambda rendered=rendered: rendered
        assert SingleLaneEnv(vector).render() is None
