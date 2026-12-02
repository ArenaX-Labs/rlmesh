from __future__ import annotations

import itertools
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
from gymnasium.vector.utils import batch_space

LANES = 3

SPACES = {
    "box": gym.spaces.Box(-1.0, 1.0, (2, 3), np.float32),
    "box_image": gym.spaces.Box(0, 255, (4, 4, 3), np.uint8),
    "box_int": gym.spaces.Box(-9, 9, (5,), np.int32),
    "discrete": gym.spaces.Discrete(5, start=2),
    "multi_discrete": gym.spaces.MultiDiscrete([3, 4]),
    "multi_binary": gym.spaces.MultiBinary((2, 2)),
    "dict": gym.spaces.Dict(
        {
            "arm": gym.spaces.Box(-1.0, 1.0, (3,), np.float32),
            "grip": gym.spaces.Discrete(2),
        }
    ),
    "tuple": gym.spaces.Tuple(
        (gym.spaces.MultiBinary(3), gym.spaces.Box(-1.0, 1.0, (2,), np.float32))
    ),
}


class _Recorder(gym.vector.VectorEnv):
    def __init__(self, space: gym.Space[Any]) -> None:
        self.num_envs = LANES
        self.single_observation_space = gym.spaces.Discrete(2)
        self.single_action_space = space
        self.observation_space = batch_space(self.single_observation_space, LANES)
        self.action_space = batch_space(space, LANES)
        self.received: list[object] = []

    def reset(self, *, seed=None, options=None):
        return np.zeros(LANES, np.int64), {}

    def step(self, actions):
        self.received.append(_tree(actions, _wire_form))
        done = np.zeros(LANES, bool)
        return np.zeros(LANES, np.int64), np.zeros(LANES), done, done, {}


def _wire_form(value: object) -> object:
    array = np.asarray(value)
    return (str(array.dtype), array.shape, array.tobytes())


def _tree(value: object, leaf: Any) -> object:
    if isinstance(value, dict):
        return {key: _tree(item, leaf) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return tuple(_tree(item, leaf) for item in value)
    return leaf(value)


def _clients() -> list[tuple[Any, Any]]:
    from rlmesh.numpy import RemoteVectorEnv as NumpyVectorEnv

    clients: list[tuple[Any, Any]] = [(NumpyVectorEnv, np.asarray)]
    try:
        import torch
        from rlmesh.torch import RemoteVectorEnv as TorchVectorEnv
    except ImportError:
        return clients
    return [*clients, (TorchVectorEnv, torch.as_tensor)]


@pytest.mark.parametrize("name", SPACES)
def test_batched_actions_reach_the_env_as_per_lane_encoding_does(name: str) -> None:
    space = SPACES[name]
    env = _Recorder(space)
    server = rlmesh.EnvServer(env, ":0/env")
    server.start()
    try:
        for client_type, framework_array in _clients():
            client = client_type(server.address)
            client.reset(seed=0)
            batch = batch_space(space, LANES)
            batch.seed(7)
            for _, layout in itertools.product(
                range(2), (np.ascontiguousarray, np.asfortranarray)
            ):
                actions = _tree(_tree(batch.sample(), layout), framework_array)
                per_lane = (
                    actions
                    if isinstance(actions, (dict, tuple))
                    else [client._bridge.encode(item) for item in actions]
                )
                client._client.step(per_lane)
                client._client.step(client._encode_actions(actions))
                assert env.received[-1] == env.received[-2]
            client.close()
    finally:
        server.shutdown()
