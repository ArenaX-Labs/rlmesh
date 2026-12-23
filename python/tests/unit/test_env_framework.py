from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
import torch
from rlmesh._rlmesh import Tensor
from rlmesh._value_conversion import resolve_bridge
from rlmesh.numpy import from_array


def _native_action(values: list[float]) -> Tensor:
    return cast(Tensor, from_array(np.array(values, dtype=np.float32)))


class _RecordingEnv:
    def __init__(self, obs: object, *, reward: object = 0.0) -> None:
        self._obs = obs
        self._reward = reward
        self.seen_action: Any = None

    def reset(self, *, seed: object = None, options: object = None) -> object:
        return self._obs, {}

    def step(self, action: object) -> object:
        self.seen_action = action
        return self._obs, self._reward, False, False, {}

    def close(self) -> None:
        pass


def _bridge() -> Any:
    return resolve_bridge("torch")


def test_step_decodes_action_to_framework_tensor() -> None:
    from rlmesh._server_bridge import BridgedEnv

    env = _RecordingEnv(torch.zeros(2))
    wrapped = BridgedEnv(env, _bridge())
    wrapped.step(_native_action([0.5, -0.5]))

    assert isinstance(env.seen_action, torch.Tensor)
    assert np.allclose(env.seen_action.numpy(), [0.5, -0.5])


def test_obs_and_reset_encode_to_native_tensor() -> None:
    from rlmesh._server_bridge import BridgedEnv

    wrapped = BridgedEnv(_RecordingEnv(torch.ones(3) * 2.0), _bridge())

    obs, _info = cast("tuple[Any, Any]", wrapped.reset(seed=0))
    assert isinstance(obs, Tensor)

    obs = cast("tuple[Any, ...]", wrapped.step(_native_action([0.0, 0.0])))[0]
    assert isinstance(obs, Tensor)


def test_device_places_incoming_action() -> None:
    from rlmesh._server_bridge import BridgedEnv

    env = _RecordingEnv(torch.zeros(2))
    wrapped = BridgedEnv(env, _bridge(), device="cpu")
    wrapped.step(_native_action([1.0, 2.0]))

    assert isinstance(env.seen_action, torch.Tensor)
    assert env.seen_action.device.type == "cpu"


def test_to_host_coerces_tensor_reward_and_done() -> None:
    from rlmesh._server_bridge import BridgedEnv

    env = _RecordingEnv(torch.zeros(2, 3), reward=torch.tensor([1.0, 2.0]))
    wrapped = BridgedEnv(env, _bridge())
    _obs, reward, terminated, truncated, _info = cast(
        "tuple[Any, Any, Any, Any, Any]", wrapped.step(_native_action([0.0]))
    )

    assert reward == [1.0, 2.0]
    assert not isinstance(reward, torch.Tensor)
    assert terminated is False and truncated is False


def test_warns_once_on_foreign_framework_obs_leaf() -> None:
    from rlmesh._server_bridge import BridgedEnv

    obs = {"a": torch.ones(2), "b": np.ones(2, np.float32)}
    wrapped = BridgedEnv(_RecordingEnv(obs), _bridge())

    with pytest.warns(UserWarning, match="non-torch array leaf"):
        wrapped.step(_native_action([0.0]))

    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wrapped.step(_native_action([0.0]))
    assert [w for w in caught if "non-torch array leaf" in str(w.message)] == []


def test_scalar_python_leaf_does_not_warn() -> None:
    from rlmesh._server_bridge import BridgedEnv

    obs = {"a": torch.ones(2), "n": 3}
    wrapped = BridgedEnv(_RecordingEnv(obs), _bridge())

    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wrapped.step(_native_action([0.0]))
    assert [w for w in caught if "array leaf" in str(w.message)] == []


def test_delegates_unknown_attributes_to_inner_env() -> None:
    from rlmesh._server_bridge import BridgedEnv

    env = _RecordingEnv(torch.zeros(2))
    env.metadata = {"render_modes": []}  # type: ignore[attr-defined]
    wrapped = BridgedEnv(env, _bridge())

    assert wrapped.metadata == {"render_modes": []}
    assert wrapped.close() is None


def test_resolve_bridge_names_and_passthrough() -> None:
    assert resolve_bridge("torch").name == "torch"
    assert resolve_bridge("numpy").name == "numpy"
    assert resolve_bridge("np").name == "numpy"
    same = resolve_bridge("torch")
    assert resolve_bridge(same) is same
    with pytest.raises(ValueError, match="unknown framework"):
        resolve_bridge("tensorflow")


def test_envserver_device_requires_a_framework() -> None:
    import gymnasium as gym
    import rlmesh
    from rlmesh import spaces

    class _NumpyEnv:
        observation_space = spaces.from_gymnasium_space(
            gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        )
        action_space = spaces.from_gymnasium_space(gym.spaces.Discrete(2))

        def reset(self, *, seed: object = None, options: object = None) -> object:
            return np.zeros(2, np.float32), {}

        def step(self, action: object) -> object:
            return np.zeros(2, np.float32), 0.0, False, False, {}

        def close(self) -> None:
            pass

    with pytest.raises(ValueError, match=r"device=.* requires"):
        rlmesh.EnvServer(cast("Any", _NumpyEnv()), ":0/env", device="cpu")


def test_step_accepts_legacy_four_tuple() -> None:
    from rlmesh._server_bridge import BridgedEnv

    class _LegacyEnv(_RecordingEnv):
        def step(self, action: object) -> object:
            self.seen_action = action
            return self._obs, 1.0, True, {}

    wrapped = BridgedEnv(_LegacyEnv(torch.zeros(2)), _bridge())
    _obs, reward, terminated, truncated, _info = cast(
        "tuple[Any, Any, Any, Any, Any]", wrapped.step(_native_action([0.0, 0.0]))
    )
    assert reward == 1.0 and terminated is True and truncated is False


def test_reset_keeps_info_array_leaf_unencoded() -> None:
    from rlmesh._server_bridge import BridgedEnv

    class _InfoEnv(_RecordingEnv):
        def reset(self, *, seed: object = None, options: object = None) -> object:
            return self._obs, {"goal": np.array([1.0, 2.0], np.float32)}

    wrapped = BridgedEnv(_InfoEnv(torch.ones(2)), _bridge())
    obs, info = cast("tuple[Any, Any]", wrapped.reset())
    assert isinstance(obs, Tensor)
    assert isinstance(info["goal"], np.ndarray)


def test_getattr_does_not_recurse_before_init() -> None:
    import copy

    from rlmesh._server_bridge import BridgedEnv

    bare = BridgedEnv.__new__(BridgedEnv)
    with pytest.raises(AttributeError):
        _ = bare._env  # type: ignore[attr-defined]

    wrapped = BridgedEnv(_RecordingEnv(torch.zeros(2)), _bridge())
    assert isinstance(copy.deepcopy(wrapped), BridgedEnv)


def test_gate_device_drops_ambient_device_without_a_device_framework() -> None:
    from rlmesh.serve import _gate_device

    assert _gate_device("cuda:0", "numpy") is None
    assert _gate_device("cuda:0", None) is None
    assert _gate_device("cuda:0", "torch") == "cuda:0"
    assert _gate_device(None, "torch") is None


def test_reject_vectorized_framework_env() -> None:
    from rlmesh.serve import _reject_vectorized_framework

    with pytest.raises(NotImplementedError, match="num_envs>1"):
        _reject_vectorized_framework(True, "torch")
    with pytest.raises(NotImplementedError, match="num_envs>1"):
        _reject_vectorized_framework(True, "jax")
    _reject_vectorized_framework(True, "numpy")
    _reject_vectorized_framework(False, "torch")


def test_serve_env_normalizes_framework_for_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rlmesh
    from rlmesh import serve

    captured: dict[str, Any] = {}

    class FakeServer:
        def __init__(
            self,
            env: object,
            address: str,
            *,
            tags: object = None,
            framework: object = None,
            device: object = None,
            options: object = None,
        ) -> None:
            captured["framework"], captured["device"] = framework, device
            self.address = address

        def serve(self) -> None: ...

    monkeypatch.setattr(rlmesh, "EnvServer", FakeServer)

    with pytest.raises(NotImplementedError, match="num_envs>1"):
        serve.serve_env(
            lambda: object(),
            "127.0.0.1:1",
            num_envs=2,
            vectorization_mode="sync",
            framework=" JAX ",
        )

    serve.serve_env(lambda: object(), "127.0.0.1:1", framework="NumPy", device="cuda:0")
    assert captured["framework"] == "numpy"
    assert captured["device"] is None


def test_a_vector_envs_tags_are_checked_against_the_spaces_of_one_lane() -> None:
    import rlmesh
    import rlmesh.adapters as adapt
    from rlmesh import spaces

    class _VectorEnv:
        num_envs = 2
        single_observation_space = spaces.Box(-1.0, 1.0, shape=(3,))
        single_action_space = spaces.Box(-1.0, 1.0, shape=(1,))
        observation_space = spaces.Box(-1.0, 1.0, shape=(2, 3))
        action_space = spaces.Box(-1.0, 1.0, shape=(2, 1))

        def reset(
            self, *, seed: object = None, options: object = None
        ) -> tuple[object, dict[str, Any]]:
            return np.zeros((2, 3), np.float32), {}

        def step(self, action: object) -> tuple[object, object, object, object, dict]:
            done = np.zeros(2, bool)
            return np.zeros((2, 3), np.float32), np.zeros(2), done, done, {}

        def close(self) -> None:
            pass

    mismatched = adapt.EnvTags(
        observation={"cam": adapt.ImageTag(adapt.IMAGE_PRIMARY)},
        action=adapt.Action(adapt.Actuator(adapt.ACTION_GRIPPER, dim=1)),
    )
    vector = cast("Any", _VectorEnv())
    with pytest.raises(adapt.AdapterResolutionError, match="tagged as a Dict space"):
        adapt.tag(vector, mismatched)
    with pytest.raises(adapt.AdapterResolutionError, match="tagged as a Dict space"):
        rlmesh.EnvServer(vector, ":0/env", tags=mismatched)
    fitting = adapt.EnvTags(
        observation=adapt.StateTag(adapt.JOINT_POS), action=mismatched.action
    )
    with rlmesh.EnvServer(vector, ":0/env", tags=fitting) as server:
        published = server.env_contract.metadata
    assert published is not None
    assert adapt.EnvTags.from_metadata(published) == fitting


def test_from_tensor_rejects_bfloat16() -> None:
    from rlmesh.torch import from_tensor

    with pytest.raises(ValueError, match="bfloat16 is not supported on the wire"):
        from_tensor(torch.zeros(2, dtype=torch.bfloat16))


def test_warns_on_zero_dim_foreign_scalar_leaf() -> None:
    from rlmesh._server_bridge import BridgedEnv

    obs = {"a": torch.ones(2), "s": np.float32(3.0)}
    wrapped = BridgedEnv(_RecordingEnv(obs), _bridge())

    with pytest.warns(UserWarning, match="non-torch array leaf"):
        wrapped.step(_native_action([0.0]))


def test_foreign_scan_retires_after_settled_step() -> None:
    import warnings

    from rlmesh._server_bridge import BridgedEnv

    class _MutableObsEnv:
        def __init__(self) -> None:
            self.obs: Any = {"a": torch.ones(2)}

        def reset(self, *, seed: object = None, options: object = None) -> object:
            return self.obs, {}

        def step(self, action: object) -> object:
            return self.obs, 0.0, False, False, {}

        def close(self) -> None:
            pass

    env = _MutableObsEnv()
    wrapped = BridgedEnv(env, _bridge())
    wrapped.step(_native_action([0.0]))

    env.obs = {"a": torch.ones(2), "b": np.ones(2, np.float32)}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wrapped.step(_native_action([0.0]))
    assert [w for w in caught if "array leaf" in str(w.message)] == []


def test_reset_encodes_legacy_tuple_dict_obs_whole() -> None:
    from types import SimpleNamespace

    from rlmesh._server_bridge import BridgedEnv

    class _LegacyTupleObsEnv(_RecordingEnv):
        observation_space = SimpleNamespace(spaces=[object(), object()])

        def reset(self, *, seed: object = None, options: object = None) -> object:
            return self._obs

    env = _LegacyTupleObsEnv((torch.ones(2), {"aux": torch.zeros(2)}))
    wrapped = BridgedEnv(env, _bridge())
    result = cast("tuple[Any, Any]", wrapped.reset())
    assert isinstance(result[0], Tensor)
    assert isinstance(result[1]["aux"], Tensor)

    class _ModernTupleObsEnv(_RecordingEnv):
        observation_space = SimpleNamespace(spaces=[object(), object()])

        def reset(self, *, seed: object = None, options: object = None) -> object:
            return self._obs, {"seed_used": np.int64(7)}

    env2 = _ModernTupleObsEnv((torch.ones(2), {"aux": torch.zeros(2)}))
    wrapped2 = BridgedEnv(env2, _bridge())
    obs, info = cast("tuple[Any, Any]", wrapped2.reset())
    assert isinstance(obs[0], Tensor)
    assert isinstance(obs[1]["aux"], Tensor)
    assert type(info["seed_used"]) is np.int64


class _TorchStrictEnv:
    def __init__(self) -> None:
        from rlmesh import spaces

        self.observation_space = spaces.Dict({"eef_pos": spaces.Box(-1, 1, (3,))})
        self.action_space = spaces.Box(-1, 1, (3,))
        self.seen_actions: list[object] = []

    def reset(self, *, seed: object = None, options: object = None) -> object:
        return {"eef_pos": torch.zeros(3)}, {}

    def step(self, action: object) -> object:
        assert isinstance(action, torch.Tensor), type(action)
        self.seen_actions.append(action)
        return {"eef_pos": torch.zeros(3)}, 0.0, True, False, {}

    def close(self) -> None:
        pass


def _torch_factory(built: list[_TorchStrictEnv], *, tagged: bool) -> Any:
    import rlmesh.adapters as adapt
    from rlmesh.torch import EnvFactory

    class Factory(EnvFactory):
        tags = (
            adapt.EnvTags(
                observation={"eef_pos": adapt.StateTag(role=adapt.EEF_POS)},
                action=adapt.Action(adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3)),
            )
            if tagged
            else None
        )

        def make(self) -> _TorchStrictEnv:
            env = _TorchStrictEnv()
            built.append(env)
            return env

    return Factory()


def test_run_serves_a_torch_factory_env_torch_actions() -> None:
    from rlmesh.torch import Model

    built: list[_TorchStrictEnv] = []
    model = Model(lambda obs: torch.zeros(3))
    try:
        result = model.run(_torch_factory(built, tagged=False), episodes=1)
    finally:
        model.close()

    assert result.num_episodes == 1
    assert isinstance(built[0].seen_actions[0], torch.Tensor)


def test_an_adapted_binding_accepts_a_torch_factory_observation() -> None:
    import rlmesh.adapters as adapt
    from rlmesh.torch import Model

    spec = adapt.ModelSpec(
        input={"state": adapt.State(role=adapt.EEF_POS)},
        output=adapt.Action(adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3)),
    )
    built: list[_TorchStrictEnv] = []
    model = Model(lambda obs: torch.zeros(3), spec=spec)
    try:
        with model.bind(_torch_factory(built, tagged=True)) as binding:
            binding.reset()
            binding.step()
    finally:
        model.close()

    assert isinstance(built[0].seen_actions[0], torch.Tensor)


def test_a_factory_still_builds_a_slotted_env() -> None:
    from rlmesh import spaces
    from rlmesh.numpy import EnvFactory

    class SlottedEnv:
        __slots__ = ("action_space", "observation_space")

        def __init__(self) -> None:
            self.observation_space = spaces.Discrete(1)
            self.action_space = spaces.Discrete(1)

        def reset(self, *, seed: object = None, options: object = None) -> object:
            return 0, {}

        def step(self, action: object) -> object:
            return 0, 0.0, True, False, {}

    class Factory(EnvFactory):
        def make(self) -> SlottedEnv:
            return SlottedEnv()

    env = Factory().make()
    assert isinstance(env, SlottedEnv)
    assert not hasattr(env, "_bridge")
