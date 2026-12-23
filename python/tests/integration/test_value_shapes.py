from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
import rlmesh.numpy
from rlmesh import adapters as adapt

PICTURE = np.arange(72 * 96 * 3, dtype=np.uint32).reshape(72, 96, 3).astype(np.uint8)
CHW = PICTURE.transpose(2, 0, 1)
STATE = np.arange(6, dtype=np.float32).reshape(2, 3)
FLOATS = gym.spaces.Box(-9, 9, (2, 3), np.float32)
ACTION = adapt.Action(adapt.Actuator(adapt.JOINT_POS, dim=2))


class Env(gym.Env[Any, Any]):
    def __init__(self, image: Any, observation: Any, later: Any = None) -> None:
        self.observation_space = gym.spaces.Dict({"camera": image, "state": FLOATS})
        self.action_space = gym.spaces.Box(-9, 9, (2,), np.float32)
        self.observation = observation
        self.later = observation if later is None else later

    def reset(self, **_: Any) -> tuple[Any, dict[str, Any]]:
        return self.observation, {}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        _ = action
        return self.later, 0.0, True, False, {}


def image(shape: tuple[int, ...]) -> gym.spaces.Box:
    return gym.spaces.Box(0, 255, shape, np.uint8)


def tagged(env: Env, layout: str) -> Env:
    camera = adapt.ImageTag(adapt.IMAGE_PRIMARY, layout=layout)  # type: ignore[arg-type]
    return adapt.tag(env, adapt.EnvTags(observation={"camera": camera}, action=ACTION))


def served(env: Any) -> list[Any]:
    server = rlmesh.EnvServer(env, "127.0.0.1:0")
    server.start()
    try:
        with rlmesh.numpy.RemoteEnv(server.address) as remote:
            first, _ = remote.reset(seed=0)
            return [first, remote.step(np.zeros(2, np.float32))[0]]
    finally:
        server.shutdown()


def ran(env: Any) -> list[Any]:
    seen: list[Any] = []

    class Look(rlmesh.numpy.Model):
        def predict(self, observation: Any) -> Any:
            seen.append({key: np.array(value) for key, value in observation.items()})
            return np.zeros(2, np.float32)

    Look(spec=rlmesh.NO_ADAPTER).run(env, episodes=1)
    return seen


BOTH = pytest.mark.parametrize("drive", [served, ran])
Drive = Callable[[Any], "list[Any]"]


@BOTH
@pytest.mark.parametrize(
    ("layout", "right", "wrong"), [("hwc", PICTURE, CHW), ("chw", CHW, PICTURE)]
)
@pytest.mark.parametrize(
    "given",
    [
        np.asarray,
        np.ascontiguousarray,
        lambda array: np.repeat(array, 2, axis=1)[:, ::2],
        lambda array: rlmesh.Tensor(array.tobytes(), array.shape, "uint8"),
        lambda array: array.tolist(),
    ],
    ids=["view", "array", "strided", "tensor", "list"],
)
def test_a_tagged_image_in_the_other_layout_is_converted_and_the_author_told_once(
    drive: Drive, layout: str, right: Any, wrong: Any, given: Any
) -> None:
    env = Env(image(right.shape), {"camera": given(wrong), "state": STATE})
    with pytest.warns(UserWarning, match=r"\$\.camera arrives as") as told:
        seen = drive(tagged(env, layout))
    assert len(told) == 1
    assert all(np.array_equal(each["camera"], right) for each in seen)


@BOTH
def test_an_image_as_declared_is_passed_on_without_a_word(
    drive: Drive, recwarn: pytest.WarningsRecorder
) -> None:
    for layout, right in (("hwc", PICTURE), ("chw", CHW)):
        env = Env(image(right.shape), {"camera": right, "state": STATE})
        assert np.array_equal(drive(tagged(env, layout))[0]["camera"], right)
    assert not [w for w in recwarn if "arrives as" in str(w.message)]


def test_a_layout_that_contradicts_the_space_is_refused_when_the_env_is_tagged() -> (
    None
):
    env = Env(image(CHW.shape), {"camera": CHW, "state": STATE})
    with pytest.raises(adapt.AdapterResolutionError, match='looks like "chw"'):
        tagged(env, "hwc")


@BOTH
@pytest.mark.parametrize(
    ("bad", "path", "got", "declared"),
    [
        ({"camera": CHW}, "$.camera", "(3, 72, 96)", "(72, 96, 3)"),
        ({"state": STATE.T}, "$.state", "(3, 2)", "(2, 3)"),
        ({"state": STATE.ravel()}, "$.state", "(6,)", "(2, 3)"),
        ({"state": STATE.T.tolist()}, "$.state", "(3, 2)", "(2, 3)"),
        ({"state": [[0, 1, 2, 3], [4, 5]]}, "$.state", None, "(2, 3)"),
    ],
)
def test_any_other_shape_is_refused_by_path_from_a_reset_and_a_step(
    drive: Drive, bad: dict[str, Any], path: str, got: str | None, declared: str
) -> None:
    good = {"camera": PICTURE, "state": STATE}
    space = image(PICTURE.shape)
    for env in (Env(space, {**good, **bad}), Env(space, good, {**good, **bad})):
        with pytest.raises(ValueError) as refused:
            drive(env)
        text = str(refused.value)
        if got is None:
            assert "different lengths" in text or "inhomogeneous" in text, text
        else:
            wanted = (
                f"{path}: the value's shape is {got}, and the space's is {declared}"
            )
            assert wanted in text, text


def test_shapes_that_differ_by_ones_pass() -> None:
    env = Env(image(PICTURE.shape), {"camera": PICTURE[None], "state": STATE[:, None]})
    for seen in served(env):
        assert np.array_equal(seen["camera"], PICTURE)
        assert np.array_equal(seen["state"], STATE)


class Acts(gym.Env[Any, Any]):
    observation_space = gym.spaces.Discrete(2)

    def __init__(self, action_space: Any) -> None:
        self.action_space, self.seen = action_space, []

    def reset(self, **_: Any) -> tuple[int, dict[str, Any]]:
        return 0, {}

    def step(self, action: Any) -> tuple[int, float, bool, bool, dict[str, Any]]:
        self.seen.append(np.array(action))
        return 0, 0.0, len(self.seen) == 2, False, {}


class Keyed(Acts):
    def step(self, action: Any) -> tuple[int, float, bool, bool, dict[str, Any]]:
        self.seen.append(action)
        return 0, 0.0, len(self.seen) % 2 == 0, False, {}


BITS = np.array([[1, 0, 1], [0, 1, 1]], np.int8)


@pytest.mark.parametrize(
    ("space", "right"),
    [
        (FLOATS, STATE),
        (gym.spaces.MultiBinary((2, 3)), BITS),
        (gym.spaces.MultiDiscrete(np.full((2, 3), 9)), STATE.astype(np.int64)),
    ],
    ids=["box", "multi-binary", "multi-discrete"],
)
@pytest.mark.parametrize("chunked", [False, True])
def test_an_action_of_another_shape_is_refused_and_never_reaches_the_env(
    space: Any, right: Any, chunked: bool
) -> None:
    def model(action: Any) -> Any:
        if not chunked:
            return rlmesh.numpy.Model(lambda _: action)

        class Chunks(rlmesh.numpy.Model):
            def predict_chunk(self, observation: Any) -> Any:
                _ = observation
                return np.stack([action, action])

        return Chunks()

    env = Acts(space)
    model(right).run(env, episodes=1)
    assert np.array_equal(env.seen[0], right)
    for wrong, shown in ((right.T, "(3, 2)"), (right.ravel(), "(6,)")):
        env = Acts(space)
        text = f"$: the value's shape is {shown}, and the space's is (2, 3)"
        with pytest.raises(ValueError, match=re.escape(text)):
            model(wrong).run(env, episodes=1)
        assert env.seen == []


class Vector(gym.vector.VectorEnv[Any, Any, Any]):
    num_envs = 2

    def __init__(self, camera: Any) -> None:
        self.single_observation_space = gym.spaces.Dict(
            {"camera": image(PICTURE.shape), "state": FLOATS}
        )
        self.single_action_space = gym.spaces.Box(-9, 9, (2,), np.float32)
        self.metadata = {"autoreset_mode": gym.vector.AutoresetMode.NEXT_STEP}
        self.camera = camera
        self.extra: dict[str, Any] = {}

    def reset(self, **_: Any) -> tuple[Any, dict[str, Any]]:
        state = np.stack([STATE, STATE])
        return {"camera": self.camera, "state": state, **self.extra}, {}


def test_a_vector_envs_images_are_converted_or_refused_lane_by_lane() -> None:
    lanes = np.stack([PICTURE, 255 - PICTURE])
    camera = adapt.ImageTag(adapt.IMAGE_PRIMARY)
    tags = adapt.EnvTags(observation={"camera": camera}, action=ACTION)

    def first(env: Any) -> Any:
        server = rlmesh.EnvServer(env, "127.0.0.1:0")
        server.start()
        try:
            with rlmesh.numpy.RemoteVectorEnv(server.address) as remote:
                return remote.reset(seed=0)[0]["camera"]
        finally:
            server.shutdown()

    other = lanes.transpose(0, 3, 1, 2)
    with pytest.warns(UserWarning, match="arrives as"):
        assert np.array_equal(first(adapt.tag(Vector(other), tags)), lanes)
    with pytest.raises(ValueError, match=r"\$\.camera: the value's shape is"):
        first(Vector(other))


class GoesOn(Env):
    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        observation, reward, _, _, info = super().step(action)
        return observation, reward, False, False, info


@pytest.mark.parametrize("state", [STATE, STATE.T], ids=["right", "wrong shape"])
def test_the_final_obs_of_a_lane_reset_in_the_same_step_is_converted_or_refused(
    state: Any,
) -> None:
    here, last = {"camera": PICTURE, "state": STATE}, {"camera": CHW, "state": state}
    lanes = [
        lambda: Env(image(PICTURE.shape), here, last),
        lambda: GoesOn(image(PICTURE.shape), here),
    ]
    env = gym.vector.SyncVectorEnv(
        lanes, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP
    )
    camera = adapt.ImageTag(adapt.IMAGE_PRIMARY)
    tags = adapt.EnvTags(observation={"camera": camera}, action=ACTION)
    server = rlmesh.EnvServer(adapt.tag(env, tags), "127.0.0.1:0")
    server.start()
    try:
        with rlmesh.numpy.RemoteVectorEnv(server.address) as remote:
            remote.reset(seed=0)
            action = np.zeros((2, 2), np.float32)
            if state is not STATE:
                with pytest.raises(
                    ValueError, match=r"\$\.state: the value's shape is"
                ):
                    remote.step(action)
                return
            with pytest.warns(UserWarning, match=r"\$\.camera arrives as"):
                *_, info = remote.step(action)
    finally:
        server.shutdown()
    ended, goes_on = info["final_obs"]
    assert goes_on is None
    assert np.array_equal(ended["camera"], PICTURE)
    assert np.array_equal(ended["state"], STATE)


def test_a_torch_envs_image_is_converted() -> None:
    torch = pytest.importorskip("torch")
    value = {"camera": torch.from_numpy(CHW.copy()), "state": torch.from_numpy(STATE)}
    env = tagged(Env(image(PICTURE.shape), value), "hwc")
    server = rlmesh.EnvServer(env, "127.0.0.1:0", framework="torch")
    server.start()
    try:
        with (
            pytest.warns(UserWarning, match="arrives as"),
            rlmesh.numpy.RemoteEnv(server.address) as remote,
        ):
            assert np.array_equal(remote.reset(seed=0)[0]["camera"], PICTURE)
    finally:
        server.shutdown()


@BOTH
def test_an_undeclared_key_is_dropped_and_named_once(drive: Drive) -> None:
    right = {"camera": PICTURE, "state": STATE}
    env = Env(image(PICTURE.shape), {**right, "a": 1}, {**right, "a": 1, "b": CHW})
    with pytest.warns(UserWarning, match="is dropped") as told:
        for seen in drive(env):
            assert seen.keys() == right.keys()
    texts = [str(warning.message) for warning in told]
    assert texts == [
        f'env "Env": $.{key} is not in the observation space, and is dropped'
        for key in ("a", "b")
    ]


def test_an_undeclared_key_of_a_vector_env_is_named_once() -> None:
    lanes = np.stack([PICTURE, PICTURE])
    env = Vector(lanes)
    env.extra = {"spare": np.zeros(2)}
    server = rlmesh.EnvServer(env, "127.0.0.1:0")
    server.start()
    try:
        with (
            rlmesh.numpy.RemoteVectorEnv(server.address) as remote,
            pytest.warns(UserWarning, match=r"\$\.spare is not in") as told,
        ):
            for _ in range(3):
                assert set(remote.reset(seed=0)[0]) == {"camera", "state"}
    finally:
        server.shutdown()
    assert len(told) == 1


@pytest.mark.parametrize("chunked", [False, True])
def test_an_action_key_the_env_does_not_have_is_dropped_and_named_once(
    chunked: bool,
) -> None:
    space = gym.spaces.Dict({"arm": gym.spaces.Dict({"pos": FLOATS})})

    class Spare(rlmesh.numpy.Model):
        def predict(self, observation: Any) -> Any:
            _ = observation
            return {"arm": {"pos": STATE, "force": 1.0}}

    class Chunks(rlmesh.numpy.Model):
        def predict_chunk(self, observation: Any) -> Any:
            _ = observation
            both = np.stack([STATE, STATE])
            return {"arm": {"pos": both, "force": np.ones(2)}}

    env = Keyed(space)
    with pytest.warns(UserWarning, match="is dropped") as told:
        (Chunks() if chunked else Spare()).run(env, episodes=2)
    assert len(told) == 1
    assert "$.arm.force is not in the action space, and is dropped" in str(
        told[0].message
    )
    assert all(action["arm"].keys() == {"pos"} for action in env.seen)


def refused(path: str, got: str, declared: str) -> str:
    return f"{path}: the value's shape is {got}, and the space's is {declared}"


@pytest.fixture(params=["neutral", "numpy", "torch", "jax"])
def client(request: pytest.FixtureRequest) -> tuple[Any, Callable[[Any], Any]]:
    name = request.param
    if name == "neutral":
        return rlmesh, np.asarray
    pytest.importorskip(name)
    module = pytest.importorskip(f"rlmesh.{name}")
    if name == "torch":
        import torch

        return module, lambda array: torch.from_numpy(np.ascontiguousarray(array))
    if name == "jax":
        import jax.numpy as jnp

        return module, jnp.asarray
    return module, np.asarray


Wrong = list[tuple[Any, type[Exception], str]]


def refuses(step: Callable[[Any], Any], wrong: Wrong) -> None:
    got = []
    for action, _, _ in wrong:
        with pytest.raises(Exception) as raised:
            step(action)
        got.append((raised.type, str(raised.value)))
    for (action, kind, text), (raised_as, said) in zip(wrong, got, strict=True):
        assert issubclass(raised_as, kind) and text in said, (action, raised_as, said)


ARM = gym.spaces.Dict({"arm": FLOATS})


def test_a_wrong_action_is_refused_alike_by_every_client_and_binding(
    client: Any,
) -> None:
    module, array = client
    nine = gym.spaces.MultiDiscrete(np.full((2, 3), 9))
    turned = refused("$", "(3, 2)", "(2, 3)")
    tables: list[tuple[Any, Wrong]] = [
        (
            ARM,
            [
                ("left", TypeError, ""),
                ({"arm": "left"}, TypeError, ""),
                ({"arm": {"pos": array(STATE)}}, TypeError, ""),
                (
                    {"arm": array(STATE.T)},
                    ValueError,
                    refused("$.arm", "(3, 2)", "(2, 3)"),
                ),
                (
                    {"arm": STATE.ravel().tolist()},
                    ValueError,
                    refused("$.arm", "(6,)", "(2, 3)"),
                ),
                ({"amr": array(STATE)}, ValueError, "missing key 'arm'"),
            ],
        ),
        (gym.spaces.MultiBinary((2, 3)), [(array(BITS.T), ValueError, turned)]),
        (
            nine,
            [
                (STATE.T.astype(np.int64).tolist(), ValueError, turned),
                ("left", TypeError, ""),
                ([["1"] * 3] * 2, TypeError, ""),
            ],
        ),
        (
            gym.spaces.Discrete(3),
            [
                (array(np.array([1, 2])), ValueError, refused("$", "(2,)", "()")),
                ("left", TypeError, ""),
            ],
        ),
    ]
    for space, wrong in tables:
        env = Keyed(space)
        server = rlmesh.EnvServer(env, "127.0.0.1:0")
        server.start()
        try:
            with module.RemoteEnv(server.address) as remote:
                remote.reset(seed=0)
                refuses(remote.step, wrong)
        finally:
            server.shutdown()
        with module.Model(lambda _: None).bind(env) as binding:
            binding.reset()
            refuses(binding.step, wrong)
        assert env.seen == []


def test_a_wrong_batch_is_refused_alike_by_every_client(client: Any) -> None:
    module, array = client

    def batch(lane: Any) -> dict[str, Any]:
        return {"arm": array(np.stack([lane, lane]))}

    wrong: Wrong = [
        ("left", TypeError, ""),
        ({"arm": "left"}, TypeError, ""),
        (batch(STATE.T), ValueError, refused("$.arm", "(3, 2)", "(2, 3)")),
        (batch(STATE.ravel()), ValueError, refused("$.arm", "(6,)", "(2, 3)")),
        ({"amr": batch(STATE)["arm"]}, ValueError, "missing key 'arm'"),
        (
            {"arm": array(np.stack([STATE] * 3))},
            ValueError,
            "expected 2 batched values, got 3",
        ),
        ([{"arm": array(STATE)}] * 2, TypeError, ""),
        ({"arm": None}, TypeError, ""),
        ({"arm": 1.0}, ValueError, "expected 2 batched values, got one number"),
        (
            {"arm": np.float32(1)},
            ValueError,
            "expected 2 batched values, got one number",
        ),
    ]
    envs = [Keyed(ARM), Keyed(ARM)]
    server = rlmesh.EnvServer(envs, "127.0.0.1:0")
    server.start()
    try:
        with module.RemoteVectorEnv(server.address) as remote:
            remote.reset(seed=0)
            refuses(remote.step, wrong)
            assert [env.seen for env in envs] == [[], []]
            remote.step({**batch(STATE), "spare": array(np.zeros(2))})
    finally:
        server.shutdown()
    for env in envs:
        assert env.seen[0].keys() == {"arm"}
        assert np.array_equal(env.seen[0]["arm"], STATE)


def test_ones_and_an_undeclared_key_pass_alike_by_every_client_and_binding(
    client: Any,
) -> None:
    module, array = client
    env = Keyed(ARM)
    action = {"arm": array(STATE[None]), "spare": 1}
    server = rlmesh.EnvServer(env, "127.0.0.1:0")
    server.start()
    try:
        with module.RemoteEnv(server.address) as remote:
            remote.reset(seed=0)
            remote.step(action)
    finally:
        server.shutdown()
    with module.Model(lambda _: None).bind(env) as binding:
        binding.reset()
        binding.step(action)
    assert len(env.seen) == 2
    for seen in env.seen:
        assert seen.keys() == {"arm"} and np.array_equal(seen["arm"], STATE)


@pytest.mark.parametrize("published", [False, True])
def test_a_vector_env_whose_image_tag_contradicts_its_space_is_not_served(
    published: bool,
) -> None:
    tags = adapt.EnvTags(
        observation={"camera": adapt.ImageTag(adapt.IMAGE_PRIMARY, layout="chw")},
        action=ACTION,
    )
    env: Any = Vector(np.stack([PICTURE, PICTURE]))
    options: dict[str, Any] = {"tags": tags}
    if published:
        env, options = adapt.tag(env, tags, validate=False), {}
    with pytest.raises(adapt.AdapterResolutionError, match='looks like "hwc"'):
        rlmesh.EnvServer(env, "127.0.0.1:0", **options)


def test_one_number_of_the_wrong_dtype_is_not_called_several_actions() -> None:
    env = Acts(gym.spaces.Box(0, 9, (), np.float32))
    with pytest.raises(ValueError, match="float64") as refused:
        rlmesh.numpy.Model(lambda _: np.array([2.5])).run(env, episodes=1)
    assert "returned 1 actions" not in str(refused.value)
