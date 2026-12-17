from __future__ import annotations

import copy
import hashlib
import importlib
import math
import statistics
import time
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
import rlmesh.numpy

spaces = gym.spaces

ADDRESS = ":0/gym"


def digest(value: Any) -> int:
    h = hashlib.sha256()

    def walk(v: Any) -> None:
        if isinstance(v, dict):
            for k in sorted(v):
                h.update(repr(k).encode())
                walk(v[k])
        elif isinstance(v, (tuple, list)):
            for x in v:
                walk(x)
        elif isinstance(v, str):
            h.update(v.encode())
        else:
            a = np.asarray(v)
            h.update(str(a.dtype).encode() + a.tobytes())

    walk(value)
    return int(h.hexdigest()[:8], 16)


class SpaceEnv(gym.Env):  # type: ignore[misc]
    metadata: ClassVar[dict[str, Any]] = {
        "render_modes": ["rgb_array"],
        "render_fps": 30,
    }

    def __init__(
        self,
        observation_space: Any = None,
        action_space: Any = None,
        *,
        info: Callable[[int], dict[str, Any]] | None = None,
        raise_in: str | None = None,
    ) -> None:
        self.observation_space = observation_space or spaces.Box(
            -1, 1, (3,), np.float32
        )
        self.action_space = action_space or spaces.Box(-1, 1, (3,), np.float32)
        self.render_mode = "rgb_array"
        self.extra_info = info or (lambda t: {})
        self.raise_in = raise_in
        self.actions: list[Any] = []
        self.options: list[Any] = []
        self._t = 0
        self._len = 3

    def reset(self, *, seed: int | None = None, options: Any = None) -> Any:
        super().reset(seed=seed)
        if seed is not None:
            self.observation_space.seed(seed)
        self.options.append(options)
        if self.raise_in == "reset":
            raise ValueError("boom in reset")
        self._t = 0
        self._len = int(self.np_random.integers(2, 6))
        return self.observation_space.sample(), {"len": self._len, **self.extra_info(0)}

    def step(self, action: Any) -> Any:
        self.actions.append(action)
        self._t += 1
        if self.raise_in == "step":
            raise RuntimeError("boom in step")
        done = self._t >= self._len
        reward = (digest(action) % 1000) / 1000 + self._t / 7
        info = {"t": self._t, **self.extra_info(self._t)}
        return (
            self.observation_space.sample(),
            reward,
            done and self._len % 2 == 0,
            done and self._len != 2,
            info,
        )

    def render(self) -> Any:
        frame = np.zeros((4, 5, 3), np.uint8)
        frame[..., 0] = self._t
        return frame


def make(env_id: str, **kwargs: Any) -> Any:
    env = gym.make(env_id, **kwargs)
    unwrapped: Any = env.unwrapped
    unwrapped.metadata = {
        k: v for k, v in unwrapped.metadata.items() if k != "autoreset_mode"
    }
    return env


@contextmanager
def served(env: Any) -> Iterator[Any]:
    server = rlmesh.EnvServer(env, ADDRESS)
    server.start()
    vector = hasattr(env, "num_envs") and env.num_envs > 1
    cls = rlmesh.numpy.RemoteVectorEnv if vector else rlmesh.numpy.RemoteEnv
    remote = cls(server.address)
    try:
        yield remote
    finally:
        remote.close()
        server.shutdown()


def difference(a: Any, b: Any, *, scalars: bool = False, path: str = "") -> str | None:
    if isinstance(a, dict) or isinstance(b, dict):
        if not (isinstance(a, dict) and isinstance(b, dict)) or set(a) != set(b):
            return f"{path}: keys {sorted(a) if isinstance(a, dict) else a!r} vs {sorted(b) if isinstance(b, dict) else b!r}"
        for k in a:
            d = difference(a[k], b[k], scalars=scalars, path=f"{path}[{k!r}]")
            if d:
                return d
        return None
    if isinstance(a, (tuple, list)):
        if type(a) is not type(b) or len(a) != len(b):
            return f"{path}: {type(a).__name__} vs {type(b).__name__}"
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            d = difference(x, y, scalars=scalars, path=f"{path}[{i}]")
            if d:
                return d
        return None
    if (
        scalars
        and np.ndim(a) == 0
        and np.ndim(b) == 0
        and not isinstance(a, (str, bytes))
    ):
        x, y = np.asarray(a).item(), np.asarray(b).item()
        same = x == y or (isinstance(x, float) and math.isnan(x) and math.isnan(y))
        return None if same else f"{path}: {a!r} vs {b!r}"
    if type(a) is not type(b):
        return f"{path}: {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, np.ndarray) and a.dtype == object:
        if b.dtype != object or a.shape != b.shape:
            return f"{path}: {a!r} vs {b!r}"
        return difference(list(a.ravel()), list(b.ravel()), scalars=scalars, path=path)
    if isinstance(a, (np.ndarray, np.generic)):
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            return f"{path}: {a!r} vs {b!r}"
        return None
    if isinstance(a, float) and math.isnan(a) and math.isnan(b):
        return None
    return None if a == b else f"{path}: {a!r} vs {b!r}"


def rollout(
    env: Any, actions: list[Any], seeds: tuple[int, ...] = (3, 11), steps: int = 12
) -> list[Any]:
    trace: list[Any] = []
    i = 0
    for seed in seeds:
        trace.append(env.reset(seed=seed))
        for _ in range(steps):
            transition = env.step(actions[i % len(actions)])
            i += 1
            trace.append(transition)
            if transition[2] or transition[3]:
                break
    return trace


def sampled(space: Any, n: int = 32) -> list[Any]:
    space = copy.deepcopy(space)
    space.seed(123)
    return [space.sample() for _ in range(n)]


def assert_matches(
    make: Callable[[], Any], *, scalars: bool = False, **run: Any
) -> None:
    reference = make()
    actions = sampled(reference.action_space)
    want = rollout(reference, actions, **run)
    with served(make()) as remote:
        assert remote.observation_space == reference.observation_space
        assert remote.action_space == reference.action_space
        got = rollout(remote, actions, **run)
    assert difference(want, got, scalars=scalars) is None


SPACES = {
    "box_f32_bounded": spaces.Box(-1.0, 2.0, (3,), np.float32),
    "box_f64_inf": spaces.Box(-np.inf, np.inf, (2, 2), np.float64),
    "box_mixed_bounds": spaces.Box(
        np.array([-1.0, -np.inf], np.float32), np.array([np.inf, 3.0], np.float32)
    ),
    "box_f16": spaces.Box(-1.0, 1.0, (4,), np.float16),
    "box_i8": spaces.Box(-5, 5, (3,), np.int8),
    "box_u8_image": spaces.Box(0, 255, (6, 5, 3), np.uint8),
    "box_u16": spaces.Box(0, 60000, (2,), np.uint16),
    "box_i64": spaces.Box(-(2**40), 2**40, (2,), np.int64),
    "box_u64": spaces.Box(0, 2**40, (2,), np.uint64),
    "box_i16": spaces.Box(-300, 300, (3,), np.int16),
    "box_i32": spaces.Box(-(2**20), 2**20, (3,), np.int32),
    "box_u32": spaces.Box(0, 2**30, (2,), np.uint32),
    "box_bool": spaces.Box(0, 1, (3,), np.bool_),
    "discrete": spaces.Discrete(4),
    "discrete_start": spaces.Discrete(5, start=-2),
    "multi_discrete": spaces.MultiDiscrete([3, 5, 2]),
    "multi_discrete_2d": spaces.MultiDiscrete(np.array([[2, 3], [4, 5]])),
    "multi_discrete_start": spaces.MultiDiscrete([3, 4], start=[-1, 5]),
    "multi_binary": spaces.MultiBinary(4),
    "multi_binary_2d": spaces.MultiBinary([2, 3]),
    "dict_flat": spaces.Dict(
        {"pos": spaces.Box(-1, 1, (2,), np.float32), "gripper": spaces.Discrete(2)}
    ),
    "dict_nested": spaces.Dict(
        {
            "robot": spaces.Dict(
                {"q": spaces.Box(-1, 1, (3,), np.float32), "mode": spaces.Discrete(2)}
            ),
            "scene": spaces.Dict({"img": spaces.Box(0, 255, (4, 4, 3), np.uint8)}),
        }
    ),
    "dict_keys_that_escape_alike": spaces.Dict(
        {"Pos": spaces.Discrete(3), "pos": spaces.Discrete(5)}
    ),
    "dict_key_named_action": spaces.Dict(
        {"action": spaces.Box(-1, 1, (1,), np.float32)}
    ),
    "tuple": spaces.Tuple((spaces.Discrete(2), spaces.Box(-1, 1, (2,), np.float32))),
    "tuple_nested": spaces.Tuple(
        (
            spaces.Dict({"a": spaces.Discrete(2)}),
            spaces.Tuple((spaces.MultiBinary(2), spaces.Box(-1, 1, (2,), np.float32))),
        )
    ),
    "text": spaces.Text(12, min_length=1, charset="abc xyz"),
}
ACTION_SPACES = [
    "box_f32_bounded",
    "box_f64_inf",
    "box_i8",
    "box_i32",
    "discrete",
    "discrete_start",
    "multi_discrete_2d",
    "multi_discrete_start",
    "multi_binary",
    "multi_binary_2d",
    "dict_nested",
    "tuple",
    "text",
]


@pytest.mark.parametrize("name", sorted(SPACES))
def test_an_observation_space_and_its_values_round_trip_bit_exact(name: str) -> None:
    assert_matches(lambda: SpaceEnv(copy.deepcopy(SPACES[name])))


@pytest.mark.parametrize("name", sorted(ACTION_SPACES))
def test_an_action_space_reaches_the_env_bit_exact(name: str) -> None:
    assert_matches(lambda: SpaceEnv(action_space=copy.deepcopy(SPACES[name])))


def rich_info(t: int) -> dict[str, Any]:
    return {
        "nested": {"a": {"b": t, "c": [1, 2.5, "x"]}, "flag": t % 2 == 0},
        "nan": float("nan"),
        "inf": -float("inf"),
        "bytes": b"\x00\xff",
        "$dollar": 1,
        "none": None,
        "third": 1 / 3,
        "is_success": t >= 3,
    }


def test_info_round_trips_as_the_env_produced_it() -> None:
    assert_matches(lambda: SpaceEnv(info=rich_info))


GYM_ENVS = [
    ("CartPole-v1", 200),
    ("Acrobot-v1", 40),
    ("MountainCarContinuous-v0", 40),
    ("Pendulum-v1", 60),
    ("FrozenLake-v1", 30),
    ("Blackjack-v1", 10),
    ("InvertedPendulum-v5", 60),
    ("HalfCheetah-v5", 40),
]


@pytest.mark.parametrize(("env_id", "steps"), GYM_ENVS)
def test_a_gymnasium_env_steps_as_it_does_unserved(env_id: str, steps: int) -> None:
    if env_id.endswith("-v5"):
        pytest.importorskip(
            "mujoco",
            reason="MuJoCo rows run in mise run test:python:mujoco (release:check)",
        )
    assert_matches(lambda: make(env_id), scalars=True, seeds=(0, 1), steps=steps)


def test_the_remote_env_passes_gymnasiums_env_checker() -> None:
    from gymnasium.utils.env_checker import check_env

    def warned(env: Any) -> set[str]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_env(env, skip_render_check=True)
        return {str(w.message) for w in caught}

    expected = warned(make("CartPole-v1").unwrapped)
    with served(make("CartPole-v1").unwrapped) as remote:
        assert warned(remote) == expected


def test_the_remote_env_is_a_gymnasium_env_with_the_envs_attributes() -> None:
    reference = make("CartPole-v1", render_mode="rgb_array")
    with served(make("CartPole-v1", render_mode="rgb_array")) as remote:
        assert isinstance(remote, gym.Env)
        assert remote.unwrapped is remote
        assert remote.metadata == reference.metadata
        assert remote.render_mode == "rgb_array"
        remote.reset(seed=4)
        assert remote.np_random is not None


WRAPPERS = {
    "TimeLimit": lambda e: gym.wrappers.TimeLimit(e, max_episode_steps=7),
    "FrameStackObservation": lambda e: gym.wrappers.FrameStackObservation(e, 3),
    "RecordEpisodeStatistics": gym.wrappers.RecordEpisodeStatistics,
}


@pytest.mark.parametrize("wrapper", sorted(WRAPPERS))
def test_a_client_side_wrapper_behaves_as_on_the_env_itself(wrapper: str) -> None:
    wrap = WRAPPERS[wrapper]
    reference = wrap(make("CartPole-v1"))
    actions = sampled(reference.action_space)
    want = rollout(reference, actions, seeds=(0, 1), steps=40)
    with served(make("CartPole-v1")) as remote:
        got = rollout(wrap(remote), actions, seeds=(0, 1), steps=40)
    for trace in (want, got):
        for transition in trace:
            transition[-1].get("episode", {}).pop("t", None)
    assert difference(want, got, scalars=True) is None


def test_a_dict_observation_flattens_as_on_the_env_itself() -> None:
    space = SPACES["dict_nested"]
    reference = gym.wrappers.FlattenObservation(SpaceEnv(copy.deepcopy(space)))
    actions = sampled(reference.action_space)
    want = rollout(reference, actions)
    with served(SpaceEnv(copy.deepcopy(space))) as remote:
        got = rollout(gym.wrappers.FlattenObservation(remote), actions)
    assert difference(want, got) is None


def test_render_returns_the_envs_frame() -> None:
    reference = SpaceEnv()
    reference.reset(seed=1)
    reference.step(reference.action_space.sample())
    with served(SpaceEnv()) as remote:
        remote.reset(seed=1)
        remote.step(remote.action_space.sample())
        assert difference(reference.render(), remote.render()) is None


def test_actions_are_cast_to_the_space_dtype_and_refused_when_the_kind_differs() -> (
    None
):
    box, discrete = SpaceEnv(), SpaceEnv(action_space=spaces.Discrete(3))
    with served(box) as remote:
        remote.reset(seed=0)
        remote.step(np.array([0.1, 0.2, 0.3]))
        remote.step([0.5, -0.5, 1.0])
        with pytest.raises(TypeError, match="shape"):
            remote.step(np.zeros(4))
    assert [a.dtype for a in box.actions] == [np.float32, np.float32]
    assert box.actions[1].tolist() == [0.5, -0.5, 1.0]
    with served(discrete) as remote:
        remote.reset(seed=0)
        remote.step(np.int32(2))
        remote.step(1)
        with pytest.raises(TypeError, match="float64"):
            remote.step(1.0)
    assert discrete.actions == [2, 1]


class Fixed(gym.Env):  # type: ignore[misc]
    def __init__(self, space: Any, observation: Any) -> None:
        self.observation_space = space
        self.action_space = spaces.Discrete(2)
        self.observation = observation

    def reset(self, *, seed: int | None = None, options: Any = None) -> Any:
        return self.observation, {}

    def step(self, action: Any) -> Any:
        return self.observation, 0.0, False, False, {}


PIXELS = np.random.default_rng(0).integers(0, 256, (4, 6, 3), np.uint8)
OBSERVED_AS_UINT8 = {
    "uint8": PIXELS,
    "reversed_view": PIXELS[:, ::-1],
    "every_other_row": PIXELS[::2],
    "fortran_order": np.asfortranarray(PIXELS),
    "read_only": np.frombuffer(PIXELS.tobytes(), np.uint8).reshape(PIXELS.shape),
    "bool": PIXELS > 127,
    "int64_in_range": PIXELS.astype(np.int64),
    "int8_in_range": (PIXELS // 2).astype(np.int8),
    "float_integral": PIXELS.astype(np.float64),
    "nested_lists": PIXELS.tolist(),
}


@pytest.mark.parametrize("case", sorted(OBSERVED_AS_UINT8))
def test_an_integer_observation_arrives_as_the_space_dtype_whatever_its_layout(
    case: str,
) -> None:
    sent = OBSERVED_AS_UINT8[case]
    want = np.asarray(sent).astype(np.uint8)
    space = spaces.Box(0, 255, want.shape, np.uint8)
    with served(Fixed(space, sent)) as remote:
        got, _ = remote.reset(seed=0)
        stepped = remote.step(0)[0]
    assert got.dtype == np.uint8 and np.array_equal(got, want)
    assert np.array_equal(stepped, want)


OUT_OF_RANGE = {
    "int64_above": (np.full((2, 2), 300, np.int64), "not representable"),
    "int8_below": (np.full((2, 2), -1, np.int8), "not representable"),
    "uint16_above": (np.full((2, 2), 256, np.uint16), "not representable"),
    "float_fraction": (np.full((2, 2), 1.5), "not integral"),
    "float_nan": (np.full((2, 2), np.nan), "not integral"),
}


@pytest.mark.parametrize("case", sorted(OUT_OF_RANGE))
def test_an_integer_observation_that_would_wrap_or_truncate_is_refused(
    case: str,
) -> None:
    sent, why = OUT_OF_RANGE[case]
    space = spaces.Box(0, 255, sent.shape, np.uint8)
    with served(Fixed(space, sent)) as remote:
        with pytest.raises(rlmesh.EnvironmentException, match=why):
            remote.reset(seed=0)


def test_int64_extremes_arrive_in_an_int64_space() -> None:
    limits = np.iinfo(np.int64)
    sent = np.array([limits.min, limits.max, 0], np.int64)
    space = spaces.Box(limits.min, limits.max, sent.shape, np.int64)
    with served(Fixed(space, sent)) as remote:
        got, _ = remote.reset(seed=0)
    assert got.dtype == np.int64 and np.array_equal(got, sent)


class Converted:
    def __init__(self, array: Any) -> None:
        self.array = array
        self.conversions = 0

    def __array__(self, dtype: Any = None, copy: Any = None) -> Any:
        self.conversions += 1
        return self.array if dtype is None else self.array.astype(dtype)


@pytest.mark.parametrize("layout", ["contiguous", "reversed", "fortran"])
def test_an_observation_is_converted_to_an_array_once_whatever_its_layout(
    layout: str,
) -> None:
    array = {
        "contiguous": PIXELS,
        "reversed": PIXELS[:, ::-1],
        "fortran": np.asfortranarray(PIXELS),
    }[layout]
    sent = Converted(array)
    space = spaces.Box(0, 255, array.shape, np.uint8)
    with served(Fixed(space, sent)) as remote:
        got, _ = remote.reset(seed=0)
        remote.step(0)
    assert np.array_equal(got, array)
    assert sent.conversions == 2


class Batch(gym.vector.VectorEnv):  # type: ignore[misc]
    def __init__(self, observations: Any, space: Any) -> None:
        self.num_envs = len(observations)
        self.single_observation_space = space
        self.single_action_space = spaces.Discrete(2)
        self.observation_space = gym.vector.utils.batch_space(space, self.num_envs)
        self.action_space = gym.vector.utils.batch_space(
            self.single_action_space, self.num_envs
        )
        self.observations = observations

    def reset(self, *, seed: Any = None, options: Any = None) -> Any:
        return self.observations, {}

    def step(self, actions: Any) -> Any:
        done = np.zeros(self.num_envs, bool)
        return self.observations, np.zeros(self.num_envs), done, done, {}


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.int64])
def test_a_batch_of_arrays_is_split_into_lanes_without_an_object_per_element(
    dtype: Any,
) -> None:
    import tracemalloc

    lanes = np.random.default_rng(0).integers(0, 256, (4, 64, 64, 3)).astype(dtype)
    space = spaces.Box(0, 255, lanes.shape[1:], dtype)
    actions = np.zeros(4, np.int64)
    with served(Batch(lanes, space)) as remote:
        got, _ = remote.reset(seed=0)
        remote.step(actions)
        tracemalloc.start()
        try:
            stepped = remote.step(actions)[0]
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    assert got.dtype == dtype and np.array_equal(got, lanes)
    assert np.array_equal(stepped, lanes)
    assert peak < 2 * lanes.nbytes


BATCH_LAYOUTS = {
    "contiguous": lambda lanes: lanes,
    "fortran": np.asfortranarray,
    "reversed": lambda lanes: lanes[:, ::-1],
    "every_other_lane": lambda lanes: np.repeat(lanes, 2, axis=0)[::2],
}


@pytest.mark.parametrize("layout", sorted(BATCH_LAYOUTS))
def test_a_batch_arrives_by_value_whatever_its_layout(layout: str) -> None:
    lanes = BATCH_LAYOUTS[layout](np.stack([PIXELS, PIXELS[::-1], PIXELS // 2]))
    space = spaces.Box(0, 255, PIXELS.shape, np.uint8)
    with served(Batch(lanes, space)) as remote:
        got, _ = remote.reset(seed=0)
    assert got.dtype == np.uint8 and np.array_equal(got, lanes)


REFUSED_LANES = {
    "int64_above": (np.int64, 300, "not representable"),
    "float_fraction": (np.float64, 1.5, "not integral"),
    "float_nan": (np.float64, np.nan, "not integral"),
}


@pytest.mark.parametrize("case", sorted(REFUSED_LANES))
def test_a_batch_with_one_lane_that_would_wrap_or_truncate_is_refused(
    case: str,
) -> None:
    dtype, bad, why = REFUSED_LANES[case]
    lanes = np.zeros((3, 4), dtype)
    lanes[1, 2] = bad
    space = spaces.Box(0, 255, (4,), np.uint8)
    with served(Batch(lanes, space)) as remote:
        with pytest.raises(rlmesh.EnvironmentException, match=why):
            remote.reset(seed=0)


def test_a_masked_batch_keeps_its_mask() -> None:
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    mask = np.zeros((3, 4), bool)
    mask[1, 2] = True
    floats = spaces.Box(-1000, 1000, (4,), np.float32)
    with served(Batch(np.ma.MaskedArray(data), floats)) as remote:
        got, _ = remote.reset(seed=0)
    assert np.array_equal(got, data)
    for masked, space in (
        (np.ma.MaskedArray(data, mask), floats),
        (
            np.ma.MaskedArray(data.astype(np.uint8), mask),
            spaces.Box(0, 255, (4,), np.uint8),
        ),
    ):
        with served(Batch(masked, space)) as remote:
            with pytest.raises(rlmesh.EnvironmentException, match="doesn't fit"):
                remote.reset(seed=0)


def test_a_batch_with_the_wrong_number_of_lanes_is_refused() -> None:
    space = spaces.Box(0, 255, PIXELS.shape, np.uint8)
    env = Batch(np.stack([PIXELS] * 3), space)
    env.observations = np.stack([PIXELS] * 2)
    with served(env) as remote:
        with pytest.raises(rlmesh.EnvironmentException, match="expected 3 batched"):
            remote.reset(seed=0)


@pytest.mark.parametrize(
    ("where", "error"),
    [("reset", ValueError), ("step", RuntimeError)],
)
def test_an_env_error_raises_at_once_with_its_type_and_message(
    where: str, error: type[Exception]
) -> None:
    env = SpaceEnv(raise_in=where)
    with served(env) as remote:
        started = time.perf_counter()
        with pytest.raises(error, match=f"boom in {where}") as raised:
            remote.reset(seed=0)
            remote.step(remote.action_space.sample())
        assert isinstance(raised.value, rlmesh.EnvironmentException)
        assert str(raised.value) == f"boom in {where}"
        assert raised.value.phase == where
        assert time.perf_counter() - started < 10, "raised, not retried"
        env.raise_in = None
        remote.reset(seed=1)


class Unencodable:
    pass


REFUSED = {
    "graph": (
        lambda: SpaceEnv(
            spaces.Graph(spaces.Box(-1, 1, (2,), np.float32), spaces.Discrete(2))
        ),
        "Graph",
    ),
    "sequence": (lambda: SpaceEnv(spaces.Sequence(spaces.Discrete(3))), "Sequence"),
    "one_of": (
        lambda: SpaceEnv(spaces.OneOf((spaces.Discrete(2), spaces.Discrete(3)))),
        "OneOf",
    ),
    "scalar_box": (lambda: SpaceEnv(spaces.Box(-1, 1, (), np.float32)), "shape"),
    "info_object": (lambda: SpaceEnv(info=lambda t: {"thing": Unencodable()}), "thing"),
    "info_big_int": (lambda: SpaceEnv(info=lambda t: {"big": 2**70}), "big"),
}


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_what_the_wire_cannot_carry_is_refused_at_once_by_name(case: str) -> None:
    build, name = REFUSED[case]
    started = time.perf_counter()
    with pytest.raises((TypeError, ValueError), match=name):
        with served(build()) as remote:
            remote.reset(seed=0)
            remote.step(remote.action_space.sample())
    assert time.perf_counter() - started < 10, "refused, not retried"


RESET_OPTIONS = {
    "goal": np.arange(3, dtype=np.int16),
    "scale": np.float32(0.5),
    "mode": "hard",
    "nested": {"weights": np.ones((2, 2))},
}


def test_reset_options_reach_the_env_as_given() -> None:
    env = SpaceEnv()
    with served(env) as remote:
        remote.reset(seed=0, options=RESET_OPTIONS)
        remote.reset()
    assert difference([RESET_OPTIONS, None], env.options) is None


def test_an_unseeded_reset_continues_the_envs_random_stream() -> None:
    assert_matches(lambda: make("CartPole-v1"), scalars=True, seeds=(5, None, None))


class BothDone(SpaceEnv):
    def step(self, action: Any) -> Any:
        obs, reward, _, _, info = super().step(action)
        return obs, reward, True, True, info


def test_a_step_both_terminated_and_truncated_arrives_so() -> None:
    assert_matches(BothDone)


class Strided(gym.ObservationWrapper):  # type: ignore[misc]
    def __init__(self, env: Any) -> None:
        super().__init__(env)
        self.observation_space = spaces.Box(0, 255, (4, 3), np.uint8)

    def observation(self, observation: Any) -> Any:
        frame = np.arange(48, dtype=np.uint8).reshape(8, 6)
        return (frame + np.uint8(abs(observation[0]) * 100))[::-2, ::2]


def test_non_contiguous_observations_and_actions_arrive_by_value() -> None:
    def build() -> Any:
        return Strided(SpaceEnv(action_space=spaces.Box(-1, 1, (3,), np.float32)))

    reference = build()
    strided = np.linspace(-1, 1, 9, dtype=np.float32)[::3]
    want = rollout(reference, [strided])
    with served(build()) as remote:
        got = rollout(remote, [strided])
    assert difference(want, got) is None
    assert not strided.flags.c_contiguous


SERVED_WRAPPED = {
    "RecordEpisodeStatistics": lambda: gym.wrappers.RecordEpisodeStatistics(
        make("CartPole-v1")
    ),
    "FrameStackObservation": lambda: gym.wrappers.FrameStackObservation(
        make("CartPole-v1"), 3
    ),
}


@pytest.mark.parametrize("case", sorted(SERVED_WRAPPED))
def test_an_env_served_already_wrapped_steps_as_it_does_unserved(case: str) -> None:
    build = SERVED_WRAPPED[case]
    reference = build()
    actions = sampled(reference.action_space)
    want = rollout(reference, actions, seeds=(0, 1), steps=40)
    with served(build()) as remote:
        got = rollout(remote, actions, seeds=(0, 1), steps=40)
    for trace in (want, got):
        for transition in trace:
            transition[-1].get("episode", {}).pop("t", None)
    assert difference(want, got, scalars=True) is None


def test_the_env_s_spec_is_forwarded_and_close_detaches() -> None:
    reference = make("CartPole-v1")
    env = make("CartPole-v1")
    closed: list[bool] = []
    env.unwrapped.close = lambda: closed.append(True)
    server = rlmesh.EnvServer(env, ADDRESS)
    server.start()
    try:
        remote = rlmesh.numpy.RemoteEnv(server.address)
        assert remote.spec is not None and reference.spec is not None
        assert remote.spec.id == reference.spec.id == "CartPole-v1"
        assert remote.spec.max_episode_steps == reference.spec.max_episode_steps
        remote.close()
        assert not closed, "close() detaches; the server owns the env"
        again = rlmesh.numpy.RemoteEnv(server.address)
        again.reset(seed=0)
        again.close()
    finally:
        server.shutdown()
    assert closed, "shutdown() closes the served env"


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_every_backend_s_remote_env_is_a_gymnasium_env(backend: str) -> None:
    module = importlib.import_module(f"rlmesh.{backend}")
    importlib.import_module(backend)
    reference = make("CartPole-v1", render_mode="rgb_array")
    server = rlmesh.EnvServer(make("CartPole-v1", render_mode="rgb_array"), ADDRESS)
    server.start()
    try:
        remote = module.RemoteEnv(server.address)
        try:
            assert isinstance(remote, gym.Env)
            assert remote.unwrapped is remote
            assert remote.metadata == reference.metadata
            assert remote.render_mode == "rgb_array"
            assert remote.observation_space == reference.observation_space
            assert remote.action_space == reference.action_space
            wrapped = gym.wrappers.RecordEpisodeStatistics(remote)
            obs, _ = wrapped.reset(seed=0)
            want, _ = reference.reset(seed=0)
            assert np.asarray(obs).tobytes() == want.tobytes()
            _, reward, *_ = wrapped.step(remote.action_space.sample())
            assert reward == 1.0
        finally:
            remote.close()
    finally:
        server.shutdown()


AR = gym.vector.AutoresetMode
VECTORS = {
    "sync_next_step": lambda: gym.vector.SyncVectorEnv(
        [lambda: make("CartPole-v1")] * 3, autoreset_mode=AR.NEXT_STEP
    ),
    "sync_same_step": lambda: gym.vector.SyncVectorEnv(
        [lambda: make("CartPole-v1")] * 3, autoreset_mode=AR.SAME_STEP
    ),
    "sync_disabled": lambda: gym.vector.SyncVectorEnv(
        [lambda: make("CartPole-v1")] * 3, autoreset_mode=AR.DISABLED
    ),
    "async": lambda: gym.vector.AsyncVectorEnv(
        [lambda: make("CartPole-v1")] * 2, context="spawn"
    ),
    "vector_entry_point": lambda: gym.make_vec(
        "CartPole-v1", num_envs=4, vectorization_mode="vector_entry_point"
    ),
    "sync_dict_obs": lambda: gym.vector.SyncVectorEnv(
        [lambda: SpaceEnv(copy.deepcopy(SPACES["dict_nested"]))] * 2
    ),
}
VECTOR_STEPS = {"sync_disabled": 8}


def vector_rollout(env: Any, actions: list[Any], steps: int) -> list[Any]:
    trace: list[Any] = [env.reset(seed=7)]
    for k in range(steps):
        trace.append(env.step(actions[k % len(actions)]))
    return trace


@pytest.mark.parametrize("case", sorted(VECTORS))
def test_a_vector_env_steps_as_it_does_unserved(case: str) -> None:
    reference = VECTORS[case]()
    actions = sampled(reference.action_space)
    steps = VECTOR_STEPS.get(case, 20)
    want = vector_rollout(reference, actions, steps)
    with served(VECTORS[case]()) as remote:
        assert isinstance(remote, gym.vector.VectorEnv)
        assert remote.single_observation_space == reference.single_observation_space
        assert remote.observation_space == reference.observation_space
        assert remote.action_space == reference.action_space
        got = vector_rollout(remote, actions, steps)
    if case == "vector_entry_point":
        want[1:] = [(obs, r.astype(np.float64), *rest) for obs, r, *rest in want[1:]]
    assert difference(want, got) is None


@pytest.mark.parametrize("mode", ["NEXT_STEP", "SAME_STEP"])
def test_a_vector_env_s_info_arrays_arrive_as_arrays_with_their_dtypes(
    mode: str,
) -> None:
    def build() -> Any:
        return gym.wrappers.vector.RecordEpisodeStatistics(
            gym.vector.SyncVectorEnv(
                [lambda: make("CartPole-v1")] * 3, autoreset_mode=AR[mode]
            )
        )

    reference = build()
    actions = sampled(reference.action_space)
    want = vector_rollout(reference, actions, 40)
    with served(build()) as remote:
        got = vector_rollout(remote, actions, 40)
    for trace in (want, got):
        for transition in trace:
            transition[-1].get("episode", {}).pop("t", None)
    assert any("episode" in t[-1] for t in want)
    assert difference([t[-1] for t in want], [t[-1] for t in got]) is None


class ListInfo(gym.vector.VectorWrapper):  # type: ignore[misc]
    def reset(self, **kwargs: Any) -> Any:
        obs, info = self.env.reset(**kwargs)
        return obs, {**info, "lanes": ["a", "b", "c"]}

    def step(self, actions: Any) -> Any:
        *transition, info = self.env.step(actions)
        return (*transition, {**info, "lanes": [1, 2, 3]})


def test_a_vector_env_s_plain_list_in_info_arrives_as_a_list() -> None:
    def build() -> Any:
        return ListInfo(gym.vector.SyncVectorEnv([lambda: make("CartPole-v1")] * 3))

    reference = build()
    actions = sampled(reference.action_space)
    want = vector_rollout(reference, actions, 5)
    with served(build()) as remote:
        got = vector_rollout(remote, actions, 5)
    assert all(isinstance(t[-1]["lanes"], list) for t in got)
    assert difference(want, got) is None


def test_remote_envs_vectorise_on_the_client_side() -> None:
    reference = gym.vector.SyncVectorEnv([lambda: make("CartPole-v1")] * 2)
    actions = sampled(reference.action_space)
    want = vector_rollout(reference, actions, 40)
    with (
        served(make("CartPole-v1")) as a,
        served(make("CartPole-v1")) as b,
    ):
        remotes = iter((a, b))
        got = vector_rollout(
            gym.vector.SyncVectorEnv([lambda: next(remotes)] * 2), actions, 40
        )
    assert difference(want, got, scalars=True) is None


def test_gymnasium_makes_an_id_registered_with_a_remote_env() -> None:
    with served(make("CartPole-v1")) as remote:
        gym.register(
            "RemoteCartPole-v0", entry_point=lambda: remote, max_episode_steps=3
        )
        try:
            env = gym.make("RemoteCartPole-v0")
        finally:
            gym.registry.pop("RemoteCartPole-v0")
        assert env.unwrapped is remote
        assert env.spec is not None and env.spec.id == "RemoteCartPole-v0"
        assert remote.spec.id == "RemoteCartPole-v0"
        env.reset(seed=0)
        transitions = [env.step(k % 2) for k in range(3)]
        assert [t[3] for t in transitions] == [False, False, True]


@pytest.mark.parametrize(
    ("case", "mode"),
    [
        ("list", AR.DISABLED),
        ("sync_next_step", AR.NEXT_STEP),
        ("sync_same_step", AR.SAME_STEP),
        ("sync_disabled", AR.DISABLED),
    ],
)
def test_a_remote_vector_env_reports_how_the_server_resets_finished_lanes(
    case: str, mode: Any
) -> None:
    served_envs: Any = (
        [make("CartPole-v1") for _ in range(2)] if case == "list" else VECTORS[case]()
    )
    server = rlmesh.EnvServer(served_envs, ADDRESS)
    server.start()
    try:
        remote = rlmesh.numpy.RemoteVectorEnv(server.address)
        assert remote.env_contract.autoreset_mode == mode.value
        assert remote.metadata["autoreset_mode"] is mode
        remote.close()
    finally:
        server.shutdown()


def test_a_process_forked_after_its_parent_connected_is_refused_rather_than_left_waiting() -> (
    None
):
    import os
    import select

    with served(make("CartPole-v1")) as remote:
        read, write = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(read)
            try:
                rlmesh.numpy.RemoteEnv(remote.address)
                outcome = "connected"
            except BaseException as err:
                outcome = f"{type(err).__name__}: {err}"
            os.write(write, outcome.encode())
            os._exit(0)
        os.close(write)
        try:
            answered, _, _ = select.select([read], [], [], 30)
            outcome = os.read(read, 4096).decode() if answered else "no answer in 30 s"
        finally:
            os.close(read)
            if not answered:
                os.kill(pid, 9)
            os.waitpid(pid, 0)
    assert outcome.startswith(
        "RuntimeError: RLMesh cannot connect from a process forked"
    ), outcome


SERVE_IN_A_CHILD = """
import sys, gymnasium as gym, numpy as np, rlmesh

class Frames(gym.Env):
    def __init__(self, shape):
        self.observation_space = gym.spaces.Box(0, 255, shape, np.uint8)
        self.action_space = gym.spaces.Discrete(2)
        self.frame = np.random.default_rng(0).integers(0, 255, shape, np.uint8)
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.frame, {}
    def step(self, action):
        return self.frame, 0.0, False, False, {}

env = gym.make("CartPole-v1") if sys.argv[1] == "cartpole" else Frames(eval(sys.argv[1]))
server = rlmesh.EnvServer(env, ":0/gym")
server.start()
print(server.address, flush=True)
sys.stdin.read()
server.shutdown()
"""


@contextmanager
def served_in_a_child(env: str) -> Iterator[Any]:
    import subprocess
    import sys

    child = subprocess.Popen(
        [sys.executable, "-c", SERVE_IN_A_CHILD, env],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert child.stdout is not None and child.stdin is not None
    try:
        remote = rlmesh.numpy.RemoteEnv(child.stdout.readline().strip())
        try:
            yield remote
        finally:
            remote.close()
    finally:
        child.stdin.close()
        child.wait(timeout=10)


def median_step(env: str, steps: int) -> float:
    with served_in_a_child(env) as remote:
        remote.reset(seed=0)
        latencies = []
        for n in range(steps):
            started = time.perf_counter()
            _, _, terminated, truncated, _ = remote.step(n % 2)
            latencies.append(time.perf_counter() - started)
            if terminated or truncated:
                remote.reset()
    return statistics.median(latencies)


ANSWER_IN_A_CHILD = """
import socket, sys

reply = bytes(int(sys.argv[1]))
listener = socket.create_server(("127.0.0.1", 0))
print(listener.getsockname()[1], flush=True)
peer, _ = listener.accept()
peer.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
while peer.recv(1):
    peer.sendall(reply)
"""


@contextmanager
def answered_by_a_child(nbytes: int) -> Iterator[Callable[[], object]]:
    import socket
    import subprocess
    import sys

    child = subprocess.Popen(
        [sys.executable, "-c", ANSWER_IN_A_CHILD, str(nbytes)],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert child.stdout is not None
    try:
        port = int(child.stdout.readline())
        with socket.create_connection(("127.0.0.1", port), timeout=10) as peer:
            peer.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            reply = bytearray(nbytes)

            def round_trip() -> None:
                peer.sendall(b"x")
                rest = memoryview(reply)
                while rest:
                    received = peer.recv_into(rest)
                    if not received:
                        raise ConnectionError("the answering child went away")
                    rest = rest[received:]

            yield round_trip
    finally:
        child.kill()
        child.wait(timeout=10)


def seconds(call: Callable[[], object]) -> float:
    started = time.perf_counter()
    call()
    return time.perf_counter() - started


@pytest.mark.perf
def test_a_two_process_step_is_fast() -> None:
    assert median_step("cartpole", 2000) < 0.0005


IMAGES = {
    "image_224": ((224, 224, 3), 500),
    "image_480p": ((480, 640, 3), 300),
    "image_720p": ((720, 1280, 3), 200),
    "image_1080p": ((1080, 1920, 3), 100),
}
PASSES = 14


@pytest.mark.perf
@pytest.mark.parametrize("case", sorted(IMAGES))
def test_an_image_step_stays_within_reach_of_a_socket_round_trip(case: str) -> None:
    shape, rounds = IMAGES[case]
    nbytes = math.prod(shape)
    with (
        served_in_a_child(str(shape)) as image,
        served_in_a_child("(1, 1, 3)") as pixel,
        answered_by_a_child(nbytes) as round_trip,
    ):
        image.reset(seed=0)
        pixel.reset(seed=0)
        samples = [
            (
                seconds(lambda: image.step(0)),
                seconds(lambda: pixel.step(0)),
                seconds(round_trip),
            )
            for _ in range(rounds)
        ]
    step, empty, carried = (
        statistics.median(column) for column in zip(*samples, strict=True)
    )
    assert step < 2 * empty + PASSES * carried, (
        f"a step took {step * 1e3:.3f} ms; one with a single pixel takes "
        f"{empty * 1e3:.3f} ms and a socket carries the observation's {nbytes} "
        f"bytes in {carried * 1e3:.3f} ms"
    )
