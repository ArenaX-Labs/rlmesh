"""What a batched corner may return: one batched array, or one action for each lane."""

from __future__ import annotations

import contextlib
import importlib
from collections.abc import Callable
from typing import Any

import gymnasium
import numpy as np
import pytest
import rlmesh
import rlmesh.adapters as adapt
import rlmesh.numpy
from gymnasium import spaces
from gymnasium.vector import AutoresetMode, SyncVectorEnv

FRAMEWORKS = ["rlmesh", "numpy", "torch", "jax"]


class Takes(gymnasium.Env[Any, Any]):
    observation_space = spaces.Box(-1.0, 1.0, (1,), np.float32)

    def __init__(self, action_space: spaces.Space[Any], steps: int) -> None:
        self.action_space = action_space
        self.steps = steps
        self.taken: list[Any] = []

    def reset(self, **_: Any) -> tuple[Any, Any]:
        return np.zeros(1, np.float32), {}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, Any]:
        self.taken.append(plain(action))
        done = len(self.taken) == self.steps
        return np.zeros(1, np.float32), 0.0, done, False, {}


def plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(plain(item) for item in value)
    return np.asarray(value).tolist()


def model(framework: str) -> Any:
    if framework == "rlmesh":
        return rlmesh.Model
    pytest.importorskip(framework)
    return importlib.import_module(f"rlmesh.{framework}").Model


def arrays(framework: str) -> Callable[[Any], Any]:
    if framework == "torch":
        torch = pytest.importorskip("torch")
        return lambda value: torch.tensor(value, dtype=torch.float32)
    if framework == "jax":
        jnp = pytest.importorskip("jax.numpy")
        return lambda value: jnp.asarray(value, jnp.float32)
    return lambda value: np.asarray(value, np.float32)


def taken(
    framework: str,
    corner: str,
    answer: Any,
    lanes: int,
    action_space: spaces.Space[Any],
    *,
    replan_every: int = 1,
    steps: int = 1,
    spec: Any = None,
    tags: Any = None,
) -> list[Any]:
    envs = [Takes(action_space, steps) for _ in range(lanes)]
    vector: Any = SyncVectorEnv(
        [lambda env=env: env for env in envs], autoreset_mode=AutoresetMode.NEXT_STEP
    )
    if tags is not None:
        vector = adapt.tag(vector, tags)
    members = {corner: lambda self, observations: answer, "spec": spec}
    if framework == "rlmesh" and corner == "predict_chunk_batch":
        members["predict"] = lambda self, observation: pytest.fail("not asked")
    policy = type("Policy", (model(framework),), members)()
    clock = rlmesh.Clock.stepped(replan_every=replan_every)
    try:
        policy.run(vector, episodes=lanes, clock=clock)
    finally:
        policy.close()
        vector.close()
    return [env.taken for env in envs]


def forms(framework: str, wanted: list[Any]) -> list[Any]:
    """The ways to write ``wanted``, whose first axis is the lanes."""
    array = arrays(framework)
    rows = [array(row) for row in wanted]
    batched = [] if framework == "rlmesh" else [array(wanted)]
    return [*batched, rows, tuple(rows), wanted, tuple(wanted)]


@pytest.mark.parametrize("size", [1, 2, 3, 4])
@pytest.mark.parametrize("lanes", [1, 2, 3, 4])
@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_each_lane_gets_its_own_action(framework: str, lanes: int, size: int) -> None:
    box = spaces.Box(-1e3, 1e3, (size,), np.float32)
    wanted = [[lane * 10.0 + k for k in range(size)] for lane in range(lanes)]
    for answer in forms(framework, wanted):
        got = taken(framework, "predict_batch", answer, lanes, box)
        assert got == [[action] for action in wanted], type(answer)


@pytest.mark.parametrize("replan_every", [1, 2])
@pytest.mark.parametrize("size", [1, 2, 3])
@pytest.mark.parametrize("lanes", [1, 2, 3])
@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_each_lane_gets_its_own_chunk(
    framework: str, lanes: int, size: int, replan_every: int
) -> None:
    if framework == "rlmesh" and replan_every == 1:
        pytest.skip("a neutral model derives no single action from its chunks")
    box = spaces.Box(-1e3, 1e3, (size,), np.float32)
    wanted = [
        [[lane * 100.0 + frame * 10 + k for k in range(size)] for frame in range(2)]
        for lane in range(lanes)
    ]
    played = [[chunk[step % replan_every] for step in range(2)] for chunk in wanted]
    for answer in forms(framework, wanted):
        got = taken(
            framework,
            "predict_chunk_batch",
            answer,
            lanes,
            box,
            replan_every=replan_every,
            steps=2,
        )
        assert got == played, type(answer)


@pytest.mark.parametrize("answer", [[1, 2], (1, 2), np.array([1, 2])], ids=repr)
def test_a_number_for_each_lane(answer: Any) -> None:
    got = taken("numpy", "predict_batch", answer, 2, spaces.Discrete(5))
    assert got == [[1], [2]]


NUMBER = spaces.Discrete(999)
PAIR = spaces.Tuple((spaces.Box(-1e3, 1e3, (2,), np.float32), NUMBER))
TUPLES = {
    "pair": PAIR,
    "in a dict": spaces.Dict({"both": PAIR, "grip": NUMBER}),
    "in a tuple": spaces.Tuple((spaces.Tuple((NUMBER,) * 3), PAIR)),
}


def rows_for(space: spaces.Space[Any], count: int) -> list[Any]:
    def value(of: Any, row: int, start: int) -> Any:
        if isinstance(of, spaces.Dict):
            return {
                key: value(part, row, start + n)
                for n, (key, part) in enumerate(of.items())
            }
        if isinstance(of, spaces.Tuple):
            return tuple(
                value(part, row, start * 5 + n) for n, part in enumerate(of.spaces)
            )
        number = row * 100 + start
        return np.float32([number, number + 0.5]) if of.shape else number

    return [value(space, row, 1) for row in range(1, count + 1)]


def by_parts(rows: Any, space: Any) -> Any:
    if isinstance(space, spaces.Dict):
        return {
            key: by_parts([row[key] for row in rows], of) for key, of in space.items()
        }
    if isinstance(space, spaces.Tuple):
        return tuple(map(by_parts, zip(*rows, strict=True), space.spaces))
    return np.stack(rows)


def played(answer: Any, space: Any, steps: int, replan_every: int) -> list[Any]:
    env = Takes(space, steps)
    policy = type(
        "Policy", (rlmesh.numpy.Model,), {"predict_chunk": lambda self, _: answer}
    )()
    try:
        policy.run(env, clock=rlmesh.Clock.stepped(replan_every=replan_every))
    finally:
        policy.close()
    return env.taken


@pytest.mark.parametrize("space", TUPLES.values(), ids=TUPLES)
@pytest.mark.parametrize("lanes", [2, 3, 4])
@pytest.mark.parametrize("corner", ["predict", "predict_batch"])
def test_a_tuple_is_the_parts_and_a_list_has_a_tuple_for_each_lane(
    corner: str, lanes: int, space: Any
) -> None:
    rows = rows_for(space, lanes)
    for answer in (by_parts(rows, space), rows):
        got = taken("numpy", corner, answer, lanes, space)
        assert got == [[plain(row)] for row in rows]


@pytest.mark.parametrize("space", TUPLES.values(), ids=TUPLES)
@pytest.mark.parametrize("length", [1, 2, 3])
def test_a_tuple_is_the_parts_and_a_list_has_a_tuple_for_each_step(
    length: int, space: Any
) -> None:
    rows = rows_for(space, length)
    for answer in (by_parts(rows, space), rows):
        for replan_every in {1, length}:
            wanted = [plain(rows[tick % replan_every]) for tick in range(length)]
            assert played(answer, space, length, replan_every) == wanted


@pytest.mark.parametrize("space", TUPLES.values(), ids=TUPLES)
@pytest.mark.parametrize("replan_every", [1, 2])
@pytest.mark.parametrize("lanes", [1, 2, 3])
def test_a_chunk_for_each_lane(lanes: int, replan_every: int, space: Any) -> None:
    rows = rows_for(space, 2 * lanes)
    chunks = [rows[2 * lane : 2 * lane + 2] for lane in range(lanes)]
    wanted = [
        [plain(chunk[tick % replan_every]) for tick in range(2)] for chunk in chunks
    ]
    for answer in ([by_parts(chunk, space) for chunk in chunks], chunks):
        got = taken(
            "numpy",
            "predict_chunk_batch",
            answer,
            lanes,
            space,
            replan_every=replan_every,
            steps=2,
        )
        assert got == wanted


@pytest.mark.parametrize("lanes", [2, 3])
@pytest.mark.parametrize("corner", ["predict", "predict_batch", "predict_chunk"])
def test_anything_else_for_a_tuple_space_is_refused(corner: str, lanes: int) -> None:
    rows = rows_for(PAIR, lanes)
    refused: list[Any] = [
        [list(row) for row in rows],
        list(by_parts(rows, PAIR)),
        [list(part) for part in zip(*rows, strict=True)],
    ]
    if lanes != len(PAIR.spaces):
        refused.append(tuple(rows))
    for answer in refused:
        for space, given in (
            (PAIR, answer),
            (TUPLES["in a dict"], {"both": answer, "grip": rows[0][1:] * lanes}),
        ):
            with pytest.raises(
                Exception, match="for a Tuple space of 2 parts return a tuple"
            ):
                if corner == "predict_chunk":
                    played(given, space, lanes, 1)
                else:
                    taken("numpy", corner, given, lanes, space)


@pytest.mark.parametrize(
    ("pair", "given"),
    [
        ((1, 2, 99), "2 items, got 3"),
        ((1,), "2 items, got 1"),
        (1, "must be a tuple or list"),
    ],
    ids=["more", "fewer", "none"],
)
@pytest.mark.parametrize("corner", ["predict", "predict_batch", "predict_chunk"])
def test_an_action_with_another_number_of_parts_is_refused(
    corner: str, pair: Any, given: str
) -> None:
    both = spaces.Dict({"both": spaces.Tuple((NUMBER, NUMBER))})
    for space, right, wrong in (
        (both, {"both": (1, 2)}, {"both": pair}),
        (spaces.Tuple((NUMBER, both)), (3, {"both": (1, 2)}), (3, {"both": pair})),
    ):
        with pytest.raises(Exception, match=given):
            if corner == "predict_chunk":
                played([right, wrong], space, 2, 2)
            else:
                taken("numpy", corner, [right, wrong], 2, space)


@pytest.mark.parametrize("lanes", [1, 2, 3])
def test_a_neutral_model_splits_the_parts_too(lanes: int) -> None:
    rows = rows_for(PAIR, lanes)
    arms, grips = zip(*rows, strict=True)
    tensor = rlmesh.Tensor(np.stack(arms).tobytes(), [lanes, 2], "float32")
    for answer in (rows, (arms, grips), (tensor, list(grips))):
        got = taken("rlmesh", "predict_batch", answer, lanes, PAIR)
        assert got == [[plain(row)] for row in rows]
    with pytest.raises(Exception, match="for a Tuple space of 2 parts return a tuple"):
        taken("rlmesh", "predict_batch", [tensor, list(grips)], lanes, PAIR)


@pytest.mark.parametrize("corner", ["predict", "predict_batch"])
def test_a_dict_space_takes_a_list_for_each_key_or_a_dict_for_each_lane(
    corner: str,
) -> None:
    space = spaces.Dict({"arm": PAIR[0], "grip": NUMBER})
    rows = rows_for(space, 2)
    columns = {key: [row[key] for row in rows] for key in space}
    for answer in (rows, columns):
        assert taken("numpy", corner, answer, 2, space) == [
            [plain(row)] for row in rows
        ]
    with pytest.raises(Exception, match="grip"):
        taken("numpy", corner, [rows[0], {"arm": rows[1]["arm"]}], 2, space)


@pytest.mark.parametrize("vectorized", [False, True])
@pytest.mark.parametrize(
    "actions",
    [
        (np.array([10, 20]), np.array([11, 21])),
        [(10, 11), (20, 21)],
        ((10, 11), (20, 21)),
    ],
    ids=["parts", "list", "tuple"],
)
def test_a_remote_vector_env_reads_a_tuple_action_as_gymnasium_does(
    actions: Any, vectorized: bool
) -> None:
    space = spaces.Tuple((spaces.Discrete(99), spaces.Discrete(99)))

    def lanes() -> list[Takes]:
        return [Takes(space, 9), Takes(space, 9)]

    def vector(envs: list[Takes]) -> Any:
        return SyncVectorEnv(
            [lambda env=env: env for env in envs],
            autoreset_mode=AutoresetMode.NEXT_STEP,
        )

    local, served = lanes(), lanes()
    with contextlib.closing(vector(local)) as env:
        env.reset()
        env.step(actions)
    server = rlmesh.EnvServer(vector(served) if vectorized else served, "127.0.0.1:0")
    server.start()
    try:
        with contextlib.closing(rlmesh.numpy.RemoteVectorEnv(server.address)) as env:
            env.reset()
            env.step(actions)
    finally:
        server.shutdown()
    assert [env.taken for env in served] == [env.taken for env in local]


@pytest.mark.parametrize("framework", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("size", [2, 3])
def test_another_number_of_actions_is_refused_with_both_numbers(
    framework: str, size: int
) -> None:
    array = arrays(framework)
    box = spaces.Box(-1e3, 1e3, (2,), np.float32)
    answer = [array([0.0, 1.0]) for _ in range(size)]
    lanes = 5 - size
    with pytest.raises(Exception, match=rf"list of {size} items for {lanes} lanes"):
        taken(framework, "predict_batch", answer, lanes, box)


def test_a_model_with_a_spec_returns_a_vector_for_each_lane() -> None:
    act = adapt.Action(adapt.Actuator("x/act", dim=2))
    observation = adapt.StateTag("x/state")
    spec = adapt.ModelSpec(input={"state": adapt.State("x/state")}, output=act)
    tags = adapt.EnvTags(observation=observation, action=act)
    box = spaces.Box(-1e3, 1e3, (2,), np.float32)
    rows = [np.float32([10, 11]), np.float32([20, 21])]
    got = taken("numpy", "predict_batch", rows, 2, box, spec=spec, tags=tags)
    assert got == [[[10.0, 11.0]], [[20.0, 21.0]]]
    with pytest.raises(Exception, match="list of 3 items for 2 lanes"):
        taken("numpy", "predict_batch", [*rows, rows[0]], 2, box, spec=spec, tags=tags)
