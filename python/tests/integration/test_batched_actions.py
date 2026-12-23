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


PAIR = spaces.Tuple((spaces.Box(-1e3, 1e3, (2,), np.float32), spaces.Discrete(9)))


def parts(lanes: int) -> list[tuple[Any, int]]:
    return [(np.float32([lane * 10, lane * 10 + 1]), lane) for lane in range(lanes)]


CORNERS = [
    *[("predict_batch", lanes) for lanes in (1, 2, 3)],
    *[("predict", lanes) for lanes in (2, 3)],
]


@pytest.mark.parametrize(("corner", "lanes"), CORNERS)
def test_a_tuple_for_a_tuple_space_holds_its_batched_parts(
    corner: str, lanes: int
) -> None:
    left, right = zip(*parts(lanes), strict=True)
    wanted = [[plain(action)] for action in parts(lanes)]
    for answer in (
        (np.stack(left), np.array(right)),
        (list(left), list(right)),
        [np.stack(left), np.array(right)],
    ):
        assert taken("numpy", corner, answer, lanes, PAIR) == wanted


@pytest.mark.parametrize(
    ("corner", "lanes"), [("predict_batch", 1), ("predict_batch", 3), ("predict", 3)]
)
def test_a_list_of_tuples_for_a_tuple_space_is_the_lanes(
    corner: str, lanes: int
) -> None:
    wanted = [[plain(action)] for action in parts(lanes)]
    assert taken("numpy", corner, parts(lanes), lanes, PAIR) == wanted


@pytest.mark.parametrize("space", [PAIR, spaces.Dict({"both": PAIR})], ids=["", "in"])
@pytest.mark.parametrize("corner", ["predict_batch", "predict"])
def test_a_list_that_may_be_the_lanes_or_the_parts_is_refused(
    corner: str, space: Any
) -> None:
    answer = parts(2) if space is PAIR else {"both": parts(2)}
    with pytest.raises(Exception, match=r"can mean \d actions or the parts"):
        taken("numpy", corner, answer, 2, space)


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


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("length", [1, 2, 3])
def test_a_chunk_of_a_tuple_space_plays_its_actions(length: int, nested: bool) -> None:
    space: Any = spaces.Dict({"both": PAIR}) if nested else PAIR
    left, right = zip(*parts(length), strict=True)
    columns = (np.stack(left), np.array(right))
    wanted = [plain(action) for action in parts(length)]
    if nested:
        wanted = [{"both": action} for action in wanted]
    zipped = tuple(zip(*parts(length), strict=True))
    for answer in (columns, zipped, parts(length)):
        given = {"both": answer} if nested else answer
        for replan_every in {1, length}:
            if isinstance(answer, list) and length == replan_every == 2:
                with pytest.raises(Exception, match=r"can mean 2 actions or the parts"):
                    played(given, space, length, replan_every)
            else:
                again = [wanted[tick % replan_every] for tick in range(length)]
                assert played(given, space, length, replan_every) == again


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


@pytest.mark.parametrize("lanes", [1, 2, 3])
def test_a_dict_space_takes_a_list_for_each_key_or_a_dict_for_each_lane(
    lanes: int,
) -> None:
    space = spaces.Dict({"arm": PAIR[0], "both": PAIR})
    rows = [{"arm": arm, "both": (arm, grip)} for arm, grip in parts(lanes)]
    arms, grips = zip(*parts(lanes), strict=True)
    wanted = [[plain(row)] for row in rows]
    columns = {"arm": list(arms), "both": (np.stack(arms), np.array(grips))}
    for answer in (rows, columns):
        assert taken("numpy", "predict_batch", answer, lanes, space) == wanted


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


@pytest.mark.parametrize("corner", ["predict_batch", "predict"])
def test_the_parts_of_a_tuple_of_tuples_are_tuples_of_arrays(corner: str) -> None:
    number = spaces.Discrete(99)
    space = spaces.Tuple(
        [spaces.Tuple([number, number]), spaces.Tuple([number, number])]
    )
    answer = tuple(
        tuple(np.array([part, 10 + part]) for part in pair) for pair in ((1, 2), (3, 4))
    )
    got = taken("numpy", corner, answer, 2, space)
    assert got == [[((1, 2), (3, 4))], [((11, 12), (13, 14))]]


@pytest.mark.parametrize("replan_every", [1, 2])
@pytest.mark.parametrize("lanes", [1, 2, 3])
def test_a_chunk_of_parts_for_each_lane(lanes: int, replan_every: int) -> None:
    space = spaces.Tuple(
        [spaces.Discrete(999), spaces.Box(0, 999, (2,), np.float32), PAIR]
    )
    chunks = [
        [
            (
                lane * 100 + tick,
                np.float32([lane, tick]),
                (np.float32([tick, lane]), tick),
            )
            for tick in range(2)
        ]
        for lane in range(lanes)
    ]

    def columns(rows: Any, of: Any) -> Any:
        if isinstance(of, spaces.Tuple):
            return tuple(map(columns, zip(*rows, strict=True), of.spaces))
        return np.stack(rows)

    batched = [columns(chunk, space) for chunk in chunks]
    played = [
        [plain(chunk[tick % replan_every]) for tick in range(2)] for chunk in chunks
    ]
    if lanes == 3:
        with pytest.raises(Exception, match=r"can mean 3 actions or the parts"):
            taken("numpy", "predict_chunk_batch", batched, lanes, space, steps=2)
        return
    got = taken(
        "numpy",
        "predict_chunk_batch",
        batched,
        lanes,
        space,
        replan_every=replan_every,
        steps=2,
    )
    assert got == played


def test_a_list_of_lists_is_refused_also_where_one_action_is_asked_for() -> None:
    space = spaces.Tuple((spaces.Discrete(99), spaces.Discrete(99)))
    for replan_every in (1, 2):
        with pytest.raises(Exception, match=r"can mean 2 actions or the parts"):
            played([[10, 20], [11, 21]], space, 2, replan_every)


@pytest.mark.parametrize("corner", ["predict_batch", "predict"])
@pytest.mark.parametrize("lanes", [2, 3])
def test_rows_that_zip_turns_into_parts(corner: str, lanes: int) -> None:
    space = spaces.Tuple((spaces.Discrete(99), spaces.Discrete(99)))
    rows = [(10 * lane, 10 * lane + 1) for lane in range(1, lanes + 1)]
    got = taken("numpy", corner, tuple(zip(*rows, strict=True)), lanes, space)
    assert got == [[row] for row in rows]


@pytest.mark.parametrize("corner", ["predict_batch", "predict"])
def test_a_list_for_a_tuple_in_a_tuple_with_as_many_parts_as_lanes(corner: str) -> None:
    space = spaces.Tuple([spaces.Tuple([spaces.Discrete(99)] * 3), spaces.Discrete(99)])
    rows = [((lane, 10 + lane, 20 + lane), 30 + lane) for lane in range(3)]
    assert taken("numpy", corner, rows, 3, space) == [[row] for row in rows]


def test_a_chunk_for_a_tuple_in_a_tuple_with_as_many_parts_as_actions() -> None:
    space = spaces.Tuple([spaces.Tuple([spaces.Discrete(99)] * 3), spaces.Discrete(99)])
    rows = [((tick, 10 + tick, 20 + tick), 30 + tick) for tick in range(3)]
    assert played(rows, space, 3, 3) == rows
