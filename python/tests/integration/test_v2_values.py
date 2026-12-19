from __future__ import annotations

import array
import json
import subprocess
import sys
import textwrap
import threading
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from live_support import WAIT, wait_until
from rlmesh import Tensor
from rlmesh import realtime as neutral
from rlmesh.jax import realtime as jax_realtime
from rlmesh.numpy import realtime as numpy_realtime
from rlmesh.realtime import Command, Safe, actions, inputs, parts
from rlmesh.torch import realtime as torch_realtime

DTYPES = (
    "bool",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "int8",
    "int16",
    "int32",
    "int64",
    "float16",
    "float32",
    "float64",
)
ALL = parts.Custom(
    kind="x/all", hz=100, fields={dtype: parts.array(dtype, 8) for dtype in DTYPES}
)
VALUES = parts.Custom(
    kind="x/values",
    hz=100,
    fields={"v": parts.array("float64", 6), "n": parts.array("int32")},
)
JOINTS = parts.Joints(
    names=["a", "b"], hz=200, command=Command.POSITION, safe=Safe.HOLD
)
ARM = actions.joints("arm", command=Command.POSITION, hz=100, chunk=2)

NO_ARRAY_LIBRARY = textwrap.dedent(
    """
    import json
    import struct
    import sys
    import threading


    class Blocked:
        def find_spec(self, name, path=None, target=None):
            if name.partition(".")[0] in ("numpy", "torch", "jax", "jaxlib"):
                raise ImportError(f"{name} is blocked")
            return None


    sys.meta_path.insert(0, Blocked())

    from rlmesh import Tensor, realtime
    from rlmesh.realtime import Command, Safe, actions, inputs, parts

    COUNT = parts.Custom(kind="x/count", hz=200, fields={"n": parts.array("int32", 2)})


    def described(value):
        return [type(value).__name__, value.dtype, memoryview(value).tolist()]


    with realtime.Host() as host:
        robot = realtime.Robot("bot", session=host)
        arm = robot.add(
            "arm",
            parts.Joints(
                names=["a", "b"], hz=200, command=Command.POSITION, safe=Safe.HOLD
            ),
        )
        count = robot.add("count", COUNT)
        robot.connect()
        robot.arm()
        q = Tensor(struct.pack("2f", 0.5, -0.25), [2], "float32")
        commands, observed, steps = [], [], []
        stop = threading.Event()
        controller = realtime.Controller(
            hz=20,
            inputs={"q": inputs.joints("arm"), "n": inputs.of(COUNT, at="bot:count")},
            actions={
                "arm": actions.joints("arm", command=Command.POSITION, hz=100, chunk=2)
            },
            session=host,
            name="lists",
        )

        def loop():
            rate = realtime.Rate(200)
            while not stop.is_set():
                arm.publish(q)
                count.publish([3, 4])
                target = arm.due()
                if target is not None and not commands:
                    commands.append(target)
                    controller.stop()
                rate.sleep()

        def predict(obs):
            observed.append((obs["q"], obs["n"]))
            return {"arm": [[0.125, 0.75], [0.125, 0.75]]}

        thread = threading.Thread(target=loop)
        with controller:
            controller.bind("bot")
            thread.start()
            controller.run(predict, on_step=steps.append, duration=30.0)
        stop.set()
        thread.join()
        robot.close()

    q, n = observed[-1]
    print(
        json.dumps(
            {
                "loaded": sorted(
                    m
                    for m in sys.modules
                    if m.partition(".")[0] in ("numpy", "torch", "jax", "jaxlib")
                ),
                "q": described(q),
                "n": described(n),
                "command": described(commands[0]),
                "tick": type(arm.tick.value).__name__,
                "step": described(steps[0].actions["arm"]["pos"]),
            }
        )
    )
    """
)


def test_realtime_runs_a_loop_without_an_array_library() -> None:
    result = subprocess.run(
        [sys.executable, "-c", NO_ARRAY_LIBRARY],
        capture_output=True,
        text=True,
        timeout=WAIT * 2,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    seen = json.loads(result.stdout.strip().splitlines()[-1])
    assert seen == {
        "loaded": [],
        "q": ["Tensor", "float32", [0.5, -0.25]],
        "n": ["Tensor", "int32", [3, 4]],
        "command": ["Tensor", "float32", [0.125, 0.75]],
        "tick": "Tensor",
        "step": ["Tensor", "float32", [[0.125, 0.75], [0.125, 0.75]]],
    }


def test_a_backend_imports_its_realtime_only_when_asked() -> None:
    code = (
        "import sys, rlmesh.numpy, rlmesh.torch, rlmesh.jax\n"
        "print(sorted(m for m in sys.modules if 'realtime' in m))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


@dataclass(frozen=True)
class Backend:
    module: Any
    array_type: type
    make: Callable[[Any, str], Any]
    listed: Callable[[Any], list[Any]]


def _torch(value: Any, dtype: str) -> Any:
    tensor = torch.tensor(value, dtype=getattr(torch, dtype))
    return tensor.requires_grad_() if tensor.is_floating_point() else tensor


BACKENDS = {
    "numpy": Backend(
        numpy_realtime,
        np.ndarray,
        lambda v, d: np.asarray(v, np.dtype(d).newbyteorder(">")),
        lambda a: a.tolist(),
    ),
    "torch": Backend(
        torch_realtime, torch.Tensor, _torch, lambda a: a.detach().tolist()
    ),
    "jax": Backend(
        jax_realtime,
        cast("type", jax.Array),
        lambda v, d: jnp.asarray(v, d),
        lambda a: np.asarray(a).tolist(),
    ),
}


@pytest.mark.parametrize("name", list(BACKENDS))
def test_a_backend_hands_out_and_takes_its_own_arrays(name: str) -> None:
    backend = BACKENDS[name]
    realtime = backend.module
    count_part = parts.Custom(
        kind="x/count", hz=200, fields={"n": parts.array("int32")}
    )
    with realtime.Host() as host:
        robot = realtime.Robot("bot", session=host)
        arm = robot.add("arm", JOINTS)
        count = robot.add("count", count_part)
        robot.connect()
        robot.arm()
        commands: list[Any] = []
        ticks: list[Any] = []
        observed: list[Any] = []
        steps: list[Any] = []
        stop = threading.Event()

        def loop() -> None:
            q = backend.make([0.5, -0.25], "float32")
            n = backend.make(7, "int32")
            rate = realtime.Rate(200)
            while not stop.is_set():
                arm.publish(q)
                count.publish(n)
                target = arm.due()
                if target is not None:
                    commands.append(target)
                    ticks.append(arm.tick)
                rate.sleep()

        def predict(obs: Any, controller: Any) -> dict[str, Any]:
            observed.append((obs["q"], obs["n"], controller))
            return {"arm": backend.make([[0.125, 0.75], [0.125, 0.75]], "float32")}

        thread = threading.Thread(target=loop, daemon=True)
        with realtime.Controller(
            hz=20,
            inputs={
                "q": inputs.joints("arm"),
                "n": inputs.of(count_part, at="bot:count"),
            },
            actions={"arm": ARM},
            session=host,
            name="model",
        ) as controller:
            controller.bind("bot")
            thread.start()
            running = threading.Thread(
                target=lambda: controller.run(
                    predict, on_step=steps.append, duration=WAIT
                ),
                daemon=True,
            )
            running.start()
            wait_until("a command at the robot", lambda: bool(commands))
            controller.stop()
            running.join(WAIT)
        stop.set()
        thread.join(WAIT)
        robot.close()

    q, n, seen_by = observed[-1]
    assert isinstance(seen_by, realtime.Controller)
    assert isinstance(q, backend.array_type) and isinstance(n, backend.array_type)
    assert backend.listed(q) == [0.5, -0.25]
    assert backend.listed(n) == 7
    command = commands[-1]
    assert isinstance(command, backend.array_type)
    assert backend.listed(command) == [0.125, 0.75]
    assert ticks[-1].value is command
    assert isinstance(steps[0], realtime.Step)
    sent = steps[0].actions["arm"]["pos"]
    assert isinstance(sent, backend.array_type)
    assert backend.listed(sent) == [[0.125, 0.75], [0.125, 0.75]]
    if name == "numpy":
        for value in (q, command, sent):
            assert not value.flags.writeable and not value.flags.owndata
            assert isinstance(value.base.obj, Tensor)


@dataclass(frozen=True)
class Loopback:
    parts: dict[str, Any]
    viewers: dict[str, Any]
    sender: Any


@pytest.fixture(scope="module")
def loopback() -> Iterator[Loopback]:
    with neutral.Host() as host:
        robot = neutral.Robot("bot", session=host)
        added = {
            "all": robot.add("all", ALL),
            "values": robot.add("values", VALUES),
            "task": robot.add("task", parts.Text()),
            "arm": robot.add("arm", JOINTS),
        }
        robot.connect()
        with (
            neutral.Controller(
                hz=10,
                inputs={"all": inputs.of(ALL, at="bot:all")},
                session=host,
                name="all",
            ) as all_viewer,
            neutral.Controller(
                hz=10,
                inputs={"values": inputs.of(VALUES, at="bot:values")},
                session=host,
                name="values",
            ) as values_viewer,
            neutral.Controller(
                hz=10, actions={"arm": ARM}, session=host, name="sender"
            ) as sender,
        ):
            viewers = {"all": all_viewer, "values": values_viewer}
            for controller in (*viewers.values(), sender):
                controller.bind("bot")
            yield Loopback(added, viewers, sender)
        robot.close()


def _observe(loopback: Loopback, entry: str, publish: Callable[[], int | None]) -> Any:
    """``entry`` as its viewer reads it once a sample ``publish`` sends arrives."""
    viewer = loopback.viewers[entry]
    first: list[int] = []
    seen: list[Any] = []

    def arrived() -> bool:
        seq = publish()
        if not first and seq is not None:
            first.append(seq)
        if not first:
            return False
        try:
            obs = viewer.observe()
        except neutral.StartSkipped:
            return False
        seqs = obs.meta.seqs[entry]
        if seqs is None or seqs[1] < first[0]:
            return False
        seen.append(obs[entry])
        return True

    wait_until(f"the viewer reading {entry}", arrived)
    return seen[-1]


def _source(dtype: str) -> Any:
    kind = np.dtype(dtype).kind
    if kind == "b":
        return np.array([True, False, True, True, False, False, True, False])
    if kind in "iu":
        info = np.iinfo(dtype)
        top, bottom = int(info.max), int(info.min)
        return np.array(
            [
                bottom,
                top,
                0,
                1,
                top // 2,
                top // 2 + 1,
                min(300, top),
                max(-300, bottom),
            ],
            dtype,
        )
    floats = [0.1, -2.5, 1 + 2**-11 + 2**-25, 65520.0, 1e300, -0.0, np.nan, -np.inf]
    with np.errstate(over="ignore"):
        return np.array(floats).astype(dtype)


@pytest.mark.parametrize("source", DTYPES)
def test_publish_casts_as_numpy_casts_same_kind(
    loopback: Loopback, source: str
) -> None:
    part = loopback.parts["all"]
    value = _source(source)
    zeros = {dtype: np.zeros(8, dtype) for dtype in DTYPES}
    allowed = [t for t in DTYPES if np.can_cast(source, t, casting="same_kind")]
    for target in DTYPES:
        if target not in allowed:
            with pytest.raises(TypeError) as refused:
                part.publish({**zeros, target: value})
            assert (
                str(refused.value)
                == f"all.{target}: cannot publish {source} as {target}"
            )
    sample = {**zeros, **dict.fromkeys(allowed, value)}
    got = _observe(loopback, "all", lambda: part.publish(sample))
    for target in allowed:
        with np.errstate(all="ignore"):
            expected = value.astype(target)
        assert np.asarray(got[target]).tobytes() == expected.tobytes(), target


SIX = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (Tensor(np.arange(6, dtype=np.float32).tobytes(), [6], "float32"), SIX),
        (np.arange(6, dtype=np.int16), SIX),
        (np.arange(6, dtype=np.uint64), SIX),
        (np.arange(0.0, 6.0, 0.5)[::2], SIX),
        (np.arange(6.0).reshape(3, 2).T, [0.0, 2.0, 4.0, 1.0, 3.0, 5.0]),
        (array.array("i", range(6)), SIX),
        (memoryview(array.array("d", SIX)), SIX),
        (bytes(range(6)), SIX),
        (bytearray(range(6)), SIX),
        (torch.arange(6, dtype=torch.float32), SIX),
        (jnp.arange(6, dtype=jnp.float32), SIX),
        ([[0, 1, 2], [3, 4, 5]], SIX),
        (((0.0, 1.0, 2.0), (3.0, 4.0, 5.0)), SIX),
        ([np.float32(0), np.int64(1), np.uint8(2), 3, 4.0, np.float64(5)], SIX),
        ([False, True, False, True, True, False], [0.0, 1.0, 0.0, 1.0, 1.0, 0.0]),
    ],
    ids=[
        "tensor",
        "int16",
        "uint64",
        "strided",
        "transposed",
        "array",
        "memoryview",
        "bytes",
        "bytearray",
        "torch",
        "jax",
        "lists",
        "tuples",
        "scalars",
        "bools",
    ],
)
def test_publish_takes_any_array_of_numbers(
    loopback: Loopback, value: object, expected: list[float]
) -> None:
    part = loopback.parts["values"]
    got = _observe(loopback, "values", lambda: part.publish(v=value, n=7))
    assert np.asarray(got["v"]).tolist() == expected
    assert np.asarray(got["n"]).tolist() == 7


@pytest.mark.parametrize(
    ("n", "expected"),
    [(np.int16(-3), -3), (np.array(9), 9), ([4], 4), (True, 1), (np.uint32(5), 5)],
)
def test_publish_takes_a_scalar_of_numbers(
    loopback: Loopback, n: object, expected: int
) -> None:
    part = loopback.parts["values"]
    got = _observe(loopback, "values", lambda: part.publish(v=SIX, n=n))
    assert np.asarray(got["n"]).tolist() == expected


@pytest.mark.parametrize(
    ("fields", "error", "message"),
    [
        (
            {"v": [[1, 2], [3]]},
            ValueError,
            "values.v: a ragged nested sequence is not an array",
        ),
        ({"v": "abcdef"}, TypeError, "values.v: expected an array, got str"),
        (
            {"v": [0, None, 2, 3, 4, 5]},
            TypeError,
            "values.v: expected an array, got NoneType",
        ),
        ({"v": {"x": 1}}, TypeError, "values.v: expected an array, got dict"),
        (
            {"v": np.array(list("abcdef"))},
            TypeError,
            "values.v: cannot publish <U1 as float64",
        ),
        (
            {"v": np.zeros(6, ">f8")},
            TypeError,
            "values.v: cannot publish >f8 as float64",
        ),
        (
            {"v": np.zeros(5)},
            ValueError,
            "values.v: (5,) has 5 elements, the part declares [6]",
        ),
        (
            {"v": np.zeros((2, 2))},
            ValueError,
            "values.v: (2, 2) has 4 elements, the part declares [6]",
        ),
        ({"n": 1.5}, TypeError, "values.n: cannot publish float64 as int32"),
        (
            {"n": np.zeros(1, np.complex64)},
            TypeError,
            "values.n: cannot publish complex64 as int32",
        ),
        (
            {"n": 2**70},
            ValueError,
            "values.n: 1180591620717411303424 does not fit int64",
        ),
        (
            {"v": torch.zeros(6, requires_grad=True)},
            (BufferError, RuntimeError),
            "values.v: Can't export tensors that require gradient, use tensor.detach()",
        ),
    ],
    ids=[
        "ragged",
        "str",
        "none",
        "dict",
        "text-array",
        "byte-swapped",
        "count",
        "shape",
        "float-to-int",
        "complex",
        "too-big",
        "requires-grad",
    ],
)
def test_publish_refuses_what_is_not_an_array_of_the_field(
    loopback: Loopback,
    fields: Mapping[str, object],
    error: type[Exception] | tuple[type[Exception], ...],
    message: str,
) -> None:
    with pytest.raises(error) as refused:
        loopback.parts["values"].publish(**{"v": SIX, "n": 0, **fields})
    assert str(refused.value) == message


def test_publish_refuses_a_text_part_anything_but_a_str(loopback: Loopback) -> None:
    with pytest.raises(TypeError) as refused:
        loopback.parts["task"].publish(3)
    assert str(refused.value) == "task is text: publish a str"


@pytest.mark.parametrize(
    ("chunk", "error", "message"),
    [
        (
            np.array([["a", "b"], ["c", "d"]]),
            TypeError,
            "arm: <U1 is not a numeric array",
        ),
        ("ab", TypeError, "arm: expected an array, got str"),
        ({"pos": [[1.0, None]]}, TypeError, "arm.pos: expected an array, got NoneType"),
        (
            [[1.0, 2.0], [3.0]],
            ValueError,
            "arm: a ragged nested sequence is not an array",
        ),
    ],
    ids=["text", "str", "none", "ragged"],
)
def test_send_refuses_what_is_not_a_numeric_array(
    loopback: Loopback, chunk: object, error: type[Exception], message: str
) -> None:
    sender = loopback.sender
    with pytest.raises(error) as refused:
        sender.send({"arm": chunk}, sender.observe())
    assert str(refused.value) == message
