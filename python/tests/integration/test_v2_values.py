from __future__ import annotations

import array
import json
import subprocess
import sys
import textwrap
import threading
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import rlmesh
import rlmesh.jax
import rlmesh.numpy
import rlmesh.torch
import torch
from live_support import WAIT, wait_until
from rlmesh import Tensor, parts
from rlmesh.adapters import ACTION_JOINT_POS, Actuator
from rlmesh.parts import Command, Safe
from robots import driving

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
ARM = Actuator(ACTION_JOINT_POS, dim=2, labels=["a", "b"], unit=1)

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

    import rlmesh
    from rlmesh import parts


    def described(value):
        return [type(value).__name__, value.dtype, memoryview(value).tolist()]


    with rlmesh.Host() as host:
        robot = rlmesh.Robot("bot", session=host)
        arm = robot.add(
            "arm",
            parts.Joints(
                names=["a", "b"],
                hz=200,
                command=parts.Command.POSITION,
                safe=parts.Safe.HOLD,
            ),
        )
        count = robot.add(
            "count",
            parts.Custom(kind="x/count", hz=200, fields={"n": parts.array("int32", 2)}),
        )
        robot.connect()
        robot.arm()
        q = rlmesh.Tensor(struct.pack("2f", 0.5, -0.25), [2], "float32")
        commands, observed = [], []
        stop = threading.Event()

        def loop():
            rate = rlmesh.Rate(200)
            while not stop.is_set():
                arm.publish(q)
                count.publish([3, 4])
                target = arm.due()
                if target is not None and not commands:
                    commands.append((target, arm.tick.value))
                rate.sleep()

        class Commanded(Exception):
            pass

        def predict(obs):
            if commands:
                raise Commanded
            observed.append(obs)
            return rlmesh.Tensor(struct.pack("2f", 0.125, 0.75), [2], "float32")

        thread = threading.Thread(target=loop)
        thread.start()
        model = rlmesh.Model(predict, spec=rlmesh.NO_ADAPTER)
        try:
            model.run(robot.address, clock=rlmesh.Clock.wall(tick_hz=20))
        except Commanded:
            pass
        finally:
            stop.set()
            thread.join()
        robot.close()

    print(
        json.dumps(
            {
                "loaded": sorted(
                    m
                    for m in sys.modules
                    if m.partition(".")[0] in ("numpy", "torch", "jax", "jaxlib")
                ),
                "q": described(observed[-1]["arm"]),
                "n": described(observed[-1]["count"]),
                "command": described(commands[0][0]),
                "tick": commands[0][1] is commands[0][0],
            }
        )
    )
    """
)


def test_a_robot_is_driven_without_an_array_library() -> None:
    result = subprocess.run(
        [sys.executable, "-c", NO_ARRAY_LIBRARY],
        capture_output=True,
        text=True,
        timeout=WAIT * 2,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == {
        "loaded": [],
        "q": ["Tensor", "float32", [0.5, -0.25]],
        "n": ["Tensor", "int32", [3, 4]],
        "command": ["Tensor", "float32", [0.125, 0.75]],
        "tick": True,
    }


@dataclass(frozen=True)
class Backend:
    robot: type[rlmesh.Robot[Any]]
    array_type: type
    make: Callable[[Any, str], Any]
    listed: Callable[[Any], list[Any]]


def _torch(value: Any, dtype: str) -> Any:
    tensor = torch.tensor(value, dtype=getattr(torch, dtype))
    return tensor.requires_grad_() if tensor.is_floating_point() else tensor


BACKENDS = {
    "numpy": Backend(
        rlmesh.numpy.Robot,
        np.ndarray,
        lambda v, d: np.asarray(v, np.dtype(d).newbyteorder(">")),
        lambda a: a.tolist(),
    ),
    "torch": Backend(
        rlmesh.torch.Robot, torch.Tensor, _torch, lambda a: a.detach().tolist()
    ),
    "jax": Backend(
        rlmesh.jax.Robot,
        cast("type", jax.Array),
        lambda v, d: jnp.asarray(v, d),
        lambda a: np.asarray(a).tolist(),
    ),
}


@pytest.mark.parametrize("name", list(BACKENDS))
def test_a_backend_hands_out_and_takes_its_own_arrays(name: str) -> None:
    backend = BACKENDS[name]
    count_part = parts.Custom(
        kind="x/count", hz=200, fields={"n": parts.array("int32")}
    )
    ticks: list[tuple[Any, Any]] = []
    stop = threading.Event()
    with rlmesh.Host() as host:
        robot = backend.robot("bot", session=host)
        arm = robot.add("arm", JOINTS)
        count = robot.add("count", count_part)

        def loop() -> None:
            q = backend.make([0.5, -0.25], "float32")
            n = backend.make(7, "int32")
            rate = rlmesh.Rate(200)
            while not stop.is_set():
                arm.publish(q)
                count.publish(n)
                target = arm.due()
                if target is not None:
                    ticks.append((target, arm.tick))
                rate.sleep()

        with robot.connect(), Seen(robot.address) as seen:
            robot.arm()
            thread = threading.Thread(target=loop, daemon=True)
            thread.start()
            with driving(robot.address, [0.125, 0.75], ARM):
                wait_until("a command at the robot", lambda: bool(ticks))
                wait_until("both samples", lambda: bool(seen.observations))
            stop.set()
            thread.join(WAIT)

    observed = seen.observations[-1]
    assert np.asarray(observed["arm"]).tolist() == [0.5, -0.25]
    assert np.asarray(observed["count"]).tolist() == 7
    command, tick = ticks[-1]
    assert isinstance(command, backend.array_type)
    assert backend.listed(command) == [0.125, 0.75]
    assert tick.value is command
    if name == "numpy":
        assert not command.flags.writeable and not command.flags.owndata
        assert isinstance(command.base.obj, Tensor)


class Seen:
    """What the robot at ``address`` publishes, as a shadow run's model reads it."""

    def __init__(self, address: str) -> None:
        self.observations: list[Any] = []
        self._ended = threading.Event()
        self._pool = ThreadPoolExecutor(1)
        self._run = self._pool.submit(self._watch, address)

    def _watch(self, address: str) -> None:
        ended, observations = self._ended, self.observations

        class Until(rlmesh.RunHooks):
            def on_step(self, event: rlmesh.StepEvent) -> None:
                if ended.is_set():
                    raise rlmesh.StopRun

        def predict(observation: Any) -> Any:
            observations.append(observation)
            return np.zeros(2, np.float32)

        with closing(rlmesh.numpy.Model(predict, spec=rlmesh.NO_ADAPTER)) as model:
            model.run(
                address,
                clock=rlmesh.Clock.wall(tick_hz=50),
                mode="shadow",
                duration=120,
                hooks=Until(),
            )

    def __enter__(self) -> Seen:
        return self

    def __exit__(self, *_: object) -> None:
        self._ended.set()
        self._run.cancel()
        self._pool.shutdown()
        if not self._run.cancelled():
            self._run.result(WAIT)


@dataclass(frozen=True)
class Loopback:
    """A robot that keeps publishing ``samples``, and what a model reads of them."""

    parts: dict[str, Any]
    samples: dict[str, Any]
    seen: Seen


BLANK = {
    "all": {dtype: np.zeros(8, dtype) for dtype in DTYPES},
    "values": {"v": np.full(6, -1.0), "n": np.int32(-1)},
}


@pytest.fixture(scope="module")
def loopback() -> Iterator[Loopback]:
    samples = {**BLANK, "task": "look", "arm": np.zeros(2)}
    stop = threading.Event()
    with rlmesh.Host() as host, ThreadPoolExecutor(1) as pool:
        robot = rlmesh.Robot("bot", session=host)
        added = {
            "all": robot.add("all", ALL),
            "values": robot.add("values", VALUES),
            "task": robot.add("task", parts.Text()),
            "arm": robot.add("arm", JOINTS),
        }

        def publish() -> None:
            while not stop.wait(0.01):
                for path, sample in samples.items():
                    added[path].publish(sample)

        with robot.connect():
            publishing = pool.submit(publish)
            try:
                with Seen(robot.address) as seen:
                    yield Loopback(added, samples, seen)
            finally:
                stop.set()
                publishing.result(WAIT)


def _bytes(value: Any) -> dict[str, bytes]:
    return {name: np.asarray(field).tobytes() for name, field in value.items()}


def _observe(loopback: Loopback, path: str, sample: Mapping[str, Any]) -> Any:
    """``sample`` of part ``path`` as a model reads it, after it read the part's blank."""
    observations, blank = loopback.seen.observations, _bytes(BLANK[path])

    def reads_blank() -> bool:
        return bool(observations) and _bytes(observations[-1][path]) == blank

    loopback.samples[path] = BLANK[path]
    wait_until(f"the blank {path}", reads_blank)
    loopback.samples[path] = sample
    wait_until(f"the sample of {path}", lambda: not reads_blank())
    got = observations[-1][path]
    loopback.samples[path] = BLANK[path]
    return got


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
    floats = [0.1, -2.5, 1 + 2**-11 + 2**-25, 65504.0, 1e-7, -0.0, 1 / 3, 3.0]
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
    with np.errstate(all="ignore"):
        cast = {target: value.astype(target) for target in allowed}
    # A model run ends on a reading that is not finite, as a large integer is in float16.
    expected = {t: v for t, v in cast.items() if np.isfinite(v).all()}
    got = _observe(loopback, "all", {**zeros, **dict.fromkeys(expected, value)})
    for target, wanted in expected.items():
        assert np.asarray(got[target]).tobytes() == wanted.tobytes(), target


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
    got = _observe(loopback, "values", {"v": value, "n": 7})
    assert np.asarray(got["v"]).tolist() == expected
    assert np.asarray(got["n"]).tolist() == 7


@pytest.mark.parametrize(
    ("n", "expected"),
    [(np.int16(-3), -3), (np.array(9), 9), ([4], 4), (True, 1), (np.uint32(5), 5)],
)
def test_publish_takes_a_scalar_of_numbers(
    loopback: Loopback, n: object, expected: int
) -> None:
    got = _observe(loopback, "values", {"v": SIX, "n": n})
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
