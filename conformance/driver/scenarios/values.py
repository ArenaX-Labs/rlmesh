"""Scenarios of the values area: each kind of value crossing a served env both ways."""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import reference as ref
from ..scenario import Trial, scenario
from .common import episode, observation, reset_seed, script

INTEGERS = ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"]
FLOATS = ["float16", "float32", "float64"]
IMAGES = {
    "224": (224, 224),
    "480p": (480, 640),
    "720p": (720, 1280),
    "1080p": (1080, 1920),
}


def _round_trip(t: Trial, space: dict[str, Any], *, inspect: bool = False) -> None:
    t.step("serve")
    env_script = script(t, space, steps=2)
    episode(t, env_script, t.serve(env_script))
    if inspect:
        _inspect(t, space)


def _inspect(t: Trial, space: dict[str, Any], step: str = "inspect") -> None:
    t.step(step)
    seed = t.number() % 1000
    inside = t.call(
        "space.inspect",
        space=space,
        seed=seed,
        value=ref.encode(ref.generate(space, seed, 0)),
    )
    for field in ("kind", "dtype", "shape", "sample", "details"):
        t.record(field, inside[field])
    t.check("contains a generated value", inside["contains"], True)
    t.check("rebuilds from its spec", inside["spec_round_trip"], True)


@scenario("values.discrete", "discrete_crosses_both_ways", kind="journey")
def discrete_crosses_both_ways(t: Trial) -> None:
    """Discrete values with a negative start cross both ways."""
    _round_trip(t, {"discrete": {"n": 7, "start": -3}})


@scenario("values.multi_discrete", "multi_discrete_crosses_both_ways", kind="journey")
def multi_discrete_crosses_both_ways(t: Trial) -> None:
    """MultiDiscrete values cross both ways."""
    _round_trip(t, {"multi_discrete": {"nvec": [3, 5, 2, 9]}}, inspect=True)


@scenario("values.multi_binary", "multi_binary_crosses_both_ways", kind="journey")
def multi_binary_crosses_both_ways(t: Trial) -> None:
    """MultiBinary values cross both ways."""
    _round_trip(t, {"multi_binary": {"shape": [6]}}, inspect=True)


@scenario("values.box", "every_dtype_crosses_both_ways", kind="journey")
def every_dtype_crosses_both_ways(t: Trial) -> None:
    """A Box of every dtype crosses both ways, bounded and at full width."""
    for dtype in ["bool", *INTEGERS, *FLOATS]:
        t.step(dtype)
        if dtype == "bool":
            spaces = [{"box": {"dtype": "bool", "shape": [2, 3], "low": 0, "high": 1}}]
        else:
            low, high = (-100, 100) if dtype[0] != "u" else (3, 250)
            spaces = [
                {"box": {"dtype": dtype, "shape": [2, 3], "low": low, "high": high}},
                {"box": {"dtype": dtype, "shape": [5], "low": "-inf", "high": "inf"}},
            ]
        for space in spaces:
            _round_trip(t, space)


def _edges(dtype: str) -> list[Any]:
    if dtype in INTEGERS:
        info = np.iinfo(dtype)
        return [info.min, info.max, 0, -1 if info.min < 0 else 1, info.max - 1]
    if dtype == "float16":
        bits = np.array(
            [0x0001, 0x03FF, 0x0400, 0x7BFF, 0x8000, 0x3C01, 0x7C00, 0xFC00],
            dtype=np.uint16,
        )
        return list(bits.view(np.float16))
    info = np.finfo(dtype)
    return [
        info.max,
        -info.max,
        info.smallest_subnormal,
        -0.0,
        np.inf,
        -np.inf,
        float(np.nextafter(np.array(1.0, dtype=dtype), np.array(2.0, dtype=dtype))),
    ]


@scenario("values.box", "edge_values_arrive_intact")
def edge_values_arrive_intact(t: Trial) -> None:
    """The extremes of every dtype, the infinities, NaN, signed zero and subnormals arrive bit for bit."""
    for dtype in [*INTEGERS, *FLOATS]:
        t.step(dtype)
        edges = np.array(_edges(dtype), dtype=dtype)
        space = {
            "box": {"dtype": dtype, "shape": [len(edges)], "low": "-inf", "high": "inf"}
        }
        explicit = [ref.encode(edges), ref.encode(edges[::-1].copy())]
        env_script = script(t, space, steps=1, observations=explicit)
        served = t.serve(env_script)
        with t.client(served.address) as env:
            with t.driving("reset"):
                obs, _ = env.reset(seed=reset_seed(t))
            t.check(f"{dtype} edges", obs, edges)
            with t.driving("step"):
                obs, *_ = env.step(edges)
            t.check(f"{dtype} edges reversed", obs, edges[::-1].copy())
        t.check(
            f"{dtype} action digest",
            t.report(served)["lanes"][0]["actions"],
            [ref.digest(space, edges)],
        )


@scenario("values.text", "text_crosses_both_ways", kind="journey")
def text_crosses_both_ways(t: Trial) -> None:
    """Text values, multi-byte characters included, cross both ways."""
    _round_trip(
        t,
        {"text": {"min_length": 0, "max_length": 12, "charset": "aZ09 é日本😀"}},
        inspect=True,
    )


NESTED: dict[str, Any] = {
    "dict": {
        "pos": {"box": {"dtype": "float64", "shape": [2], "low": -5, "high": 5}},
        "inner": {
            "dict": {
                "count": {"discrete": {"n": 3, "start": 1}},
                "gain": {
                    "box": {"dtype": "int32", "shape": [2], "low": -50, "high": 50}
                },
            }
        },
        "image": {"box": {"dtype": "uint8", "shape": [2, 3, 3], "low": 0, "high": 255}},
    }
}


@scenario("values.dict", "nested_dict_crosses_both_ways", kind="journey")
def nested_dict_crosses_both_ways(t: Trial) -> None:
    """A Dict nesting a Dict and every leaf kind crosses both ways."""
    _round_trip(t, NESTED)


@scenario("values.tuple", "nested_tuple_crosses_both_ways", kind="journey")
def nested_tuple_crosses_both_ways(t: Trial) -> None:
    """A Tuple nesting a Tuple and a Dict crosses both ways."""
    inner = {
        "tuple": [
            {"discrete": {"n": 5, "start": 0}},
            {"multi_discrete": {"nvec": [2, 4]}},
        ]
    }
    _round_trip(
        t,
        {
            "tuple": [
                inner,
                NESTED,
                {"box": {"dtype": "int16", "shape": [3], "low": -9, "high": 9}},
            ]
        },
        inspect=True,
    )


@scenario("values.image", "image_ladder_crosses_intact", kind="journey")
def image_ladder_crosses_intact(t: Trial) -> None:
    """Camera images at 224, 480p, 720p and 1080p arrive byte for byte."""
    for name, (height, width) in IMAGES.items():
        t.step(name)
        space = {
            "box": {
                "dtype": "uint8",
                "shape": [height, width, 3],
                "low": 0,
                "high": 255,
            }
        }
        env_script = script(t, space, {"discrete": {"n": 2, "start": 0}}, steps=1)
        served = t.serve(env_script)
        with t.client(served.address) as env:
            with t.driving("reset"):
                obs, _ = env.reset(seed=reset_seed(t))
            t.check(f"{name} frame", obs, observation(env_script, 0))
            with t.driving("step"):
                obs, *_ = env.step(1)
            t.check(f"{name} frame", obs, observation(env_script, 1))


@scenario("values.free_form", "free_form_values_round_trip", kind="journey")
def free_form_values_round_trip(t: Trial) -> None:
    """Free-form values sent as reset options come back from the env unchanged, kind for kind."""
    options = {
        "int": -(1 << 60) + t.number() % 1000,
        "float": float(t.number() % 1000) / 3.0,
        "nan": float("nan"),
        "inf": float("inf"),
        "bool": True,
        "none": None,
        "text": "ü日",
        "bytes": bytes([0, 255, t.number() % 256]),
        "list": [1, "two", 3.5, None],
        "nested": {"a": {"b": [False, -0.0]}},
        "array": np.arange(6, dtype=np.int32).reshape(2, 3) * (t.number() % 7),
    }
    served = t.serve(script(t, {"discrete": {"n": 2, "start": 0}}))
    with t.client(served.address) as env:
        t.step("reset")
        with t.driving("reset"):
            env.reset(seed=reset_seed(t), options=options)
    t.step("report")
    got = ref.decode(t.report(served)["lanes"][0]["resets"][0]["options"])
    for key, want in options.items():
        t.check(f"option {key}", got.get(key), want)


@scenario("values.space_specs", "spaces_published_as_declared")
def spaces_published_as_declared(t: Trial) -> None:
    """The client reads back exactly the spaces the env declared."""
    for name, space in {
        "nested": NESTED,
        "discrete": {"discrete": {"n": 9, "start": -4}},
    }.items():
        t.step(name)
        served = t.serve(
            script(
                t, space, {"box": {"dtype": "int8", "shape": [2], "low": -3, "high": 3}}
            )
        )
        with t.client(served.address) as env, t.driving("spaces"):
            observation_space, action_space = env.observation_space, env.action_space
        t.record(f"{name} observation space", repr(observation_space))
        from rlmesh.spaces import from_gymnasium_space

        t.check(
            "observation space",
            from_gymnasium_space(observation_space) == ref.build_space(space),
            True,
        )
        t.check(
            "action space",
            from_gymnasium_space(action_space)
            == ref.build_space(
                {"box": {"dtype": "int8", "shape": [2], "low": -3, "high": 3}}
            ),
            True,
        )


INSPECTED: dict[str, dict[str, Any]] = {
    "discrete": {"discrete": {"n": 9, "start": -4}},
    "box float": {"box": {"dtype": "float32", "shape": [2, 2], "low": -1, "high": 1}},
    "box int": {"box": {"dtype": "int16", "shape": [3], "low": -7, "high": 7}},
    "dict": {"dict": {"x": {"discrete": {"n": 3, "start": 0}}}},
}


@scenario("values.space_specs", "spaces_inspect_alike")
def spaces_inspect_alike(t: Trial) -> None:
    """Each space reports its kind, dtype and shape, checks membership, samples by seed and rebuilds from its spec."""
    for name, space in INSPECTED.items():
        _inspect(t, space, name)
    t.step("outside")
    outside = t.call("space.inspect", space=INSPECTED["discrete"], seed=0, value=-5)
    t.check("contains a value below start", outside["contains"], False)
