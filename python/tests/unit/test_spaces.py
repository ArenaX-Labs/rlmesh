from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import gymnasium
import numpy as np
import pytest

if TYPE_CHECKING:
    NumpyArray = np.ndarray[Any, Any]


def test_space_spec_debug_shape_is_private() -> None:
    from rlmesh import spaces

    space = spaces.Discrete(3, start=1)
    spec = space.spec

    assert spec.kind == "discrete"
    assert spec.shape == []
    assert spec.dtype == "int64"
    assert space.n == 3
    assert space.start == 1

    assert not hasattr(spec, "details")
    assert not hasattr(spec, "to_dict")
    assert not hasattr(space, "details")
    assert not hasattr(space, "to_dict")

    details = cast(dict[str, object], spec._details())
    assert details["n"] == 3
    assert spec._to_dict()["kind"] == "discrete"
    assert repr(space) == "Discrete(3, start=1)"


def test_space_family_uses_typed_wrapper_properties() -> None:
    from rlmesh import spaces

    box = spaces.Box(-1.0, 1.0, shape=[2], dtype="float32")
    multi_binary = spaces.MultiBinary([2, 3])
    multi_discrete = spaces.MultiDiscrete([2, 3], dtype="int64")
    text = spaces.Text(8, min_length=1)
    tuple_space = spaces.Tuple([box, spaces.Discrete(2)])

    assert box.kind == "box"
    assert box.shape == [2]
    assert box.dtype == "float32"
    assert box.low == -1.0
    assert box.high == 1.0

    assert multi_binary.kind == "multi_binary"
    assert multi_binary.shape == [2, 3]
    assert multi_binary.dims == [2, 3]

    assert multi_discrete.kind == "multi_discrete"
    assert multi_discrete.nvec == [2, 3]

    assert text.kind == "text"
    assert text.min_length == 1
    assert text.max_length == 8
    assert isinstance(text.charset, str)

    assert tuple_space.kind == "tuple"
    assert len(tuple_space.spaces) == 2

    source = spaces.Dict(
        {
            "obs": box,
            "action": spaces.Discrete(2),
        }
    )
    roundtripped = spaces.space_from_spec(source.spec)

    assert isinstance(roundtripped, spaces.Dict)
    assert set(roundtripped.spaces) == {"action", "obs"}
    assert isinstance(roundtripped.spaces["obs"], spaces.Box)
    assert roundtripped.spaces["obs"].shape == [2]
    assert roundtripped == source


def test_native_tensor_like_samples_use_canonical_tensor_values() -> None:
    from rlmesh import Tensor, spaces

    space = spaces.Box(-1.0, 1.0, shape=[2], dtype="float32")

    sample = space.sample()

    assert isinstance(sample, Tensor)
    assert sample.shape == [2]
    assert sample.dtype == "float32"
    assert space.contains(sample)


def test_native_tensor_supports_numpy_array_protocol_zero_copy() -> None:
    from rlmesh import spaces

    sample = spaces.Box(-1.0, 1.0, shape=[2, 3], dtype="float32").sample()

    array = np.asarray(sample)
    assert isinstance(array, np.ndarray)
    assert array.shape == (2, 3)
    assert array.dtype == np.dtype("float32")
    assert array.base is not None
    assert np.asarray(sample, dtype=np.float64).dtype == np.dtype("float64")
    assert np.array(sample, copy=True).flags.writeable


def test_numpy_space_from_spec_samples_and_contains_numpy_values() -> None:
    from rlmesh import numpy as rlmesh_numpy
    from rlmesh import spaces

    space = rlmesh_numpy.space_from_spec(
        spaces.Box(-1.0, 1.0, shape=[2], dtype="float32").spec
    )

    sample = space.sample()

    assert isinstance(sample, np.ndarray)
    sample_array = cast("NumpyArray", sample)
    assert sample_array.shape == (2,)
    assert sample_array.dtype == np.dtype("float32")
    assert space.contains(sample_array)
    assert space.contains(np.asarray([0.25, -0.25], dtype=np.float32))


def test_text_default_is_unrestricted_and_explicit_charset_is_restrictive() -> None:
    from rlmesh import spaces

    text = spaces.Text(32)

    assert text.charset == ""
    assert text.contains("pick up the object!")
    assert text.contains(text.sample())

    finite = spaces.Text(32, charset="abc")
    assert finite.contains("abc")
    assert not finite.contains("a b")


@pytest.mark.parametrize("dtype", ["int8", "uint64"])
def test_native_box_samples_support_extended_dtypes(dtype: str) -> None:
    from rlmesh import Tensor, spaces

    space = spaces.Box(0.0, 10.0, shape=[2], dtype=dtype)

    sample = space.sample()

    assert isinstance(sample, Tensor)
    assert sample.dtype == dtype
    assert sample.shape == [2]
    assert space.contains(sample)


@pytest.mark.parametrize(
    ("dtype", "low", "high", "name"),
    [
        pytest.param(float, -1.0, 1.0, "float64", id="float"),
        pytest.param(int, 0, 1, "int64", id="int"),
        pytest.param(bool, 0, 1, "bool", id="bool"),
    ],
)
def test_box_accepts_builtin_dtypes(
    dtype: type, low: float, high: float, name: str
) -> None:
    from rlmesh import spaces
    from rlmesh.spaces._internals import dtype_name

    assert dtype_name(dtype) == name
    box = spaces.Box(low, high, shape=[3], dtype=dtype)  # type: ignore[arg-type]
    assert box.spec.dtype == name


def test_space_underscore_getattr_is_plain_miss() -> None:
    from rlmesh import spaces

    space = spaces.Discrete(3)

    with pytest.raises(AttributeError) as private_miss:
        _ = space._not_a_real_attr  # pyright: ignore[reportAttributeAccessIssue]
    assert "Gymnasium" not in str(private_miss.value)

    with pytest.raises(AttributeError, match="to_gymnasium_space"):
        _ = space.nvec  # pyright: ignore[reportAttributeAccessIssue]


def test_require_float_rejects_nan_keeps_inf() -> None:
    from rlmesh.spaces._internals import require_float

    assert require_float("inf", "high") == float("inf")
    assert require_float("-inf", "low") == float("-inf")
    with pytest.raises(ValueError, match="NaN"):
        require_float("nan", "low")


def test_box_integer_bounds_are_exact_to_the_full_64_bit_range() -> None:
    from rlmesh import spaces

    assert spaces.Box(0, 2**64 - 1, shape=[1], dtype="uint64").high == 2**64 - 1
    int64 = spaces.Box(-(2**63), 2**63 - 1, shape=[1], dtype="int64")
    assert int64.low == -(2**63)
    assert int64.high == 2**63 - 1
    assert spaces.Box(0, 2**53 + 1, shape=[1], dtype="int64").high == 2**53 + 1


@pytest.mark.parametrize("bound", [0.1, 0.2, 0.3, 0.05, 3.14159])
def test_a_float_box_contains_its_own_bounds(bound: float) -> None:
    from rlmesh import spaces

    box = spaces.Box(-bound, bound, (1,), dtype="float32")
    held = np.float32(bound)
    assert box.contains(np.array([held]))
    assert box.contains(np.array([-held]))
    assert not box.contains(np.array([np.nextafter(held, np.float32(4))]))
    assert box.high == float(held)
    assert repr(box) == f"Box(-{bound}, {bound}, (1,), float32)"


def test_box_bounds_that_the_dtype_holds_are_unchanged() -> None:
    from rlmesh import spaces

    box = spaces.Box(-1.5, 1.5, shape=[2], dtype="float32")
    assert box.bounds_kind == "uniform"
    assert box.low == -1.5
    assert box.high == 1.5
    assert spaces.Box(0.0, 10.0, shape=[1], dtype="int64").high == 10
    unbounded = spaces.Box(float("-inf"), float("inf"), shape=[1], dtype="float32")
    assert unbounded.bounds_kind == "unbounded"
    assert spaces.Box("-inf", 1.0, shape=[1], dtype="float32").low == float("-inf")


@pytest.mark.parametrize(
    ("make", "seed"),
    [
        pytest.param(
            lambda spaces: spaces.Box(-1.0, 1.0, shape=[2]), 2**64 - 1, id="box"
        ),
        pytest.param(
            lambda spaces: spaces.Discrete(3).spec.to_space(), 123, id="native-space"
        ),
    ],
)
def test_space_seed_always_returns_the_seed(make: Any, seed: int) -> None:
    from rlmesh import spaces

    space = make(spaces)
    assert isinstance(space.seed(), int)
    assert space.seed(seed) == seed


@pytest.mark.parametrize(
    ("cls", "spec_kind"),
    [
        ("Box", "discrete"),
        ("Discrete", "box"),
        ("Dict", "box"),
        ("MultiBinary", "box"),
        ("MultiDiscrete", "box"),
        ("Text", "box"),
        ("Tuple", "box"),
    ],
)
def test_from_spec_refuses_a_spec_of_another_kind(cls: str, spec_kind: str) -> None:
    from rlmesh import spaces

    spec = (
        spaces.Discrete(3).spec
        if spec_kind == "discrete"
        else spaces.Box(0.0, 1.0, shape=[1]).spec
    )
    with pytest.raises(ValueError, match="SpaceSpec"):
        getattr(spaces, cls)(spec)


def test_uniform_box_bounds_read_as_scalars() -> None:
    from rlmesh import spaces

    box = spaces.Box(0, 255, shape=[2, 2], dtype="uint8")
    assert box.bounds_kind == "uniform"
    assert box.low == 0
    assert box.high == 255
    details = cast(dict[str, object], box.spec._to_dict()["details"])
    assert details["low"] == 0


def test_box_contains_requires_the_exact_shape() -> None:
    from rlmesh import Tensor, spaces

    box = spaces.Box(0.0, 1.0, shape=[2, 3])
    assert box.contains([[0.5] * 3] * 2)
    assert not box.contains([0.5] * 6)
    assert box.contains(Tensor(b"\0" * 24, [2, 3], "float32"))
    assert not box.contains(Tensor(b"\0" * 24, [6], "float32"))
    assert not box.contains([[0.5] * 3, [0.5] * 2])
    assert not spaces.Box(0.0, 1.0, shape=[1]).contains(0.5)
    assert spaces.Box(0.0, 1.0, shape=[1]).contains([0.5])
    nested = spaces.Dict({"pos": box})
    assert nested.contains({"pos": [[0.5] * 3] * 2})
    assert not nested.contains({"pos": [0.5] * 6})


def test_box_contains_no_image_in_the_other_layout() -> None:
    from rlmesh import Tensor, spaces

    image = spaces.Box(0, 255, shape=[4, 5, 3], dtype="uint8")
    for shape, held in [([4, 5, 3], True), ([3, 4, 5], False)]:
        frame = Tensor(bytes(60), shape, "uint8")
        assert image.contains(frame) is held
        assert spaces.Dict({"cam": image}).contains({"cam": frame}) is held
        assert spaces.Tuple([image]).contains((frame,)) is held


def test_tensor_element_count_overflow_is_a_value_error() -> None:
    from rlmesh import Tensor

    with pytest.raises(ValueError, match="overflow"):
        Tensor(b"", [2**62, 2**62], "float32")


def test_discrete_samples_at_signed_64_bit_boundary() -> None:
    from rlmesh import spaces

    for start in (-(2**63), 2**63 - 1):
        space = spaces.Discrete(1, start=start)
        assert space.sample() == start
        assert space.contains(start)


def test_box_contains_materializes_iterables_and_wrappers_once() -> None:
    from rlmesh import spaces

    class Array:
        calls = 0

        def tolist(self):
            self.calls += 1
            assert self.calls == 1
            return [0, 1]

    box = spaces.Box(0, 1, [2])
    assert box.contains(range(2))
    assert box.contains(x for x in range(2))
    assert box.contains(Array())
    assert not spaces.Box(0, 1, [1, 2]).contains(x for x in range(2))


def test_a_dict_space_contains_no_namedtuple_as_in_gymnasium() -> None:
    from collections import namedtuple

    from rlmesh import spaces

    Child = namedtuple("Child", ["array"])
    space = spaces.Dict({"array": spaces.Box(0, 1, [2, 1])})
    assert space.contains({"array": [[0], [1]]})
    assert not space.contains(Child([[0], [1]]))


def test_a_failed_gymnasium_import_is_the_error_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from rlmesh import spaces

    space = spaces.Discrete(3)
    monkeypatch.setitem(sys.modules, "gymnasium", None)
    monkeypatch.setitem(sys.modules, "gym", None)

    for convert in (
        space.spec.to_gym_space,
        space.to_gymnasium_space,
        lambda: spaces.to_gymnasium_space(space),
        lambda: spaces.from_gymnasium_space(object()),
    ):
        with pytest.raises(ImportError, match=r"rlmesh\[gymnasium\]") as error:
            convert()
        assert isinstance(error.value.__cause__, ImportError)


@pytest.mark.parametrize("dtype", ["int8", "uint8", "int64", "uint64"])
def test_an_unbounded_integer_box_converts_to_its_dtype_range(dtype: str) -> None:
    import gymnasium as gym
    from rlmesh import spaces

    box = spaces.to_gymnasium_space(
        spaces.Box(float("-inf"), float("inf"), shape=[2], dtype=dtype)
    )
    assert isinstance(box, gym.spaces.Box)
    info = np.iinfo(dtype)
    assert box.low.tolist() == [info.min] * 2
    assert box.high.tolist() == [info.max] * 2


@pytest.mark.parametrize(
    ("low", "high", "converted"),
    [
        (float("-inf"), float("inf"), (False, True)),
        (float("-inf"), 1, (False, True)),
        (0, float("inf"), (False, True)),
        (float("-inf"), 0, (False, False)),
        (1, 1, (True, True)),
    ],
)
def test_a_bool_box_converts_with_the_bounds_its_values_can_reach(
    low: float, high: float, converted: tuple[bool, bool]
) -> None:
    import gymnasium as gym
    from rlmesh import spaces

    box = spaces.to_gymnasium_space(spaces.Box(low, high, shape=[2], dtype="bool"))
    assert isinstance(box, gym.spaces.Box)
    assert box.low.tolist() == [converted[0]] * 2
    assert box.high.tolist() == [converted[1]] * 2


def test_a_multi_binary_space_holds_only_zeros_and_ones() -> None:
    from rlmesh import spaces

    space = spaces.MultiBinary(4)
    assert space.contains([1, 0, 1, 1])
    assert not space.contains([1, 0, 2, 1])
    assert not space.contains([1, 0, -1, 1])


def test_a_box_of_a_dtype_rlmesh_lacks_is_refused_by_name() -> None:
    import rlmesh

    class LongDouble:
        observation_space = gymnasium.spaces.Box(-1, 1, (1,), np.longdouble)
        action_space = gymnasium.spaces.Discrete(2)

        def reset(self, **_: object) -> tuple[Any, dict[str, object]]:
            raise AssertionError("never reset")

        def step(self, action: object) -> Any:
            raise AssertionError("never stepped")

        def close(self) -> None:
            pass

    name = np.dtype(np.longdouble).name
    if name == "float64":
        pytest.skip("this platform's longdouble is float64, which rlmesh supports")
    with pytest.raises(ValueError, match=name):
        rlmesh.EnvServer(LongDouble(), ":0/env")
