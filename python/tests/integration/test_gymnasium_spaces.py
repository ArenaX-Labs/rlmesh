from __future__ import annotations

from collections import OrderedDict, UserDict, namedtuple
from types import MappingProxyType

import gymnasium
import numpy as np
import pytest


def test_unrestricted_text_converts_to_gymnasium_printable_charset() -> None:
    from rlmesh import spaces

    text = spaces.Text(32)

    restored = spaces.to_gymnasium_space(text)

    assert isinstance(restored, gymnasium.spaces.Text)
    assert restored.contains("pick up the object!")


def test_default_gymnasium_text_imports_as_unrestricted_rlmesh_text() -> None:
    from rlmesh import spaces

    source = gymnasium.spaces.Text(max_length=32)

    space = spaces.from_gymnasium_space(source)

    assert isinstance(space, spaces.Text)
    assert space.charset == ""
    assert space.contains("pick up the object!")


def test_gymnasium_text_with_zero_min_length_roundtrips() -> None:
    from rlmesh import spaces

    source = gymnasium.spaces.Text(max_length=8, min_length=0)

    space = spaces.from_gymnasium_space(source)

    assert isinstance(space, spaces.Text)
    assert space.min_length == 0
    assert space.contains("")
    restored = spaces.to_gymnasium_space(space)
    assert isinstance(restored, gymnasium.spaces.Text)
    assert restored.min_length == 0
    assert restored.contains("")


def test_text_rejects_negative_min_length() -> None:
    from rlmesh import spaces

    with pytest.raises(ValueError, match="min_length"):
        spaces.Text(8, min_length=-1)


def test_gymnasium_box_roundtrip_preserves_stable_shape_dtype_and_bounds() -> None:
    from rlmesh import spaces

    source = gymnasium.spaces.Box(
        low=-1.0,
        high=1.0,
        shape=(2, 3),
        dtype=np.float32,
    )

    space = spaces.from_gymnasium_space(source)

    assert isinstance(space, spaces.Box)
    assert space.shape == [2, 3]
    assert space.dtype == "float32"
    assert space.low == -1.0
    assert space.high == 1.0

    restored = spaces.to_gymnasium_space(space)
    assert isinstance(restored, gymnasium.spaces.Box)
    assert restored.shape == (2, 3)
    assert restored.dtype == np.dtype("float32")
    np.testing.assert_array_equal(restored.low, source.low)
    np.testing.assert_array_equal(restored.high, source.high)


def test_gymnasium_discrete_roundtrip_preserves_start() -> None:
    from rlmesh import spaces

    source = gymnasium.spaces.Discrete(5, start=2)

    space = spaces.from_gymnasium_space(source)

    assert isinstance(space, spaces.Discrete)
    assert space.n == 5
    assert space.start == 2
    assert space.dtype == "int64"

    restored = spaces.to_gymnasium_space(space)
    assert isinstance(restored, gymnasium.spaces.Discrete)
    assert restored.n == 5
    assert restored.start == 2


def test_gymnasium_text_roundtrip_preserves_finite_charset() -> None:
    from rlmesh import spaces

    source = gymnasium.spaces.Text(max_length=12, charset="ab ")

    space = spaces.from_gymnasium_space(source)

    assert isinstance(space, spaces.Text)
    assert set(space.charset) == {"a", "b", " "}
    assert space.contains("a b")
    assert not space.contains("a c")

    restored = spaces.to_gymnasium_space(space)
    assert isinstance(restored, gymnasium.spaces.Text)
    assert restored.contains("a b")
    assert not restored.contains("a c")


def test_gymnasium_nested_structure_roundtrip() -> None:
    from rlmesh import spaces

    source = gymnasium.spaces.Dict(
        {
            "obs": gymnasium.spaces.Box(
                low=0.0,
                high=255.0,
                shape=(2,),
                dtype=np.float32,
            ),
            "choice": gymnasium.spaces.Discrete(3),
            "pair": gymnasium.spaces.Tuple(
                (
                    gymnasium.spaces.Discrete(2),
                    gymnasium.spaces.Box(
                        low=-1.0,
                        high=1.0,
                        shape=(1,),
                        dtype=np.float64,
                    ),
                )
            ),
        }
    )

    space = spaces.from_gymnasium_space(source)

    assert isinstance(space, spaces.Dict)
    assert set(space.spaces) == {"choice", "obs", "pair"}
    assert isinstance(space.spaces["obs"], spaces.Box)
    assert isinstance(space.spaces["choice"], spaces.Discrete)
    assert isinstance(space.spaces["pair"], spaces.Tuple)

    restored = spaces.to_gymnasium_space(space)
    assert isinstance(restored, gymnasium.spaces.Dict)
    assert set(restored.spaces) == {"choice", "obs", "pair"}
    assert isinstance(restored.spaces["obs"], gymnasium.spaces.Box)
    assert isinstance(restored.spaces["choice"], gymnasium.spaces.Discrete)
    assert isinstance(restored.spaces["pair"], gymnasium.spaces.Tuple)


def test_gymnasium_int64_box_roundtrips_2_pow_63_minus_1_exactly() -> None:
    from rlmesh import spaces

    top = np.int64(2**63 - 1)
    source = gymnasium.spaces.Box(
        low=np.int64(0),
        high=top,
        shape=(2,),
        dtype=np.int64,
    )

    space = spaces.from_gymnasium_space(source)
    assert isinstance(space, spaces.Box)
    assert space.dtype == "int64"

    restored = spaces.to_gymnasium_space(space)
    assert isinstance(restored, gymnasium.spaces.Box)
    assert restored.dtype == np.dtype("int64")
    assert int(restored.high.max()) == 2**63 - 1
    np.testing.assert_array_equal(restored.high, source.high)
    np.testing.assert_array_equal(restored.low, source.low)


def test_gymnasium_int64_elementwise_box_roundtrips_exactly() -> None:
    from rlmesh import spaces

    source = gymnasium.spaces.Box(
        low=np.array([0, 100], dtype=np.int64),
        high=np.array([10, 2**63 - 1], dtype=np.int64),
        dtype=np.int64,
    )

    space = spaces.from_gymnasium_space(source)
    restored = spaces.to_gymnasium_space(space)

    np.testing.assert_array_equal(restored.low, source.low)
    np.testing.assert_array_equal(restored.high, source.high)


def test_gymnasium_uint64_box_roundtrips_full_range_exactly() -> None:
    from rlmesh import spaces

    source = gymnasium.spaces.Box(
        low=np.uint64(0),
        high=np.uint64(2**64 - 1),
        shape=(1,),
        dtype=np.uint64,
    )

    space = spaces.from_gymnasium_space(source)
    restored = spaces.to_gymnasium_space(space)

    assert restored.dtype == np.dtype("uint64")
    assert int(restored.high.max()) == 2**64 - 1
    np.testing.assert_array_equal(restored.high, source.high)


def test_gymnasium_shape_2_1_box_is_not_misclassified() -> None:
    from rlmesh import spaces

    source = gymnasium.spaces.Box(
        low=np.array([[0.0], [1.0]], dtype=np.float32),
        high=np.array([[1.0], [2.0]], dtype=np.float32),
        shape=(2, 1),
        dtype=np.float32,
    )

    space = spaces.from_gymnasium_space(source)
    restored = spaces.to_gymnasium_space(space)

    assert isinstance(restored, gymnasium.spaces.Box)
    assert restored.shape == (2, 1)
    np.testing.assert_array_equal(restored.low, source.low)
    np.testing.assert_array_equal(restored.high, source.high)


def test_gymnasium_rank2_scalar_low_broadcast_matches_gymnasium() -> None:
    from rlmesh import spaces

    source = gymnasium.spaces.Box(
        low=0.0,
        high=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
        shape=(2, 3),
        dtype=np.float32,
    )

    space = spaces.from_gymnasium_space(source)
    restored = spaces.to_gymnasium_space(space)

    np.testing.assert_array_equal(restored.low, source.low)
    np.testing.assert_array_equal(restored.high, source.high)


_ARM = np.zeros(2, np.float32)
_GOOD = {"arm": _ARM, "grip": 1}


@pytest.mark.parametrize("framework", ["rlmesh", "numpy"])
@pytest.mark.parametrize(
    "value",
    [
        _GOOD,
        {"grip": 1, "arm": _ARM},
        {**_GOOD, "extra": 0},
        {**_GOOD, 7: 0},
        {"arm": _ARM},
        {"arm": _ARM, "extra": 0},
        {},
        {**_GOOD, "grip": 5},
        {**_GOOD, "grip": 5, "extra": 0},
        OrderedDict(_GOOD),
        OrderedDict(_GOOD, extra=0),
        UserDict(_GOOD),
        MappingProxyType(_GOOD),
        namedtuple("Pair", ["arm", "grip"])(_ARM, 1),
        list(_GOOD.items()),
        None,
    ],
    ids=repr,
)
def test_a_dict_space_contains_what_gymnasiums_contains(
    value: object, framework: str
) -> None:
    from rlmesh import spaces
    from rlmesh.numpy import space_from_spec

    flat = gymnasium.spaces.Dict(
        {
            "arm": gymnasium.spaces.Box(-1.0, 1.0, (2,), np.float32),
            "grip": gymnasium.spaces.Discrete(3),
        }
    )
    pair = gymnasium.spaces.Tuple((flat, gymnasium.spaces.Discrete(2)))
    for source, given in (
        (flat, value),
        (gymnasium.spaces.Dict({"in": flat}), {"in": value}),
        (pair, (value, 1)),
    ):
        space = spaces.from_gymnasium_space(source)
        if framework == "numpy":
            space = space_from_spec(space.spec)
        assert space.contains(given) is source.contains(given)


def test_a_subclass_of_a_gymnasium_space_is_read_as_its_base() -> None:
    from rlmesh import spaces

    class Joint(gymnasium.spaces.Box):
        pass

    class Parts(gymnasium.spaces.Tuple):
        pass

    class Named(gymnasium.spaces.Dict):
        pass

    source = Named({"arm": Parts([Joint(-0.1, 0.1, (2,), np.float32)])})
    plain = gymnasium.spaces.Dict(
        {
            "arm": gymnasium.spaces.Tuple(
                [gymnasium.spaces.Box(-0.1, 0.1, (2,), np.float32)]
            )
        }
    )

    space = spaces.from_gymnasium_space(source)

    assert space == spaces.from_gymnasium_space(plain)
    assert spaces.to_gymnasium_space(space) == plain


def test_a_multi_binary_space_is_read_with_gymnasiums_dtype() -> None:
    from rlmesh import spaces

    source = gymnasium.spaces.MultiBinary([2, 3])

    space = spaces.from_gymnasium_space(source)

    assert space.dtype == "int8"
    assert spaces.to_gymnasium_space(space) == source


def test_a_space_rlmesh_lacks_is_refused_by_name() -> None:
    from rlmesh import spaces

    with pytest.raises(TypeError, match="Sequence"):
        spaces.from_gymnasium_space(
            gymnasium.spaces.Sequence(gymnasium.spaces.Discrete(2))
        )
