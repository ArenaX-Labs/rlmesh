from __future__ import annotations

import pytest


def test_asarray_returns_writable_array() -> None:
    np = pytest.importorskip("numpy")
    from rlmesh._rlmesh import Tensor
    from rlmesh.numpy import asarray, from_array

    tensor = from_array(np.arange(6, dtype=np.float32).reshape(2, 3))
    assert isinstance(tensor, Tensor)
    array = asarray(tensor)

    assert array.flags.writeable is True
    array /= 255.0
    assert array.shape == (2, 3)


def test_asarray_copy_is_independent_of_tensor() -> None:
    np = pytest.importorskip("numpy")
    from rlmesh._rlmesh import Tensor
    from rlmesh.numpy import asarray, from_array

    source = np.arange(4, dtype=np.int64)
    tensor = from_array(source)
    assert isinstance(tensor, Tensor)

    array = asarray(tensor)
    array[0] = 999

    np.testing.assert_array_equal(asarray(tensor), source)


def test_asarray_accepts_scalar_primitives() -> None:
    np = pytest.importorskip("numpy")
    from rlmesh.numpy import asarray

    assert asarray(1.5).item() == 1.5
    assert asarray(True).dtype == np.dtype(bool)
    assert asarray(3).shape == ()


def test_from_array_copies_the_elements_whatever_the_dtype_and_layout() -> None:
    np = pytest.importorskip("numpy")
    from rlmesh._rlmesh import Tensor
    from rlmesh.numpy import asarray, from_array

    base = np.arange(24).reshape(2, 3, 4)
    for dtype in (np.uint8, np.int16, np.float32, np.float64, np.bool_):
        for source in (
            base.astype(dtype),
            base.astype(dtype)[:, ::-1],
            np.asfortranarray(base.astype(dtype)),
            base.astype(dtype)[:0],
        ):
            tensor = from_array(source)
            assert isinstance(tensor, Tensor)
            assert tensor.dtype == source.dtype.name
            assert tensor.shape == list(source.shape)
            np.testing.assert_array_equal(asarray(tensor), source)

    frozen = np.arange(4, dtype=np.float32)
    frozen.flags.writeable = False
    tensor = from_array(frozen)
    assert isinstance(tensor, Tensor)
    np.testing.assert_array_equal(asarray(tensor), frozen)

    source = np.arange(4, dtype=np.float32)
    tensor = from_array(source)
    assert isinstance(tensor, Tensor)
    source[0] = 99
    assert asarray(tensor)[0] == 0

    for unsupported in (
        np.array([object()]),
        np.zeros(3, "V4"),
        np.zeros(3, [("a", "i4"), ("b", "f4")]),
        np.zeros(3, "datetime64[s]"),
        np.zeros(3, np.complex64),
        np.array(["a", "bc"]),
        np.arange(3, dtype=">i4"),
    ):
        with pytest.raises(ValueError, match="unsupported tensor dtype"):
            from_array(unsupported)
