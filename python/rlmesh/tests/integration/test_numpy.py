from __future__ import annotations

import numpy as np
import pytest


def test_numpy_tensor_roundtrip() -> None:
    from rlmesh import Tensor
    from rlmesh import numpy as rlmesh_numpy

    source = np.arange(6, dtype=np.float32).reshape(2, 3)
    tensor = rlmesh_numpy.from_array(source)

    assert isinstance(tensor, Tensor)
    assert tensor.shape == [2, 3]
    assert tensor.dtype == "float32"

    restored = rlmesh_numpy.asarray(tensor)
    np.testing.assert_array_equal(restored, source)


def test_numpy_scalar_from_array_returns_primitive() -> None:
    from rlmesh import numpy as rlmesh_numpy

    assert rlmesh_numpy.from_array(np.asarray(3, dtype=np.int64)) == 3


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        (np.bool_, [[True, False], [False, True]]),
        (np.uint8, [[1, 2], [3, 4]]),
        (np.int32, [[1, -2], [3, -4]]),
        (np.int64, [[1, -2], [3, -4]]),
        (np.float16, [[1.5, -2.0], [3.25, -4.5]]),
        (np.float32, [[1.5, -2.0], [3.25, -4.5]]),
        (np.float64, [[1.5, -2.0], [3.25, -4.5]]),
    ],
)
def test_numpy_tensor_roundtrip_stable_dtypes(
    dtype: type[np.generic], values: list[list[object]]
) -> None:
    from rlmesh import Tensor
    from rlmesh import numpy as rlmesh_numpy

    source = np.asarray(values, dtype=dtype)
    tensor = rlmesh_numpy.from_array(source)

    assert isinstance(tensor, Tensor)
    assert tensor.shape == [2, 2]
    assert tensor.dtype == str(source.dtype)

    restored = rlmesh_numpy.asarray(tensor)
    np.testing.assert_array_equal(restored, source)


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        (np.int8, [[-128, 0], [1, 127]]),
        (np.int16, [[-5, 0], [1, 999]]),
        (np.uint16, [[0, 1], [2, 65535]]),
        (np.uint32, [[0, 1], [2, 4_000_000_000]]),
        (np.uint64, [[0, 1], [2, 2**63]]),
    ],
)
def test_numpy_tensor_roundtrip_extended_dtypes(
    dtype: type[np.generic], values: list[list[object]]
) -> None:
    from rlmesh import Tensor
    from rlmesh import numpy as rlmesh_numpy

    source = np.asarray(values, dtype=dtype)
    tensor = rlmesh_numpy.from_array(source)

    assert isinstance(tensor, Tensor)
    assert tensor.dtype == str(source.dtype)

    restored = rlmesh_numpy.asarray(tensor)
    np.testing.assert_array_equal(restored, source)


def test_numpy_asarray_is_writable_copy() -> None:
    from rlmesh import Tensor
    from rlmesh import numpy as rlmesh_numpy

    tensor = Tensor(np.arange(4, dtype=np.float32).tobytes(), [4], "float32")
    array = rlmesh_numpy.asarray(tensor)

    # Matches Gymnasium: decoded observations are writable.
    assert array.flags.writeable is True
    array[0] = 1.0
    # Writing the decoded array must not corrupt the tensor buffer.
    np.testing.assert_array_equal(
        rlmesh_numpy.asarray(tensor),
        np.arange(4, dtype=np.float32),
    )


def test_a_served_int64_observation_keeps_the_extremes_of_its_dtype() -> None:
    import rlmesh
    from rlmesh import spaces
    from rlmesh.numpy import RemoteEnv

    limits = np.iinfo(np.int64)
    extremes = np.array([limits.max, limits.min], dtype=np.int64)

    class ExtremesEnv:
        observation_space = spaces.Box(
            limits.min, limits.max, shape=(2,), dtype="int64"
        )
        action_space = spaces.Discrete(1)

        def reset(
            self, *, seed: int | None = None, options: dict[str, object] | None = None
        ) -> tuple[object, dict[str, object]]:
            _ = seed, options
            return np.zeros(2, dtype=np.int64), {}

        def step(
            self, action: object
        ) -> tuple[object, float, bool, bool, dict[str, object]]:
            _ = action
            return extremes, 0.0, False, False, {}

        def close(self) -> None:
            return None

    try:
        server = rlmesh.EnvServer(ExtremesEnv(), host="127.0.0.1", port=0)
    except ConnectionError as exc:
        if "Operation not permitted" in str(exc):
            pytest.skip("local tcp bind is not permitted in this environment")
        raise
    server.start()
    try:
        remote = RemoteEnv(server.address)
        remote.reset(seed=0)
        observation, _, _, _, _ = remote.step(0)
        remote.close()
    finally:
        server.shutdown()

    assert observation.dtype == np.int64
    np.testing.assert_array_equal(observation, extremes)
