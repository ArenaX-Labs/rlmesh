from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import rlmesh.adapters as adapt
from rlmesh.adapters import RotationEncoding, RotationForm, convert_rotation

ENCODINGS: tuple[RotationForm, ...] = (
    "quat_xyzw",
    "quat_wxyz",
    "axis_angle",
    "rot6d",
    "rot6d_rowmajor",
    "euler_xyz",
    "matrix",
)


def _rotations(count: int, seed: int = 7) -> np.ndarray:
    """Random rotations as axis-angle, plus angles at, just below and just past pi."""
    rng = np.random.default_rng(seed)
    axes = rng.normal(size=(count, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    angles = rng.uniform(0.0, np.pi, size=count)
    angles[:6] = [np.pi, np.pi - 1e-7, np.pi + 1e-7, np.pi + 1e-3, 1e-9, 0.0]
    return axes * angles[:, None]


def test_every_encoding_pair_round_trips_through_the_same_rotation() -> None:
    matrices = convert_rotation(_rotations(64), "axis_angle", "matrix")
    for source in ENCODINGS:
        start = convert_rotation(matrices, "matrix", source)
        for target in ENCODINGS:
            back = convert_rotation(
                convert_rotation(start, source, target), target, "matrix"
            )
            np.testing.assert_allclose(
                back, matrices, atol=1e-7, err_msg=f"{source} -> {target}"
            )


def test_gravity_is_a_target_only() -> None:
    gravity = convert_rotation(np.eye(3), "matrix", "gravity_xyz")
    np.testing.assert_allclose(gravity, [0.0, 0.0, -1.0])
    with pytest.raises(ValueError, match="gravity_xyz"):
        convert_rotation(gravity, "gravity_xyz", "matrix")


def _adapter(
    model_encoding: RotationEncoding, env_encoding: RotationEncoding
) -> adapt.Adapter:
    width = {"matrix": 9, **adapt.ROTATION_DIMS}
    return adapt.resolve(
        adapt.EnvTags(
            observation={"instruction": adapt.TextTag(role=adapt.INSTRUCTION)},
            action=adapt.Action(
                adapt.Actuator(
                    adapt.ACTION_DELTA_ROT,
                    dim=width[env_encoding],
                    encoding=env_encoding,
                )
            ),
        ),
        gym.spaces.Dict({"instruction": gym.spaces.Text(max_length=64)}),
        gym.spaces.Box(-np.inf, np.inf, shape=(width[env_encoding],), dtype=np.float32),
        adapt.ModelSpec(
            input={"instruction": adapt.Text(role=adapt.INSTRUCTION)},
            output=adapt.Action(
                adapt.Actuator(
                    adapt.ACTION_DELTA_ROT,
                    dim=width[model_encoding],
                    encoding=model_encoding,
                )
            ),
        ),
    )


@pytest.mark.parametrize(
    ("model_encoding", "env_encoding"),
    [
        ("rot6d", "axis_angle"),
        ("axis_angle", "rot6d"),
        ("quat_xyzw", "euler_xyz"),
        ("euler_xyz", "rot6d_rowmajor"),
        ("rot6d_rowmajor", "quat_xyzw"),
    ],
)
def test_it_converts_as_a_resolved_adapter_does(
    model_encoding: RotationEncoding, env_encoding: RotationEncoding
) -> None:
    adapter = _adapter(model_encoding, env_encoding)
    for rotation in _rotations(16, seed=3)[6:]:
        value = convert_rotation(rotation, "axis_angle", model_encoding)
        sent = adapter.transform_action(value.astype(np.float32))
        expected = convert_rotation(
            value.astype(np.float32), model_encoding, env_encoding
        )
        np.testing.assert_allclose(sent, expected, atol=1e-5)


def test_axis_angle_to_a_quaternion_agrees_with_the_adapter_up_to_sign() -> None:
    adapter = _adapter("axis_angle", "quat_wxyz")
    for rotation in _rotations(64, seed=5)[6:]:
        ours = convert_rotation(rotation, "axis_angle", "quat_wxyz")
        sent = adapter.transform_action(rotation.astype(np.float32))
        assert np.allclose(ours, sent, atol=1e-5) or np.allclose(ours, -sent, atol=1e-5)
        if np.linalg.norm(rotation) < 2 * np.pi / 3:
            np.testing.assert_allclose(ours, sent, atol=1e-5)


@pytest.mark.parametrize("encoding", ["quat_xyzw", "quat_wxyz"])
@pytest.mark.parametrize(
    "angle", [np.pi - 1e-6, np.pi, np.pi + 1e-6, 1.25 * np.pi, 1.9 * np.pi, 0.4]
)
def test_a_rotation_vector_past_pi_keeps_its_quaternion_both_ways(
    encoding: RotationEncoding, angle: float
) -> None:
    axis = np.array([0.48, -0.6, 0.64])
    rotvec = axis * angle
    quat = convert_rotation(rotvec, "axis_angle", encoding)
    scalar = quat[3] if encoding == "quat_xyzw" else quat[0]
    np.testing.assert_allclose(scalar, np.cos(angle / 2), atol=1e-12)
    assert (scalar < 0) == (angle > np.pi)
    np.testing.assert_allclose(
        convert_rotation(quat, encoding, "axis_angle"), rotvec, atol=1e-9
    )
    np.testing.assert_allclose(
        convert_rotation(
            convert_rotation(quat, encoding, "axis_angle"), "axis_angle", encoding
        ),
        quat,
        atol=1e-12,
    )


def _gram_schmidt_first_column(rot6d: np.ndarray) -> np.ndarray:
    return rot6d[:3] / np.linalg.norm(rot6d[:3])


def test_rot6d_that_is_not_orthonormal_keeps_its_first_column() -> None:
    rot6d = np.array([2.0, 0.1, 0.0, 0.3, 1.5, 0.2])
    matrix = convert_rotation(rot6d, "rot6d", "matrix")
    np.testing.assert_allclose(matrix[:, 0], _gram_schmidt_first_column(rot6d))
    np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(matrix), 1.0)
    np.testing.assert_allclose(
        convert_rotation(np.zeros(6), "rot6d", "matrix"), np.eye(3)
    )


def test_shapes_follow_the_encodings_over_any_leading_axes() -> None:
    batch = convert_rotation(np.zeros((2, 5, 3)), "axis_angle", "quat_xyzw")
    assert batch.shape == (2, 5, 4) and batch.dtype == np.float64
    assert convert_rotation([0.0, 0.0, 0.0, 1.0], "quat_xyzw", "matrix").shape == (3, 3)
    assert convert_rotation(np.eye(3)[None], "matrix", "rot6d").shape == (1, 6)
    with pytest.raises(ValueError, match="shape"):
        convert_rotation(np.zeros(4), "axis_angle", "matrix")
    with pytest.raises(ValueError, match="unknown rotation encoding"):
        convert_rotation(np.zeros(3), "euler_zyx", "matrix")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="quaternion"):
        convert_rotation(np.zeros(3), "axis_angle", "matrix", reference=[0, 0, 0, 1])


def test_without_a_reference_the_sign_is_the_codecs_and_a_reorder_keeps_it() -> None:
    q = np.array([0.1, -0.2, 0.3, -0.9])
    q /= np.linalg.norm(q)
    reordered = convert_rotation(q, "quat_xyzw", "quat_wxyz")
    np.testing.assert_allclose(reordered, [q[3], q[0], q[1], q[2]])
    through_matrix = convert_rotation(
        convert_rotation(q, "quat_xyzw", "matrix"), "matrix", "quat_xyzw"
    )
    np.testing.assert_allclose(through_matrix, -q, atol=1e-12)
    near = convert_rotation(
        convert_rotation(q, "quat_xyzw", "matrix"), "matrix", "quat_xyzw", reference=q
    )
    np.testing.assert_allclose(near, q, atol=1e-12)


def _rot6d_actions(count: int) -> np.ndarray:
    rng = np.random.default_rng(11)
    axes = rng.normal(size=(count, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    return convert_rotation(
        axes * rng.uniform(0.0, 0.6, size=(count, 1)), "axis_angle", "rot6d"
    )


def _scipy_dead_reckoning(start: np.ndarray, actions: np.ndarray) -> list[Any]:
    from scipy.spatial.transform import Rotation

    current = Rotation.from_quat(start)
    out = []
    for rot6d in actions:
        columns = rot6d.reshape(2, 3)
        delta = Rotation.align_vectors(columns, np.eye(3)[:2])[0]
        current = Rotation.from_rotvec(delta.as_rotvec() * 0.5) * current
        out.append(current.as_quat(canonical=False))
    return out


def test_dead_reckoning_matches_scipy_and_stays_continuous() -> None:
    dataset_rotvec = np.array([0.48, -0.6, 0.64]) * (np.pi + 0.05)
    start = convert_rotation(dataset_rotvec, "axis_angle", "quat_xyzw")
    assert start[3] < 0.0, "a start past pi keeps its negative scalar part"
    np.testing.assert_allclose(
        convert_rotation(start, "quat_xyzw", "axis_angle"), dataset_rotvec, atol=1e-9
    )
    actions = _rot6d_actions(50)
    orientation = start
    ours = []
    for rot6d in actions:
        delta = convert_rotation(rot6d, "rot6d", "axis_angle") * 0.5
        rotation = convert_rotation(delta, "axis_angle", "matrix") @ convert_rotation(
            orientation, "quat_xyzw", "matrix"
        )
        following = convert_rotation(
            rotation, "matrix", "quat_xyzw", reference=orientation
        )
        assert np.dot(following, orientation) >= 0.0
        ours.append(following)
        orientation = following
    assert np.dot(ours[0], start) > 0.0, "the first step keeps the start's sign"
    for step, (mine, theirs) in enumerate(
        zip(ours, _scipy_dead_reckoning(start, actions), strict=True)
    ):
        same = np.allclose(mine, theirs, atol=1e-9) or np.allclose(
            mine, -theirs, atol=1e-9
        )
        assert same, (step, mine, theirs)


def test_a_reference_must_broadcast_to_the_result() -> None:
    single = np.array([0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="does not broadcast"):
        convert_rotation(single, "axis_angle", "quat_xyzw", reference=np.ones((5, 4)))
    batch = np.zeros((5, 3))
    out = convert_rotation(batch, "axis_angle", "quat_xyzw", reference=[0, 0, 0, -1])
    assert out.shape == (5, 4)
    np.testing.assert_allclose(out, np.tile([0.0, 0.0, 0.0, -1.0], (5, 1)))


def test_a_matrix_that_is_not_a_rotation_is_refused() -> None:
    with pytest.raises(ValueError, match="not orthonormal"):
        convert_rotation(np.eye(3) * 2.0, "matrix", "quat_xyzw")
    with pytest.raises(ValueError, match="a reflection is not supported"):
        convert_rotation(np.diag([-1.0, 1.0, 1.0]), "matrix", "quat_xyzw")
    nearly = np.eye(3) + 1e-6
    assert convert_rotation(nearly, "matrix", "quat_xyzw").shape == (4,)


def _off_rotation(matrix: np.ndarray) -> float:
    return float(
        max(
            np.abs(matrix.T @ matrix - np.eye(3)).max(),
            abs(np.linalg.det(matrix) - 1.0),
        )
    )


def test_ten_thousand_dead_reckoning_steps_stay_rotations() -> None:
    orientation = convert_rotation(
        np.array([0.48, -0.6, 0.64]) * (np.pi + 0.05), "axis_angle", "quat_xyzw"
    )
    worst = 0.0
    for rot6d in np.tile(_rot6d_actions(50), (200, 1)):
        delta = convert_rotation(rot6d, "rot6d", "axis_angle") * 0.5
        rotation = convert_rotation(delta, "axis_angle", "matrix") @ convert_rotation(
            orientation, "quat_xyzw", "matrix"
        )
        worst = max(worst, _off_rotation(rotation))
        orientation = convert_rotation(
            rotation, "matrix", "quat_xyzw", reference=orientation
        )
    assert worst < 1e-12, worst
