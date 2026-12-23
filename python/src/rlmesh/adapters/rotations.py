"""Rotation conversions on NumPy arrays, through the codec the adapters use."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, TypeAlias, cast

from .._rlmesh import ROTATION_DIMS, adapters_convert_rotation
from .specs.vocabularies import RotationEncoding

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import ArrayLike, NDArray

__all__ = ["RotationForm", "convert_rotation"]

#: A rotation encoding, or ``"matrix"``: a 3x3 rotation matrix, row-major.
RotationForm: TypeAlias = RotationEncoding | Literal["matrix"]

_QUATERNIONS = ("quat_xyzw", "quat_wxyz")


def _width(form: str) -> int:
    if form == "matrix":
        return 9
    if form not in ROTATION_DIMS:
        known = ", ".join(sorted([*ROTATION_DIMS, "matrix"]))
        raise ValueError(f"unknown rotation encoding {form!r}; expected one of {known}")
    return ROTATION_DIMS[form]


def convert_rotation(
    value: ArrayLike,
    from_encoding: RotationForm,
    to_encoding: RotationForm,
    *,
    reference: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Convert rotations from one encoding to another.

    It runs the code a resolved adapter runs, in float64 where an adapter works in
    float32. Only ``axis_angle`` to a quaternion differs, see below.

    ``value`` holds one rotation in its last axis, or many over any leading axes:
    ``(..., 4)`` for a quaternion, ``(..., 3)`` for ``axis_angle`` and
    ``euler_xyz``, ``(..., 6)`` for ``rot6d`` and ``rot6d_rowmajor``, and
    ``(..., 3, 3)`` for ``"matrix"``. The result keeps the leading axes. A matrix is
    row-major and acts on column vectors: ``delta @ current`` applies ``current``
    first.

    Args:
        value: The rotations to convert.
        from_encoding: Their encoding. ``"gravity_xyz"`` is refused: it has no
            yaw, so no rotation can be recovered from it.
        to_encoding: The encoding to convert to.
        reference: Only for a quaternion result, and in that quaternion's
            component order; a reference in the other order is not detected.
            Each result takes the sign nearer to it. Pass the previous step's
            quaternion to keep a reported orientation continuous. It must
            broadcast to the result's shape.

    Returns:
        The converted rotations as a ``float64`` array.

    Raises:
        ValueError: An unknown encoding, ``"gravity_xyz"`` as the source, a
            shape that does not fit, a ``"matrix"`` that is not a rotation
            within ``1e-4``, or an unusable ``reference``.

    Signs and ranges, where conventions differ:

    - ``quat_xyzw`` and ``quat_wxyz`` only reorder: sign and norm stay.
    - ``axis_angle`` to a quaternion is the half-angle formula, so converting
      back gives the same vector for an angle below 2 pi. An adapter goes
      through the matrix for this pair, which folds an angle past pi.
    - A quaternion from any other encoding has a positive scalar part below 120
      degrees; beyond, the largest of x, y and z is positive.
    - ``axis_angle`` from a quaternion with a negative scalar part has an angle
      past pi; from any other encoding it is at most pi.
    - ``euler_xyz`` is extrinsic roll, pitch, yaw; at gimbal lock its yaw is 0.
    - ``rot6d`` is the first two columns of the matrix, ``rot6d_rowmajor`` the
      same block stored by rows. Both are read by Gram-Schmidt, which keeps the
      first column's direction. If a column is zero or the two are parallel, the
      result is the identity.

    Example:
        Track an orientation through ``rot6d`` actions scaled to half their
        angle::

            orientation = convert_rotation(start_rotvec, "axis_angle", "quat_xyzw")

            delta = convert_rotation(action_rot6d, "rot6d", "axis_angle") * 0.5
            rotation = convert_rotation(delta, "axis_angle", "matrix") @ (
                convert_rotation(orientation, "quat_xyzw", "matrix")
            )
            orientation = convert_rotation(
                rotation, "matrix", "quat_xyzw", reference=orientation
            )
    """
    import numpy as np

    source, target = str(from_encoding), str(to_encoding)
    in_width, out_width = _width(source), _width(target)
    array = np.asarray(value, dtype=np.float64)
    tail = (3, 3) if source == "matrix" else (in_width,)
    if array.shape[-len(tail) :] != tail or array.ndim < len(tail):
        raise ValueError(
            f"a {source} rotation has shape (..., {', '.join(map(str, tail))}); "
            f"got {array.shape}"
        )
    lead = array.shape[: array.ndim - len(tail)]
    flat = np.ascontiguousarray(array, dtype="<f8")
    converted = bytearray(adapters_convert_rotation(flat.tobytes(), source, target))
    shape: tuple[int, ...] = (*lead, *((3, 3) if target == "matrix" else (out_width,)))
    view = cast("Any", np.frombuffer(converted, dtype="<f8"))
    result = cast("NDArray[np.float64]", view.reshape(shape))
    if reference is None:
        return result
    if target not in _QUATERNIONS:
        raise ValueError(f"reference applies to a quaternion result, not {target}")
    near = np.asarray(reference, dtype=np.float64)
    if near.shape[-1:] != (4,):
        raise ValueError(f"reference is a quaternion, shape (..., 4); got {near.shape}")
    try:
        fits = np.broadcast_shapes(result.shape, near.shape) == result.shape
    except ValueError:
        fits = False
    if not fits:
        raise ValueError(
            f"reference of shape {near.shape} does not broadcast to the result's "
            f"shape {result.shape}"
        )
    flip = cast(
        "NDArray[np.bool_]", np.sum(result * near, axis=-1, keepdims=True) < 0.0
    )
    return cast("NDArray[np.float64]", np.where(flip, -result, result))
