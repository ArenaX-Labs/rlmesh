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

    It runs the same conversion code a resolved adapter applies, so a value
    converted here matches what an adapter sends or receives, to float32
    precision: an adapter works in float32, and this works in float64. One
    pair is the exception: ``axis_angle`` to a quaternion, described below.

    ``value`` holds one rotation in its last axis, or many over any leading
    axes: ``(..., 4)`` for a quaternion, ``(..., 3)`` for ``axis_angle`` and
    ``euler_xyz``, ``(..., 6)`` for ``rot6d`` and ``rot6d_rowmajor``, and
    ``(..., 3, 3)`` for ``"matrix"``. The result has the same leading axes,
    in ``float64``. A matrix is row-major and acts on column vectors, so you
    compose two rotations with ``@``: ``delta @ current`` applies ``current``
    first, then ``delta``. A ``"matrix"`` input must be a rotation, checked as
    an adapter checks ``post_rotate``: its columns orthonormal and its
    determinant 1, each within ``1e-4``. It is used as given, not
    re-orthonormalised.

    Args:
        value: The rotations to convert.
        from_encoding: Their encoding. ``"gravity_xyz"`` is refused: it
            discards yaw, so no rotation can be recovered from it.
        to_encoding: The encoding to convert to.
        reference: Only for a quaternion result, and in that quaternion's
            component order; a reference in the other order is not detected.
            Each result takes the sign nearer to its reference, the one with
            a non-negative dot product. It must broadcast to the result's
            shape, so one quaternion or one per rotation both work. Pass the
            previous step's quaternion to keep a reported orientation
            continuous from step to step.

    Returns:
        The converted rotations as a ``float64`` array.

    Raises:
        ValueError: An unknown encoding, ``"gravity_xyz"`` as the source, a
            shape whose last axis does not fit ``from_encoding``, a
            ``"matrix"`` that is not a rotation, or a ``reference`` that is
            not a quaternion for a quaternion result of a shape it broadcasts
            to.

    Converting between ``quat_xyzw`` and ``quat_wxyz`` reorders the
    components and keeps the sign and norm. ``axis_angle`` to a quaternion is
    the half-angle formula, ``[axis * sin(angle / 2), cos(angle / 2)]``, so
    converting the result back to ``axis_angle`` returns the same rotation
    vector for an angle below 2 pi. Within about ``2e-8`` of 2 pi it comes
    back as the zero vector, the same rotation. An angle past pi keeps its
    negative scalar part. A resolved adapter instead goes through the matrix for this
    pair, which folds an angle past pi and can give an angle above 120
    degrees the other sign. Without ``reference``, a quaternion from any
    other encoding is not made canonical. Its sign is the
    one the largest-diagonal method gives. When the matrix trace is positive
    (an angle below 120 degrees), the scalar part is positive. Otherwise the
    one of x, y, z with the largest magnitude is positive. ``axis_angle`` from a quaternion is that
    quaternion's own rotation vector, so its angle can exceed pi when the
    scalar part is negative. From any other encoding the angle is at most pi.
    ``euler_xyz`` is extrinsic roll, pitch, yaw, and at gimbal lock its yaw
    is 0.

    ``rot6d`` is the first two columns of the matrix, ``rot6d_rowmajor`` the
    same 3x2 block stored by rows. They are decoded by Gram-Schmidt:

    - The first column keeps its direction and is scaled to unit length.
    - The second loses its component along the first, then is scaled to
      unit length.
    - The third is their cross product.

    So an input that is not exactly orthonormal gives the rotation nearest
    its first column, not a least-squares fit of both columns. If either
    column is zero, or the two are parallel, the result is the identity.

    Example:
        Dead reckoning an end-effector orientation from a ``rot6d`` action,
        scaled to half its angle. At reset the first quaternion comes from
        the dataset's rotation vector, so a start past pi keeps its sign::

            orientation = convert_rotation(start_rotvec, "axis_angle", "quat_xyzw")

        Each step then composes the action onto it::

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
