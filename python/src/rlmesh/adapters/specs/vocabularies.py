"""The vocabularies of a spec: the native sets, and typing views of them."""

from typing import Literal, TypeAlias

from ..._rlmesh import (
    CHANNEL_ORDERS,
    CROP_MODES,
    IMAGE_LAYOUTS,
    RESAMPLES,
    ROTATION_DIMS,
)

ImageLayout: TypeAlias = Literal["hwc", "chw"]
# ``gravity_xyz`` is observation-only: nothing converts out of it.
RotationEncoding: TypeAlias = Literal[
    "quat_xyzw",
    "quat_wxyz",
    "axis_angle",
    "rot6d",
    "rot6d_rowmajor",
    "euler_xyz",
    "gravity_xyz",
]
FitMode: TypeAlias = Literal["stretch", "crop", "pad"]

# ``_aa`` names are PIL's; bare ``bicubic`` and ``lanczos3`` are left out, since the libraries' kernels differ.
Resample: TypeAlias = Literal[
    "bilinear", "bilinear_aa", "bicubic_aa", "lanczos3_aa", "area"
]

Frame: TypeAlias = Literal["world", "robot_base", "tool"]
Reference: TypeAlias = Literal["current", "target"]
Polarity: TypeAlias = Literal["open", "close"]
Provenance: TypeAlias = Literal["sensed", "estimated", "privileged"]
CropMode: TypeAlias = Literal["zoom", "slice"]
ChannelOrder: TypeAlias = Literal["rgb", "bgr"]

StackSpec: TypeAlias = tuple[int, ...]
StackPad: TypeAlias = Literal["first", "black"]

__all__ = [
    "CHANNEL_ORDERS",
    "CROP_MODES",
    "IMAGE_LAYOUTS",
    "RESAMPLES",
    "ROTATION_DIMS",
    "ChannelOrder",
    "CropMode",
    "FitMode",
    "Frame",
    "ImageLayout",
    "Polarity",
    "Provenance",
    "Reference",
    "Resample",
    "RotationEncoding",
    "StackPad",
    "StackSpec",
]
