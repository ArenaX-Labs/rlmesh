"""The frames the recorder takes, the same as the live viewer draws."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .._models import StepEvent

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_part(part: str) -> str:
    """``part`` as one path segment of ``[A-Za-z0-9._-]``."""
    cleaned = _UNSAFE.sub("_", part).strip("._-")
    return cleaned or "unnamed"


def as_frame(value: object) -> tuple[Any, int, int, int] | None:
    """``(uint8 HWC array, height, width, channels)``, or ``None`` when the value is not an image."""
    from .._models._view import normalize_frame

    array = normalize_frame(value)
    if array is None:
        return None
    height, width, channels = (int(dim) for dim in array.shape)
    return array, height, width, channels


def read_frame(event: StepEvent, role: str) -> tuple[Any, int, int, int] | None:
    """One role's frame, or ``None``: a miss skips the frame and never turns the camera off."""
    from ..adapters import Image

    try:
        value = event.read(Image(role, layout="hwc"))
    except Exception:
        return None
    return as_frame(value)
