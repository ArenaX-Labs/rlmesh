from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rlmesh.numpy import realtime


def connect(
    name: str, parts: Mapping[str, Any], **options: Any
) -> tuple[realtime.Robot, dict[str, realtime.Part]]:
    robot = realtime.Robot(name, **options)
    added = {path: robot.add(path, part) for path, part in parts.items()}
    return robot.connect(), added
