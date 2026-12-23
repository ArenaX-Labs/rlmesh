from __future__ import annotations

import sysconfig
import traceback
from pathlib import Path

_PACKAGE = Path(__file__).parent
_STDLIB = Path(sysconfig.get_path("stdlib"))


def _is_library(path: Path) -> bool:
    return (
        path.is_relative_to(_STDLIB)
        or not {"site-packages", "dist-packages"}.isdisjoint(path.parts)
        or path.name.startswith("<frozen ")
    )


def raised_at(error: BaseException) -> tuple[str, str] | None:
    """Where an env's ``error`` was raised, as ``envs.py:31 in _drive``, and its traceback.

    The innermost frame of the user's own code, else of a library. ``None`` for an error that rlmesh
    made itself or that a remote env already placed.
    """
    if "code" in getattr(error, "__dict__", {}):
        return None
    frames = [
        (Path(frame.f_code.co_filename), line, frame.f_code.co_name)
        for frame, line in traceback.walk_tb(error.__traceback__)
    ]
    frames = [frame for frame in frames if not frame[0].is_relative_to(_PACKAGE)]
    if not frames:
        return None
    own = [frame for frame in frames if not _is_library(frame[0])]
    path, line, name = (own or frames)[-1]
    shown = "".join(traceback.format_exception(error)).rstrip()
    return f"{path.name}:{line} in {name}", shown
