from __future__ import annotations

import sysconfig
import traceback
from pathlib import Path
from types import FrameType
from typing import cast

_STDLIB = Path(sysconfig.get_path("stdlib"))


def _module(frame: FrameType) -> str:
    return str(frame.f_globals.get("__name__", ""))


def _within(module: str, package: str) -> bool:
    return module == package or module.startswith(f"{package}.")


def _is_library(frame: FrameType) -> bool:
    path = Path(frame.f_code.co_filename)
    return (
        path.is_relative_to(_STDLIB)
        or not {"site-packages", "dist-packages"}.isdisjoint(path.parts)
        or path.name.startswith("<frozen ")
    )


def _env_package(frames: list[FrameType]) -> str | None:
    """The package of the innermost env that was called, for an env that is installed itself."""
    for frame in reversed(frames):
        env = frame.f_locals.get("self")
        kind = cast("type[object]", type(env))
        if not (hasattr(kind, "reset") and hasattr(kind, "step")):
            continue
        if "env" in getattr(env, "__dict__", {}):
            continue
        parts = kind.__module__.split(".")
        package = ".".join(parts[: 2 if parts[0] in {"gymnasium", "gym"} else 1])
        return None if package.endswith(".vector") else package
    return None


def raised_at(error: BaseException) -> tuple[str | None, str] | None:
    """Where an env's ``error`` was raised, as ``envs.py:31 in _drive``, and its traceback.

    The innermost frame of the env author's code, without a place when that is not known. ``None``
    for an error that rlmesh made itself or that a remote env already placed.
    """
    if type(error).__module__ == "_rlmesh" and "code" in vars(error):
        return None
    frames = [
        (frame, line)
        for frame, line in traceback.walk_tb(error.__traceback__)
        if not _within(_module(frame), "rlmesh")
    ]
    if not frames:
        return None
    own = [(frame, line) for frame, line in frames if not _is_library(frame)]
    if not own and (package := _env_package([frame for frame, _ in frames])):
        own = [found for found in frames if _within(_module(found[0]), package)]
    place = None
    if own:
        code, line = own[-1][0].f_code, own[-1][1]
        place = f"{Path(code.co_filename).name}:{line} in {code.co_name}"
    return place, "".join(traceback.format_exception(error)).rstrip()
