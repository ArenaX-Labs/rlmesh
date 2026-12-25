"""Declared parameters of an env's ``make`` or a model's ``load``.

Set a :class:`ParamSpec` as the ``params`` of an :class:`~rlmesh.EnvFactory` or a ``Model``: the
arguments are then checked before anything is built, and ``describe`` shows them.
"""

from __future__ import annotations

from ._resolve import (
    PARAM_METADATA_KEY,
    MissingParamError,
    ParamError,
    UnknownParamError,
)
from ._spec import Param, ParamSpec, Vector

__all__ = [
    "PARAM_METADATA_KEY",
    "MissingParamError",
    "Param",
    "ParamError",
    "ParamSpec",
    "UnknownParamError",
    "Vector",
]
