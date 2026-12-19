"""``rlmesh.realtime`` with JAX arrays (Experimental).

Import ``realtime`` from here to work in JAX arrays::

    from rlmesh.jax import realtime
    from rlmesh.jax.realtime import Command, Safe, actions, inputs, parts

Every name in :mod:`rlmesh.realtime` is here. :class:`Robot`,
:class:`Controller` and :func:`drive` hand values out as JAX arrays on the
CPU. JAX shares the runtime's buffer when it can and copies it otherwise.
JAX arrays are immutable either way. ``publish`` and ``predict`` take JAX
arrays on any device and everything :mod:`rlmesh.realtime` takes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, cast

from .._rlmesh import Tensor
from .._value_conversion import FrameworkBridge, ValueBridge
from ..realtime import (
    BindingRefused,
    BindingTable,
    BoardData,
    Clock,
    Command,
    Host,
    Meta,
    Observation,
    Rate,
    Resume,
    RunMode,
    Safe,
    SessionException,
    SessionLost,
    SessionRecorder,
    SessionRefused,
    StartSkipped,
    actions,
    inputs,
    parse_address,
    parts,
    read_recording,
    results,
)
from ..realtime import Controller as _Controller
from ..realtime import Part as _Part
from ..realtime import Robot as _Robot
from ..realtime import Step as _Step
from ..realtime import Tick as _Tick
from ..realtime import drive as _drive
from ..realtime._controller import Predict as Predict
from ..realtime._controller import _rebound  # pyright: ignore[reportPrivateUsage]
from . import (
    JaxArray,
    _encode_leaf,  # pyright: ignore[reportPrivateUsage]
    _stack_leaf,  # pyright: ignore[reportPrivateUsage]
    _unstack_leaf,  # pyright: ignore[reportPrivateUsage]
    asarray,
    ensure_available,
    from_array,
)

if TYPE_CHECKING:
    from typing import TypeAlias

    import jax

    import rlmesh.realtime

    Part: TypeAlias = rlmesh.realtime.Part[jax.Array]
    Tick: TypeAlias = rlmesh.realtime.Tick[jax.Array]
    Step: TypeAlias = rlmesh.realtime.Step[jax.Array]
else:
    Part = _Part
    Tick = _Tick
    Step = _Step


def _view(tensor: Tensor) -> JaxArray:
    return asarray(tensor)


def _encode(value: object) -> object:
    import jax

    # `from_array` hands a 0-d array back as a Python number, which would lose its dtype.
    if isinstance(value, jax.Array) and value.ndim == 0:
        return cast("Tensor", from_array(cast("Any", value).reshape(1))).reshape([])
    return _encode_leaf(value)


_values: ValueBridge = FrameworkBridge(
    name="jax",
    ensure_available=ensure_available,
    decode_leaf=_view,
    encode_leaf=_encode,
    stack_leaf=_stack_leaf,
    unstack_leaf=_unstack_leaf,
)


class Robot(_Robot[JaxArray]):
    """A :class:`rlmesh.realtime.Robot` whose commands are JAX arrays."""

    _bridge: ClassVar[ValueBridge] = _values


class Controller(_Controller[JaxArray]):
    """A :class:`rlmesh.realtime.Controller` whose ``predict`` works in JAX arrays."""

    _bridge: ClassVar[ValueBridge] = _values


drive = _rebound(_drive, Controller)

__all__ = [
    "BindingRefused",
    "BindingTable",
    "BoardData",
    "Clock",
    "Command",
    "Controller",
    "Host",
    "Meta",
    "Observation",
    "Part",
    "Rate",
    "Resume",
    "Robot",
    "RunMode",
    "Safe",
    "SessionException",
    "SessionLost",
    "SessionRecorder",
    "SessionRefused",
    "StartSkipped",
    "Step",
    "Tick",
    "actions",
    "drive",
    "inputs",
    "parse_address",
    "parts",
    "read_recording",
    "results",
]
