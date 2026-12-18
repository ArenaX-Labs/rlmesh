"""``rlmesh.realtime`` with NumPy arrays (Experimental).

Import ``realtime`` from here to work in NumPy arrays::

    from rlmesh.numpy import realtime
    from rlmesh.numpy.realtime import Command, Safe, actions, inputs, parts

Every name in :mod:`rlmesh.realtime` is here. :class:`Robot`,
:class:`Controller` and :func:`drive` hand values out as NumPy arrays. Each
array is a read-only view of the runtime's buffer, so nothing is copied.
Call ``copy()`` on an array before you write to it. ``publish`` and
``predict`` take NumPy arrays and everything :mod:`rlmesh.realtime` takes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, cast

from .._rlmesh import Tensor
from .._value_conversion import UNHANDLED, FrameworkBridge, ValueBridge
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
from ..types import Value
from . import (
    NumpyArray,
    _stack_leaf,  # pyright: ignore[reportPrivateUsage]
    _unstack_leaf,  # pyright: ignore[reportPrivateUsage]
    ensure_available,
)

if TYPE_CHECKING:
    from typing import TypeAlias

    import numpy as np

    import rlmesh.realtime

    Part: TypeAlias = rlmesh.realtime.Part[np.ndarray[Any, Any]]
    Tick: TypeAlias = rlmesh.realtime.Tick[np.ndarray[Any, Any]]
    Step: TypeAlias = rlmesh.realtime.Step[np.ndarray[Any, Any]]
else:
    Part = _Part
    Tick = _Tick
    Step = _Step


def _view(tensor: Tensor) -> NumpyArray:
    import numpy as np

    return cast("NumpyArray", np.asarray(tensor))


def _encode(value: object) -> object:
    dtype = getattr(value, "dtype", None)
    if dtype is not None and not getattr(dtype, "isnative", True):
        return cast("NumpyArray", value).astype(dtype.newbyteorder("="))
    return UNHANDLED


class _Views(FrameworkBridge):
    """The realtime bridge: views out, and arrays in as the extension reads them."""

    _ndarray: type | None = None

    def encode(self, value: object) -> Value:
        ndarray = self._ndarray
        if ndarray is None:
            self.ensure_available()
            import numpy as np

            ndarray = self._ndarray = np.ndarray
        # The extension reads a native-order array over the buffer protocol: skip the tree walk.
        if type(value) is ndarray and cast("NumpyArray", value).dtype.isnative:
            return cast("Value", value)
        return super().encode(value)


_values: ValueBridge = _Views(
    name="numpy",
    ensure_available=ensure_available,
    decode_leaf=_view,
    encode_leaf=_encode,
    stack_leaf=_stack_leaf,
    unstack_leaf=_unstack_leaf,
)


class Robot(_Robot[NumpyArray]):
    """A :class:`rlmesh.realtime.Robot` whose commands are NumPy arrays."""

    _bridge: ClassVar[ValueBridge] = _values


class Controller(_Controller[NumpyArray]):
    """A :class:`rlmesh.realtime.Controller` whose ``predict`` works in NumPy arrays."""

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
