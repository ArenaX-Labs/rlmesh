"""``rlmesh.realtime`` with Torch tensors (Experimental).

Import ``realtime`` from here to work in Torch tensors::

    from rlmesh.torch import realtime
    from rlmesh.torch.realtime import Command, Safe, actions, inputs, parts

Every name in :mod:`rlmesh.realtime` is here. :class:`Robot`,
:class:`Controller` and :func:`drive` hand values out as Torch tensors on
the CPU. Each tensor shares the runtime's buffer, so nothing is copied.
Torch cannot mark a tensor read-only, and a write changes the value for
every reader. Call ``clone()`` on a tensor before you write to it.
``publish`` and ``predict`` take Torch tensors on any device, with or
without ``requires_grad``, and everything :mod:`rlmesh.realtime` takes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, cast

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
    TorchTensor,
    _encode_leaf,  # pyright: ignore[reportPrivateUsage]
    _stack_leaf,  # pyright: ignore[reportPrivateUsage]
    _unstack_leaf,  # pyright: ignore[reportPrivateUsage]
    as_tensor,
    ensure_available,
    from_tensor,
)

if TYPE_CHECKING:
    from typing import TypeAlias

    import torch

    import rlmesh.realtime

    Part: TypeAlias = rlmesh.realtime.Part[torch.Tensor]
    Tick: TypeAlias = rlmesh.realtime.Tick[torch.Tensor]
    Step: TypeAlias = rlmesh.realtime.Step[torch.Tensor]
else:
    Part = _Part
    Tick = _Tick
    Step = _Step


def _view(tensor: Tensor) -> TorchTensor:
    return as_tensor(tensor)


def _encode(value: object) -> object:
    import torch

    # `from_tensor` hands a 0-d tensor back as a Python number, which would lose its dtype.
    if isinstance(value, torch.Tensor) and value.ndim == 0:
        return cast("Tensor", from_tensor(value.reshape(1))).reshape([])
    return _encode_leaf(value)


_values: ValueBridge = FrameworkBridge(
    name="torch",
    ensure_available=ensure_available,
    decode_leaf=_view,
    encode_leaf=_encode,
    stack_leaf=_stack_leaf,
    unstack_leaf=_unstack_leaf,
)


class Robot(_Robot[TorchTensor]):
    """A :class:`rlmesh.realtime.Robot` whose commands are Torch tensors."""

    _bridge: ClassVar[ValueBridge] = _values


class Controller(_Controller[TorchTensor]):
    """A :class:`rlmesh.realtime.Controller` whose ``predict`` works in Torch tensors."""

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
