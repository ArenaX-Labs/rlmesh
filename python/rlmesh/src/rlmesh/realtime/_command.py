"""How a part is commanded, and what it does when no one commands it."""

from __future__ import annotations

import enum
import re
from collections.abc import Sequence
from typing import ClassVar

_IDENTIFIER = re.compile(r"[a-z][a-z0-9_]{0,63}")


class Command(enum.Enum):
    """How a part is commanded: the mode a robot's part takes and a controller's action sends.

    Each kind takes its own modes:

    ==========================  ======================================
    Kind                        Modes
    ==========================  ======================================
    ``Joints``, ``Hand``        ``POSITION``, ``VELOCITY``, ``TORQUE``
    ``Gripper``                 ``POSITION``
    ``Wrench``                  ``WRENCH``
    ``Pose``                    ``ABSOLUTE``, ``DELTA``
    ``Switch``, ``Value``       ``SET``
    ``Velocity``                ``VELOCITY``
    ``Custom``                  any, or a name of your own (``"go"``)
    ==========================  ======================================
    """

    POSITION = "position"
    VELOCITY = "velocity"
    TORQUE = "torque"
    WRENCH = "wrench"
    ABSOLUTE = "absolute"
    DELTA = "delta"
    SET = "set"

    def __repr__(self) -> str:
        return f"Command.{self.name}"


def command_mode(owner: str, value: object, modes: Sequence[Command]) -> Command:
    """``value`` as one of ``modes``; the error names ``owner`` and its modes."""
    named = [repr(mode) for mode in modes]
    listed = named[0] if len(named) == 1 else f"{', '.join(named[:-1])} or {named[-1]}"
    if not isinstance(value, Command):
        raise TypeError(f"command must be a Command ({listed}), not {value!r}")
    if value not in modes:
        raise ValueError(f"{owner} takes command {listed}, not {value!r}")
    return value


class Safe:
    """What a commanded part does when no one is commanding it.

    ``Safe.STOP`` and ``Safe.HOLD`` are the common behaviours. Any other is
    one the robot's own firmware implements: ``Safe.custom("park")``. RLMesh
    passes the name to the robot and does not interpret it.
    """

    STOP: ClassVar[Safe]
    HOLD: ClassVar[Safe]

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        if not _IDENTIFIER.fullmatch(name):
            raise ValueError(
                f"safe behaviour {name!r}: 1 to 64 characters of [a-z][a-z0-9_]*"
            )
        self.name = name

    @classmethod
    def custom(cls, name: str) -> Safe:
        """A behaviour the robot's firmware implements, by ``name``."""
        if name in ("stop", "hold"):
            raise ValueError(f"{name!r} is built in: use Safe.{name.upper()}")
        return cls(name)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Safe) and other.name == self.name

    def __hash__(self) -> int:
        return hash(self.name)

    def __repr__(self) -> str:
        if self.name in ("stop", "hold"):
            return f"Safe.{self.name.upper()}"
        return f"Safe.custom({self.name!r})"


Safe.STOP = Safe("stop")
Safe.HOLD = Safe("hold")
