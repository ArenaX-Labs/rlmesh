"""Who owns a robot's time, and the fixed-rate timer of its control loop."""

from __future__ import annotations

import enum

from .._rlmesh import V2Rate


class Clock(enum.Enum):
    """Who owns a robot's time: the world, or whoever steps it.

    The robot chooses, where it is declared, and says so when it joins the
    session; a controller or env learns it from what it binds to
    (:attr:`Controller.clock`).
    """

    #: The world runs whether anyone acts or not: the robot publishes what
    #: it measures and plays what its edge says is due, at its own rate. A
    #: :class:`Controller` drives it for a ``duration``. The default.
    WALL = "wall"
    #: Time advances one step per call of the robot's ``step()``,
    #: and waits for it: :meth:`Robot.serve` serves the steps. A
    #: :class:`Controller` runs it by ``episodes``, and ``RemoteEnv`` at
    #: :attr:`Robot.address` drives it as a Gymnasium env.
    LOCKSTEP = "lockstep"


class Rate:
    """A fixed-rate loop timer on ``time.monotonic_ns()`` (a robot's control loop).

    :meth:`sleep` waits for the next period with the GIL released; a call
    more than a period late skips the missed periods instead of bursting.
    """

    __slots__ = ("_native",)

    def __init__(self, hz: float) -> None:
        self._native = V2Rate(hz)

    def sleep(self) -> int:
        """Wait for the next period; returns how late this call was, in ns."""
        return self._native.sleep()

    @property
    def missed(self) -> int:
        """Periods skipped so far."""
        return self._native.missed
