"""The fixed-rate timer of a robot's control loop."""

from __future__ import annotations

from .._rlmesh import V2Rate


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
