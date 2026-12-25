"""Recording a robot's session to MCAP, and reading a recording back."""

from __future__ import annotations

import os
from types import TracebackType
from typing import TYPE_CHECKING, Any

from .._rlmesh import V2Recorder
from .._robots._host import (
    Host,
    _address,  # pyright: ignore[reportPrivateUsage]
    _close_leaving,  # pyright: ignore[reportPrivateUsage]
)

if TYPE_CHECKING:
    from typing_extensions import Self


class SessionRecorder:
    """Records a session to an MCAP file, until :meth:`close`.

    It holds every robot's streams (``/{robot}/{path}``), what the edges dispatched (``.../_applied``)
    and were sent (``.../_chunks``), who held the robot (``/_session/authority``, ``/_session/bindings``)
    and the host's health. A stream that a model reads at ``latest@R`` is recorded at the rate it is
    published.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        session: Host | str,
        name: str = "recorder",
        timeout: float = 10.0,
    ) -> None:
        self._native = V2Recorder(_address(session), os.fspath(path), name, timeout)
        self.stats: dict[str, Any] | None = None

    @property
    def path(self) -> str:
        """The MCAP file."""
        return self._native.path

    def close(self) -> dict[str, Any] | None:
        """Finish the file; returns ``messages``, ``channels``, ``bytes`` (also kept in ``stats``)."""
        stats = self._native.close()
        if stats is not None:
            self.stats = stats
        return self.stats

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        _close_leaving(self.close, exc)


def read_recording(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a recording back.

    ``topics`` has each topic's ``schema``, ``messages``, ``undecodable`` count and whether its times
    only go up; ``leases`` lists every lease change in order.
    """
    return V2Recorder.read(os.fspath(path))
