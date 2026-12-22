"""Recording a session to MCAP, and reading a recording back."""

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
    """An MCAP recording of the session, attached as an observer.

    Records every robot's streams (``/{robot}/{path}``, with the edge's
    ``/{robot}/{path}/_applied``), every action chunk sent to an edge
    (``/{robot}/{path}/_chunks``), the authority and binding changes
    (``/_session/authority``, ``/_session/bindings``) and the host's health
    (``/_session/health``: every link, edge refusal and observer report),
    each envelope as it travelled. It declares no delivery contract: a stream a model reads at
    ``latest@R`` is recorded at the rate it is published. Use it as a
    context manager, or :meth:`close` to finish the file.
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
    """Read a recording back: messages per topic, time ordering, the lease timeline.

    ``topics`` maps each topic to its ``schema``, ``messages``,
    ``log_time_monotonic``, ``publish_time_monotonic`` and ``undecodable``
    count; ``leases`` lists every lease change (``part``, ``holder``,
    ``priority``, ``token``) in order.
    """
    return V2Recorder.read(os.fspath(path))
