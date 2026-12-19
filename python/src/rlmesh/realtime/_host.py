"""The session host, and the addresses participants join it at."""

from __future__ import annotations

import enum
import logging
from collections.abc import Callable
from types import TracebackType
from typing import TYPE_CHECKING, Literal, cast

from .._client._endpoint import redact_address
from .._rlmesh import V2Host
from .results import HostLink

if TYPE_CHECKING:
    from typing_extensions import Self

_log = logging.getLogger("rlmesh.realtime")


def _close_leaving(close: Callable[[], object], exc: BaseException | None) -> None:
    """Close on leaving a ``with`` block; an exception already in flight stays the one raised."""
    if exc is None:
        close()
        return
    try:
        close()
    except Exception as failed:
        _log.warning("closing after %s also failed: %s", type(exc).__name__, failed)


class BoardData(enum.Enum):
    """How a host carries boards' realtime parts (``rlmesh host --board-data``)."""

    #: Over the host's datagram path, UDP on its own port number, back to TCP while
    #: that path is broken. The default.
    UDP = "udp"
    #: Over the session's TCP links: no UDP socket. For a sandbox or network
    #: that forbids UDP.
    TCP = "tcp"
    #: Over the datagram path only, for measuring it: never back to TCP.
    UDP_ONLY = "udp-only"


class Host:
    """The session at ``address`` (``[host/][session]``), by the hosting rule.

    ``":0"``, the default, hosts a session in this process on an OS-assigned
    port; an address without a host joins the local host on port 7447, or
    hosts the session here when nothing listens there. Participants
    (robots, controllers, operators) connect to its ``address``, in this
    process or another. Use it as a context manager, or ``close()``.

    It listens on loopback only: an address on another interface is refused
    unless ``insecure=True`` (sessions other machines join are ``rlmesh host``'s).
    On loopback every link presents the password the address's key derives;
    a host bound beyond it gates no link, and only the handshake admits. It
    signs every sample and command but does not encrypt them; ``rlmesh host``
    encrypts beyond loopback.

    ``board_data`` is how a session hosted here carries boards' realtime
    parts (:class:`BoardData` or its value, ``"tcp"``); ``None`` takes
    ``RLMESH_BOARD_DATA`` from the environment, else ``udp``, so one
    variable sets it for every host a process starts for itself.
    """

    def __init__(
        self,
        address: str = ":0",
        *,
        lease_grace_ms: int = 250,
        insecure: bool = False,
        board_data: BoardData | Literal["udp", "tcp", "udp-only"] | None = None,
    ) -> None:
        if isinstance(board_data, BoardData):
            board_data = board_data.value
        self._native: V2Host = V2Host(address, lease_grace_ms, insecure, board_data)

    @property
    def address(self) -> str:
        """``{ip}:{port}[/{session}]#{key}``: what participants connect to.

        The key is a credential (its holder attaches as device ``local``):
        pass the address to the processes you mean to join, not to logs.
        """
        return self._native.address

    def __repr__(self) -> str:
        return f"Host({redact_address(self.address)!r})"

    def health(self) -> list[HostLink]:
        """Each participant's link as this host measured it, about once a second.

        Dicts of ``participant``, ``heartbeats``, ``rtt_ms``,
        ``last_heartbeat_ms``, ``data_path`` (a robot's realtime parts:
        ``"tcp"`` or ``"udp"``), ``chunks_accepted``, ``chunk_timing`` (per
        commanded part, by ``robot:path``: ``received``, ``accepted``,
        ``lost``, ``late_ms``, ``late_max_ms``, ``gap_max_ms``, as in
        :meth:`Part.edge_stats`), ``datagram_board`` / ``datagram_host``
        (each end of a board's datagram path, or ``None``), ``path_time``
        (a robot offered the datagram path: ``udp_s`` and ``tcp_s`` its
        realtime parts rode each path since it attached, and the host's
        ``fallbacks`` and ``returns`` between them; else ``None``) and
        ``datagram_relay`` (how long the host took to relay its chunks,
        subscriber to socket: ``ms``, counts in buckets ``[0, 1)``,
        ``[1, 2)``, ``[2, 4)`` ... ``[64, inf)`` ms, and ``max_ms``; else
        ``None``). Empty for a session another process hosts.
        """
        return cast("list[HostLink]", self._native.health())

    def close(self) -> None:
        """Stop the host."""
        self._native.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        _close_leaving(self.close, exc)


def _address(session: Host | str) -> str:  # pyright: ignore[reportUnusedFunction]
    return session.address if isinstance(session, Host) else session


def _participant(session: str, name: str) -> str:  # pyright: ignore[reportUnusedFunction]
    """The address of participant ``name`` in the session at ``session``."""
    base, mark, key = session.partition("#")
    base = base.rstrip("/")
    return f"{base}/{name}{mark}{key}" if base else f"{name}{mark}{key}"
