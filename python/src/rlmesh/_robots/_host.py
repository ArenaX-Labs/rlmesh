from __future__ import annotations

import enum
import logging
from collections.abc import Callable
from types import TracebackType
from typing import TYPE_CHECKING, Literal, cast

from .._client._endpoint import redact_address
from .._rlmesh import V2Host
from ..types import HostLink

if TYPE_CHECKING:
    from typing_extensions import Self

_log = logging.getLogger("rlmesh.robots")


def _close_leaving(close: Callable[[], object], exc: BaseException | None) -> None:
    """An exception already in flight stays the one raised."""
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
    """A session at ``address`` (``[host/][session]``), for robots, models and operators to join.

    ``":0"``, the default, hosts one in this process on a free port. An address without a host joins
    the local host on port 7447, or hosts the session here when nothing listens there.

    It listens on loopback only: another interface needs ``insecure=True``, and then it gates no link
    and only the handshake admits. It signs every sample and command but does not encrypt them.
    For other machines use ``rlmesh host``, which encrypts.

    ``board_data`` is a :class:`BoardData` or its value; ``None`` follows ``RLMESH_BOARD_DATA``, else
    ``udp``.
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

        The key is a credential (its holder attaches as device ``local``): pass the address to the
        processes you mean to join, not to logs.
        """
        return self._native.address

    def __repr__(self) -> str:
        return f"Host({redact_address(self.address)!r})"

    def health(self) -> list[HostLink]:
        """Each participant's link as this host measured it, about once a second.

        Dicts as :class:`rlmesh.types.HostLink`; ``chunk_timing`` counts as :meth:`Part.edge_stats` does.
        ``datagram_board``, ``datagram_host``, ``path_time`` and ``datagram_relay`` are ``None`` without a
        datagram path. Empty for a session another process hosts.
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
