"""Start a session host in another process and dial it.

A process that serves in a container is reachable from outside only under keys its launcher
gave it: make an identity, pass it in ``RLMESH_HOST_IDENTITY``, and dial the address its key
forms. ``rlmesh host-identity`` does the same from a shell.

The identity is a secret: pass it through the environment, never argv, and keep it out of logs.
The keyed address is a credential too: whoever holds it can join the session.
"""

from __future__ import annotations

from ._rlmesh import identity_key as _identity_key
from ._rlmesh import launch_identity as _launch_identity
from ._rlmesh import launched_address as _launched_address

__all__ = ["HOST_IDENTITY_VAR", "identity_key", "launch_identity", "launched_address"]

HOST_IDENTITY_VAR = "RLMESH_HOST_IDENTITY"


def launch_identity() -> tuple[str, str]:
    """Fresh host keys: ``(identity, key)``, the secret for the host and the key of its address."""
    return _launch_identity()


def identity_key(identity: str) -> str:
    """The address key of ``identity``. Text that is none raises ``ValueError``, which does not repeat it."""
    return _identity_key(identity)


def launched_address(
    identity: str, session: str, participant: str | None = None
) -> str:
    """The keyed address of a session on a host run under ``identity``.

    ``session`` is ``host:port`` or ``host:port/session``; ``participant`` adds an env's or a
    model's name to it.
    """
    return _launched_address(identity, session, participant)
