"""Waiting on a condition, and serving a model at a loopback port of its own."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

WAIT = 30.0


def wait_until(
    what: str,
    done: Callable[[], object],
    context: Callable[[], object] = lambda: "",
    *,
    timeout: float = WAIT,
    interval: float = 0.01,
) -> None:
    """Return once ``done()`` is truthy; fail naming ``what`` after ``timeout`` seconds."""
    deadline = time.monotonic() + timeout
    while not done():
        if time.monotonic() > deadline:
            raise AssertionError(
                f"timed out after {timeout:g}s waiting for {what} {context()}".rstrip()
            )
        time.sleep(interval)


def participant(session: str, name: str) -> str:
    """The address of participant ``name`` in the session at ``session``, key dropped.

    A loopback host keeps its key in the runtime directory, so a dial on this
    machine needs none.
    """
    return f"{session.partition('#')[0].rstrip('/')}/{name}"


def session_of(address: str) -> str:
    """The session part of the participant address ``address``, key kept."""
    return address.rsplit("/", 1)[0]


def free_base() -> str:
    """A loopback ``host:port`` nothing listens on yet.

    A server listening there keeps its key in the runtime directory, so a dial
    on this machine needs none.
    """
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{probe.getsockname()[1]}"


@contextmanager
def served_model(model: Any, name: str = "policy", **options: Any) -> Iterator[str]:
    """Serve ``model`` as ``name`` at a loopback port of its own, and yield its address."""
    base = free_base()
    thread = threading.Thread(
        target=model.serve, args=(base,), kwargs={"name": name, **options}
    )
    thread.start()
    try:
        yield f"{base}/{name}"
    finally:
        model.close()
        thread.join(10)
        assert not thread.is_alive()
