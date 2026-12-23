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
    deadline = time.monotonic() + timeout
    while not done():
        if time.monotonic() > deadline:
            raise AssertionError(
                f"timed out after {timeout:g}s waiting for {what} {context()}".rstrip()
            )
        time.sleep(interval)


def participant(session: str, name: str) -> str:
    # Without the key: a loopback host keeps it in the runtime directory, where a dial finds it.
    return f"{session.partition('#')[0].rstrip('/')}/{name}"


def session_of(address: str) -> str:
    return address.rsplit("/", 1)[0]


def free_base() -> str:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{probe.getsockname()[1]}"


@contextmanager
def served_model(model: Any, name: str = "policy", **options: Any) -> Iterator[str]:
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
