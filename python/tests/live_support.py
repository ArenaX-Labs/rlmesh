from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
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


@contextmanager
def served_model(model: Any, name: str = "policy", **options: Any) -> Iterator[str]:
    from rlmesh._rlmesh import set_ready_hook

    ports: list[int] = []
    thread = threading.Thread(
        target=model.serve, args=("127.0.0.1:0",), kwargs={"name": name, **options}
    )

    def hear(ready: Any) -> None:
        if ready["kind"] == "model":
            ports.append(ready["port"])

    set_ready_hook(hear)
    try:
        thread.start()
        wait_until("the model to serve", lambda: ports or not thread.is_alive())
        assert ports, "the model stopped before it served"
        yield f"127.0.0.1:{ports[0]}/{name}"
    finally:
        set_ready_hook(None)
        model.close()
        thread.join(10)
        assert not thread.is_alive()


class NoViewer:
    """A viewer that shows nothing and asks for nothing."""

    def feed(self, **_: Any) -> None:
        pass

    def pace(self) -> float:
        return 0.0

    def consume_skip(self) -> bool:
        return False

    def quit_requested(self) -> bool:
        return False

    def close(self, *, hold: bool = True) -> None:
        pass


class ServedProcess:
    """``python -m rlmesh.serve`` in ``folder``, once it serves or has ended; then ``address`` is empty."""

    def __init__(self, folder: Path, *args: str, env: dict[str, str]) -> None:
        from rlmesh.launch import launch_identity, launched_address

        identity, _ = launch_identity()
        self.files = Path(tempfile.mkdtemp(prefix="served-", dir=folder))
        self.ready, self.log = self.files / "ready.json", self.files / "log"
        with self.log.open("w") as log:
            self.process = subprocess.Popen(
                [sys.executable, "-m", "rlmesh.serve", *args],
                cwd=folder,
                env={
                    **env,
                    "RLMESH_HOST_IDENTITY": identity,
                    "RLMESH_ADDRESS": "127.0.0.1:0",
                    "RLMESH_READY_FILE": str(self.ready),
                },
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        self.address = ""
        try:
            self.wait_until("the server to be ready", self.ready.exists)
        except BaseException:
            self.kill()
            raise
        if self.ready.exists():
            at = json.loads(self.ready.read_text(encoding="utf-8"))
            self.address = launched_address(
                identity, f"127.0.0.1:{at['port']}", at["participant"]
            )

    def wait_until(self, what: str, done: Callable[[], object]) -> None:
        """Returns as well when the process ends."""
        wait_until(
            what,
            lambda: done() or self.process.poll() is not None,
            self.output,
            timeout=60,
            interval=0.05,
        )

    def output(self) -> str:
        return self.log.read_text(encoding="utf-8")

    def kill(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
