from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from typing import final

import gymnasium  # noqa: F401
import pytest
from live_support import wait_until

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")

SERVED = textwrap.dedent(
    """
    import gymnasium as gym
    from rlmesh import EnvFactory


    class Env(EnvFactory):
        def make(self, **kwargs):
            return gym.make("CartPole-v1")
    """
)

HOST = textwrap.dedent(
    """
    import sys

    from rlmesh.realtime import Host

    host = Host(":0")
    print("RLMesh hosting on", host.address, flush=True)
    sys.stdin.read()
    """
)


@final
class _Process:
    """A child process, ready once it prints a line holding ``ready``."""

    def __init__(self, tmp: Path, argv: list[str], ready: str) -> None:
        env = {
            **os.environ,
            "PYTHONPATH": str(tmp),
            "RLMESH_STATE_DIR": str(tmp / "state"),
            "RLMESH_ENV_OVER_SESSION": "1",
        }
        self.ready = ready
        self.process = subprocess.Popen(
            [sys.executable, *argv],
            cwd=tmp,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.log: list[str] = []
        threading.Thread(target=self._read, daemon=True).start()
        try:
            wait_until(
                f"the child to print {ready!r}",
                lambda: self.at() or self.process.poll() is not None,
                interval=0.05,
            )
        finally:
            if not self.at():
                self.stop()
                pytest.fail("".join(self.log))

    def at(self) -> str | None:
        """What follows `` on `` in its ready line, once printed."""
        line = next((line for line in self.log if self.ready in line), None)
        return line and line.split(" on ", 1)[1].strip()

    def _read(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self.log.append(line)

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
            _ = self.process.wait(timeout=20)


def _host_and_joined(tmp: Path) -> tuple[_Process, _Process, str]:
    _ = (tmp / "served.py").write_text(SERVED, encoding="utf-8")
    _ = (tmp / "host.py").write_text(HOST, encoding="utf-8")
    host = _Process(tmp, ["host.py"], "RLMesh hosting")
    address = host.at()
    assert address is not None
    try:
        joined = _Process(
            tmp,
            ["-m", "rlmesh.serve", "--address", address, "--env", "served:Env"],
            "RLMesh serving",
        )
    except BaseException:
        host.stop()
        raise
    return host, joined, address.split("#", 1)[0]


def test_an_env_joined_to_a_session_exits_with_a_connection_error_when_its_host_is_lost(
    tmp_path: Path,
) -> None:
    host, joined, at = _host_and_joined(tmp_path)
    try:
        host.stop()
        status = joined.process.wait(timeout=30)
    finally:
        joined.stop()
        host.stop()
    log = "".join(joined.log)
    assert status == 1, log
    assert "ConnectionError" in log, log
    assert f"lost the session host at {at}; this server stopped because of it" in log, (
        log
    )


def test_an_env_joined_to_a_session_stopped_by_a_signal_exits_cleanly(
    tmp_path: Path,
) -> None:
    host, joined, _ = _host_and_joined(tmp_path)
    try:
        joined.process.send_signal(signal.SIGTERM)
        status = joined.process.wait(timeout=30)
    finally:
        joined.stop()
        host.stop()
    log = "".join(joined.log)
    assert status == 0, log
    assert "lost the session host" not in log, log
