from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import final

import pytest

pytest.importorskip("gymnasium")
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")

SERVED = textwrap.dedent(
    """
    import gymnasium as gym
    import rlmesh.numpy
    from rlmesh import EnvFactory


    class Env(EnvFactory):
        def make(self, **kwargs):
            return gym.make("CartPole-v1")


    class Policy(rlmesh.numpy.Model):
        def predict(self, observation):
            return 0
    """
)

TARGETS = {"env": ["--env", "served:Env"], "model": ["served:Policy"]}


@final
class _Served:
    def __init__(
        self, tmp: Path, kind: str, address: str, identity: str | None = None
    ) -> None:
        env = {
            **os.environ,
            "PYTHONPATH": str(tmp),
            "RLMESH_STATE_DIR": str(tmp / "state"),
        }
        if identity is not None:
            env["RLMESH_HOST_IDENTITY"] = identity
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "rlmesh.serve",
                "--address",
                address,
                *TARGETS[kind],
            ],
            cwd=tmp,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.log: list[str] = []
        threading.Thread(target=self._read, daemon=True).start()
        deadline = time.monotonic() + 60
        while not any("RLMesh serving" in line for line in self.log):
            if self.process.poll() is not None or time.monotonic() > deadline:
                self.stop()
                pytest.fail("".join(self.log))
            time.sleep(0.05)

    def _read(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self.log.append(line)

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
            _ = self.process.wait(timeout=20)


def _host_and_joined(tmp: Path, host_kind: str) -> tuple[_Served, _Served, int]:
    from rlmesh import launch
    from rlmesh._rlmesh import sandbox_session_port

    _ = (tmp / "served.py").write_text(SERVED, encoding="utf-8")
    identity, _ = launch.launch_identity()
    port = sandbox_session_port()
    host = _Served(tmp, host_kind, f"127.0.0.1:{port}", identity)
    joined_kind = "model" if host_kind == "env" else "env"
    try:
        joined = _Served(
            tmp, joined_kind, launch.launched_address(identity, f"127.0.0.1:{port}")
        )
    except BaseException:
        host.stop()
        raise
    return host, joined, port


@pytest.mark.parametrize("host_kind", ["env", "model"])
def test_a_joined_server_exits_with_a_connection_error_when_its_host_is_lost(
    tmp_path: Path, host_kind: str
) -> None:
    host, joined, port = _host_and_joined(tmp_path, host_kind)
    try:
        host.stop()
        status = joined.process.wait(timeout=30)
    finally:
        joined.stop()
        host.stop()
    log = "".join(joined.log)
    assert status == 1, log
    assert "ConnectionError" in log, log
    assert (
        f"lost the session host at 127.0.0.1:{port}; this server stopped because of it"
        in log
    ), log


@pytest.mark.parametrize("host_kind", ["env", "model"])
def test_a_joined_server_stopped_by_a_signal_exits_cleanly(
    tmp_path: Path, host_kind: str
) -> None:
    host, joined, _ = _host_and_joined(tmp_path, host_kind)
    try:
        joined.process.send_signal(signal.SIGTERM)
        status = joined.process.wait(timeout=30)
    finally:
        joined.stop()
        host.stop()
    log = "".join(joined.log)
    assert status == 0, log
    assert "lost the session host" not in log, log
