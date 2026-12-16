"""The one way the sandbox reaches Docker, its native helpers and the network."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
from collections.abc import Mapping

from .._rlmesh import (
    sandbox_host_identity,
    sandbox_reap_orphans,
    sandbox_session_port,
    sandbox_start_env,
    sandbox_stop_env,
)

#: HTTP/2 preface plus an empty SETTINGS frame; a v1 (gRPC) server answers with SETTINGS.
_H2_PREFACE = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n" + bytes([0, 0, 0, 4, 0, 0, 0, 0, 0])
_H2_SETTINGS = 0x04


class Docker:
    """The Docker CLI, the native sandbox calls and the container port probes."""

    start_build = staticmethod(sandbox_start_env)
    stop = staticmethod(sandbox_stop_env)
    reap_orphans = staticmethod(sandbox_reap_orphans)
    session_port = staticmethod(sandbox_session_port)
    host_identity = staticmethod(sandbox_host_identity)

    def available(self) -> bool:
        """Whether the Docker CLI is on ``PATH``."""
        return shutil.which("docker") is not None

    def run(
        self, cmd: list[str], *, timeout: float, env: Mapping[str, str] | None
    ) -> subprocess.CompletedProcess[str]:
        """Run a Docker CLI command, its environment extended by ``env``."""
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
            env=None if env is None else {**os.environ, **env},
        )

    def accepts(self, base: tuple[str, int]) -> bool:
        """Whether something listens at ``base``."""
        try:
            with socket.create_connection(base, timeout=0.5):
                return True
        except OSError:
            return False

    def answers_v1(self, base: tuple[str, int]) -> bool:
        """Whether the server at ``base`` answers an HTTP/2 preface with SETTINGS."""
        try:
            with socket.create_connection(base, timeout=0.5) as conn:
                conn.sendall(_H2_PREFACE)
                head = conn.recv(9)
        except OSError:
            return False
        return len(head) == 9 and head[3] == _H2_SETTINGS


DOCKER = Docker()
