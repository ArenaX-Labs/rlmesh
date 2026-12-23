"""The one way the sandbox reaches Docker, its native helpers and the network."""

from __future__ import annotations

import atexit
import contextlib
import os
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import Mapping
from typing import Any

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

#: Keeps the terminal's Ctrl-C from a command: the Windows way, then the POSIX one.
_OUT_OF_REACH: dict[str, Any] = {
    "creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
    "start_new_session": True,
}

#: How long a program that ends without a shell waits for Docker, to remove a container it gave up.
_LAST_WAIT_SECONDS = 10.0

#: Whether there is a shell to guard a start; Windows has none.
_HAS_SHELL = os.name == "posix" and shutil.which("sh") is not None

#: Runs its arguments, then leaves a shell that removes the container named by ``$0`` unless it reads
#: a line from stdin. Stdin ends without one when the caller gave up or its process ended.
_GUARDED_RUN = """\
exec 3<&0
"$@" </dev/null 3<&-
status=$?
(read -r keep <&3 || exec docker rm -f "$0") >/dev/null 2>&1 &
exit $status
"""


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

    def start(
        self, cmd: list[str], *, name: str, timeout: float, env: Mapping[str, str]
    ) -> subprocess.CompletedProcess[str]:
        """Run ``cmd``, a ``docker run -d`` that names its container ``name``.

        The container stays only if this returns with exit status 0. When it
        fails, or a timeout, a Ctrl-C or the end of this process cuts it short,
        the container is removed as soon as ``docker run`` has ended. That runs
        in a session of its own, so the terminal's Ctrl-C does not reach it.

        Without a shell, a thread of this process removes the container, and
        the process waits up to 10 seconds for it at its end.
        """
        if not _HAS_SHELL:
            return self._start_unguarded(cmd, name=name, timeout=timeout, env=env)
        held, hold = os.pipe()
        try:
            try:
                guard = subprocess.Popen(
                    ["sh", "-c", _GUARDED_RUN, name, *cmd],
                    stdin=held,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env={**os.environ, **env},
                    **_OUT_OF_REACH,
                )
            finally:
                os.close(held)
            try:
                stdout, stderr = guard.communicate(timeout=timeout)
            except BaseException:
                threading.Thread(target=guard.wait, daemon=True).start()
                raise
            if guard.returncode == 0:
                with contextlib.suppress(BrokenPipeError):
                    os.write(hold, b"\n")
        finally:
            os.close(hold)
        return subprocess.CompletedProcess(cmd, guard.returncode, stdout, stderr)

    def _start_unguarded(
        self, cmd: list[str], *, name: str, timeout: float, env: Mapping[str, str]
    ) -> subprocess.CompletedProcess[str]:
        answered, decided = threading.Event(), threading.Event()
        ran: list[subprocess.CompletedProcess[str] | Exception] = []
        kept = False

        def run() -> None:
            try:
                ran.append(
                    subprocess.run(
                        cmd,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        check=False,
                        env={**os.environ, **env},
                        **_OUT_OF_REACH,
                    )
                )
            except Exception as exc:
                ran.append(exc)
            answered.set()
            decided.wait()
            if not kept:
                self.discard(name).wait()

        # The whole run is on the thread, since a Ctrl-C interrupts only this one.
        runner = threading.Thread(target=run, name="rlmesh-docker-run", daemon=True)

        def last_wait() -> None:
            decided.set()
            if runner.is_alive():
                runner.join(_LAST_WAIT_SECONDS)

        atexit.register(last_wait)
        try:
            runner.start()
            deadline = time.monotonic() + timeout
            # In short waits: on Windows a Ctrl-C does not interrupt one.
            while not answered.wait(0.1):
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(cmd, timeout)
            result = ran[0]
            if isinstance(result, Exception):
                raise result
            kept = result.returncode == 0
            atexit.unregister(last_wait)
            return result
        finally:
            try:
                decided.set()
            finally:
                # Again, since a Ctrl-C can end the first before it took effect.
                decided.set()

    def discard(self, name: str) -> subprocess.Popen[Any]:
        """Start removing container ``name``, out of the reach of a second Ctrl-C."""
        return subprocess.Popen(
            ["docker", "rm", "-f", name],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            **_OUT_OF_REACH,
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
