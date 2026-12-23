from __future__ import annotations

import atexit
import os
import shutil
import socket
import tempfile
from collections.abc import Iterator

import pytest

if "RLMESH_RUNTIME_DIR" not in os.environ:
    _runtime_dir = tempfile.mkdtemp(prefix="rlmesh-test-runtime-")
    atexit.register(shutil.rmtree, _runtime_dir, ignore_errors=True)
    os.environ["RLMESH_RUNTIME_DIR"] = _runtime_dir


EXPECTED_SKIPS = (
    "test:python:mujoco",
    "POSIX",
    "SIGINT",
    "SIGTERM",
    "network namespaces",
    "repository checkout",
    "numpy >=",
    "torch >=",
    " lacks ",
)


def pytest_sessionfinish(session: pytest.Session) -> None:
    if os.environ.get("RLMESH_STRICT_SKIPS") != "1":
        return
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    skipped = reporter.stats.get("skipped", []) if reporter else []
    unexpected = [
        r for r in skipped if not any(s in str(r.longrepr) for s in EXPECTED_SKIPS)
    ]
    if unexpected:
        reporter.write_line("")
        reporter.write_sep("=", "skips not in EXPECTED_SKIPS (RLMESH_STRICT_SKIPS=1)")
        for report in unexpected:
            reporter.write_line(f"{report.nodeid}: {report.longrepr[-1]}")
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.fixture(autouse=True)
def _restore_environ() -> Iterator[None]:
    saved = dict(os.environ)
    yield
    for key in os.environ.keys() - saved.keys():
        del os.environ[key]
    for key, value in saved.items():
        if os.environ.get(key) != value:
            os.environ[key] = value


@pytest.fixture
def session_port() -> int:
    """A port free when returned, not held: only for a number a process needs before it hosts.

    Everywhere else host on ``":0"`` and read the bound address back.
    """
    for _ in range(64):
        with (
            socket.socket() as tcp,
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp,
        ):
            tcp.bind(("127.0.0.1", 0))
            port = int(tcp.getsockname()[1])
            try:
                udp.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("no free local port")
