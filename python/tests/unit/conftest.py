from __future__ import annotations

import subprocess
from collections.abc import Callable, Mapping
from typing import NoReturn

import pytest
from rlmesh._sandbox import _docker


class _NoDocker:
    def __getattr__(self, name: str) -> Callable[..., NoReturn]:
        if name.startswith("__"):
            raise AttributeError(name)

        def denied(*_args: object, **_kwargs: object) -> NoReturn:
            pytest.fail(f"a unit test reached Docker ({name}); use fake_docker")

        return denied


class FakeDocker:
    def __init__(self) -> None:
        self.on_path = True
        self.replies: dict[
            tuple[str, ...], subprocess.CompletedProcess[str] | BaseException
        ] = {}
        self.runs: list[list[str]] = []
        self.start_reply: dict[str, str] = {
            "requested_source": "gym://CartPole-v1",
            "resolved_source": "gym://CartPole-v1",
            "address": "127.0.0.1:40000/env",
            "container_id": "container-1",
        }
        self.started: list[dict[str, object]] = []
        self.stops: list[tuple[str, bool]] = []
        self.stop_failures: list[BaseException] = []
        self.reaps = 0
        self.port = 40000
        self.identity = ("secret", "k")
        self.accepts: Callable[[tuple[str, int]], bool] = lambda _base: True
        self.answers_v1: Callable[[tuple[str, int]], bool] = lambda _base: False

    def reply(
        self,
        *prefix: str,
        returncode: int = 0,
        stdout: str = "",
        stderr: str = "",
        raises: BaseException | None = None,
    ) -> None:
        self.replies[prefix] = (
            raises
            if raises is not None
            else subprocess.CompletedProcess(list(prefix), returncode, stdout, stderr)
        )

    def available(self) -> bool:
        return self.on_path

    def run(
        self, cmd: list[str], *, timeout: float, env: Mapping[str, str] | None
    ) -> subprocess.CompletedProcess[str]:
        self.runs.append(cmd)
        for prefix in sorted(self.replies, key=len, reverse=True):
            if tuple(cmd[: len(prefix)]) == prefix:
                reply = self.replies[prefix]
                if isinstance(reply, BaseException):
                    raise reply
                return reply
        raise AssertionError(f"unexpected docker call: {cmd}")

    def start(
        self, cmd: list[str], *, name: str, timeout: float, env: Mapping[str, str]
    ) -> subprocess.CompletedProcess[str]:
        assert cmd[cmd.index("--name") + 1] == name
        return self.run(cmd, timeout=timeout, env=env)

    def start_build(self, source: str, **options: object) -> dict[str, str]:
        self.started.append({"source": source, **options})
        return self.start_reply

    def stop(self, *, container_id: str, kill: bool = False) -> None:
        self.stops.append((container_id, kill))
        if self.stop_failures:
            raise self.stop_failures.pop(0)

    def reap_orphans(self) -> None:
        self.reaps += 1

    def session_port(self) -> int:
        return self.port

    def host_identity(self) -> tuple[str, str]:
        return self.identity


@pytest.fixture(autouse=True)
def _no_docker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_docker, "DOCKER", _NoDocker())


@pytest.fixture
def fake_docker(monkeypatch: pytest.MonkeyPatch) -> FakeDocker:
    fake = FakeDocker()
    monkeypatch.setattr(_docker, "DOCKER", fake)
    return fake
