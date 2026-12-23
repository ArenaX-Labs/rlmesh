"""A sandbox start that is cut short leaves no container, whenever Docker answers."""

from __future__ import annotations

import atexit
import os
import select
import signal
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
import rlmesh
from rlmesh._sandbox import _docker, _sources
from rlmesh._sandbox import session as sandbox

# `run` reports that it was asked, then answers only once the gate opens. `rm` reports the
# container it was given next to the ones that exist.
_STAND_IN = """#!/bin/sh
cd "$STAND_IN" || exit 9
case "$1" in
  image) echo sha256:1 ;;
  run)
    while [ "$1" != --name ]; do shift; done
    echo asked > asked
    read -r code < gate
    echo "$2" >> exist
    echo "id-of-$2"
    exit "$code" ;;
  rm) echo "$*:" $(cat exist) > removed ;;
esac
"""


class StandIn:
    def __init__(self, home: Path) -> None:
        self.home = home
        for name in ("asked", "gate", "removed"):
            os.mkfifo(home / name)
        self._fds = {
            name: os.open(home / name, os.O_RDWR)
            for name in ("asked", "gate", "removed")
        }

    def answer(self, status: int = 0) -> None:
        os.write(self._fds["gate"], f"{status}\n".encode())

    def next(self, event: str) -> str:
        ready, _, _ = select.select([self._fds[event]], [], [], 30)
        assert ready, f"docker never reported {event!r}"
        return os.read(self._fds[event], 4096).decode().strip()

    def removed(self) -> str:
        """The first container removed once it existed; a removal may also come before that."""
        while True:
            for report in self.next("removed").splitlines():
                command, _, exist = report.partition(":")
                name = command.removeprefix("rm -f ")
                if name in exist.split():
                    return name

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)


@pytest.fixture
def docker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[StandIn]:
    program = tmp_path / "docker"
    program.write_text(_STAND_IN)
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("STAND_IN", str(tmp_path))
    monkeypatch.setattr(_docker, "DOCKER", _docker.Docker())
    stand_in = StandIn(tmp_path)
    yield stand_in
    stand_in.close()


def _start() -> sandbox.SandboxInfo:
    return sandbox.start_prebuilt_container(
        "sim:1", requested_source="sim:1", name="env", binding={}
    )


@pytest.fixture(params=[True, False], ids=["shell", "no shell"])
def has_shell(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> bool:
    monkeypatch.setattr(_docker, "_HAS_SHELL", request.param)
    return request.param


@pytest.mark.usefixtures("has_shell")
def test_a_container_that_starts_after_the_limit_is_removed(
    docker: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_sources, "DOCKER_RUN_TIMEOUT_SECONDS", 0.0)

    with pytest.raises(
        RuntimeError, match="waited 0s for Docker to start a container of 'sim:1'"
    ):
        _start()

    docker.answer()
    assert docker.removed().startswith("rlmesh-sandbox-env-")


@pytest.mark.parametrize(
    ("ending", "has_shell"),
    [(signal.SIGINT, True), (signal.SIGKILL, True), (signal.SIGINT, False)],
)
def test_a_container_that_starts_after_its_program_was_stopped_is_removed(
    docker: StandIn, ending: signal.Signals, has_shell: bool
) -> None:
    start = (
        "import rlmesh; from rlmesh._sandbox import _docker; "
        f"_docker._HAS_SHELL = {has_shell}; rlmesh.SandboxEnv('docker://sim:1')"
    )
    program = subprocess.Popen(
        [sys.executable, "-c", start],
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.default_int_handler),
    )
    assert docker.next("asked") == "asked"

    os.killpg(program.pid, ending)
    if has_shell:
        program.wait(30)
    docker.answer()
    assert docker.removed()
    _, stderr = program.communicate(timeout=30)
    assert program.returncode == -ending, stderr


@pytest.mark.usefixtures("has_shell")
def test_a_started_container_stays_and_a_failed_one_is_removed(docker: StandIn) -> None:
    docker.answer()
    kept = _start().container_id.removeprefix("id-of-")

    docker.answer(125)
    with pytest.raises(RuntimeError, match=r"failed to start prebuilt container \(125"):
        _start()

    assert docker.removed() != kept


def test_a_ctrl_c_just_after_the_start_was_confirmed_removes_the_container(
    docker: StandIn, has_shell: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    module, name = (os, "write") if has_shell else (atexit, "unregister")
    confirm = getattr(module, name)

    def interrupted(*args: object) -> None:
        confirm(*args)
        signal.raise_signal(signal.SIGINT)

    docker.answer()
    with monkeypatch.context() as patched, pytest.raises(KeyboardInterrupt):
        patched.setattr(module, name, interrupted)
        _start()

    assert docker.removed()


def test_without_a_shell_a_docker_that_never_answers_does_not_hold_the_program(
    docker: StandIn,
) -> None:
    start = (
        "import rlmesh; from rlmesh._sandbox import _docker, _sources; "
        "_docker._HAS_SHELL = False; _docker._LAST_WAIT_SECONDS = 0; "
        "_sources.DOCKER_RUN_TIMEOUT_SECONDS = 0; "
        "rlmesh.SandboxEnv('docker://sim:1')"
    )
    ended = subprocess.run(
        [sys.executable, "-c", start], capture_output=True, text=True, timeout=30
    )

    assert "waited 0s for Docker" in ended.stderr
    docker.answer()


def test_a_removal_is_out_of_the_terminals_reach(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    program, group = tmp_path / "docker", tmp_path / "group"
    program.write_text(f"#!/bin/sh\nps -o pgid= -p $$ > {group}\n")
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    ours = _docker.Docker()

    ours.discard("c1").wait()
    assert int(group.read_text()) != os.getpgrp()

    group.unlink()
    ours.stop(container_id="c1", kill=True)
    assert int(group.read_text()) != os.getpgrp()


def test_a_built_container_that_fails_to_start_is_removed(docker: StandIn) -> None:
    docker.answer(125)
    with pytest.raises(RuntimeError, match="docker run failed"):
        rlmesh.SandboxEnv("gym://CartPole-v1")

    assert docker.removed()
