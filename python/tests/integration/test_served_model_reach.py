from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from live_support import wait_until

_MODEL_SERVER = textwrap.dedent(
    """
    import socket, sys, threading
    import rlmesh

    address = sys.argv[1]

    def pipe(a, b):
        try:
            while data := a.recv(65536):
                b.sendall(data)
        except OSError:
            pass
        finally:
            for s in (a, b):
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def relay(path, port):
        listener = socket.socket(socket.AF_UNIX)
        listener.bind(path)
        listener.listen()
        while True:
            peer, _ = listener.accept()
            try:
                host = socket.create_connection(("127.0.0.1", port))
            except OSError:
                peer.close()
                continue
            threading.Thread(target=pipe, args=(peer, host), daemon=True).start()
            threading.Thread(target=pipe, args=(host, peer), daemon=True).start()

    if len(sys.argv) > 2:
        port = int(address.rsplit(":", 1)[1])
        threading.Thread(
            target=relay, args=(f"{sys.argv[2]}/session", port), daemon=True
        ).start()
    model = rlmesh.Model(lambda obs: 1)
    threading.Thread(target=lambda: (sys.stdin.read(), model.close()), daemon=True).start()
    model.serve(address, name="model")
    """
)


class ThreeStepEnv:
    def __init__(self) -> None:
        from rlmesh import spaces

        self.observation_space = spaces.Discrete(4)
        self.action_space = spaces.Discrete(2)
        self.steps = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[int, dict[str, object]]:
        _ = seed, options
        self.steps = 0
        return 0, {}

    def step(self, action: object) -> tuple[int, float, bool, bool, dict[str, object]]:
        self.steps += 1
        return self.steps, 1.0, self.steps >= 3, False, {}

    def close(self) -> None:
        return None


@contextmanager
def _model_process(argv: list[str], **env: str) -> Iterator[None]:
    process = subprocess.Popen(argv, stdin=subprocess.PIPE, env={**os.environ, **env})
    try:
        yield
    finally:
        assert process.stdin is not None
        process.stdin.close()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


_PUBLISH = textwrap.dedent(
    """
    import socket, sys, threading

    def pipe(a, b):
        try:
            while data := a.recv(65536):
                b.sendall(data)
        except OSError:
            pass
        finally:
            for s in (a, b):
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def accept(listener, path):
        while True:
            peer, _ = listener.accept()
            inside = socket.socket(socket.AF_UNIX)
            try:
                inside.connect(path)
            except OSError:
                peer.close()
                inside.close()
                continue
            threading.Thread(target=pipe, args=(peer, inside), daemon=True).start()
            threading.Thread(target=pipe, args=(inside, peer), daemon=True).start()

    relay = sys.argv[1]
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    threading.Thread(
        target=accept, args=(listener, f"{relay}/session"), daemon=True
    ).start()
    print(listener.getsockname()[1], flush=True)
    sys.stdin.read()
    """
)


@contextmanager
def _published(relay: Path) -> Iterator[int]:
    script = relay / "publish.py"
    script.write_text(_PUBLISH)
    process = subprocess.Popen(
        [sys.executable, str(script), str(relay)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        yield int(process.stdout.readline())
    finally:
        assert process.stdin is not None
        process.stdin.close()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def _need_namespaces() -> None:
    if sys.platform == "linux" and shutil.which("unshare") is not None:
        probe = subprocess.run(
            ["unshare", "-rn", "ip", "link", "set", "lo", "up"],
            capture_output=True,
            check=False,
        )
        if probe.returncode == 0:
            return
    if os.environ.get("RLMESH_REQUIRE_NETNS") == "1":
        pytest.fail(
            "no unprivileged network namespaces, and RLMESH_REQUIRE_NETNS=1 needs them; on Ubuntu, "
            "sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0 allows them"
        )
    pytest.skip("no unprivileged network namespaces")


def test_a_model_in_another_process_drives_a_local_env_by_its_address_alone(
    tmp_path: Path,
) -> None:
    import json

    import rlmesh

    script = tmp_path / "serve_model.py"
    script.write_text(_MODEL_SERVER)
    ready = tmp_path / "ready.json"
    with _model_process(
        [sys.executable, str(script), ":0"], RLMESH_READY_FILE=str(ready)
    ):
        wait_until("the model to serve", ready.exists)
        port = json.loads(ready.read_text(encoding="utf-8"))["port"]
        result = rlmesh.Model(f"127.0.0.1:{port}/model").run(ThreeStepEnv(), episodes=2)
    assert result.total_steps == 6


def test_a_model_that_cannot_reach_its_driver_drives_a_local_env(
    tmp_path: Path,
) -> None:
    _need_namespaces()
    import rlmesh

    script = tmp_path / "serve_model.py"
    script.write_text(_MODEL_SERVER)
    from rlmesh.launch import launch_identity

    identity, key = launch_identity()
    model = _model_process(
        [
            "unshare",
            "-rn",
            "sh",
            "-c",
            'ip link set lo up && exec "$0" "$@"',
            sys.executable,
            str(script),
            "127.0.0.1:20000",
            str(tmp_path),
        ],
        RLMESH_HOST_IDENTITY=identity,
    )
    with model, _published(tmp_path) as port:
        address = f"127.0.0.1:{port}#{key}/model"
        result = rlmesh.Model(address).run(ThreeStepEnv(), episodes=2)
        assert result.total_steps == 6
        server = rlmesh.EnvServer(ThreeStepEnv(), "127.0.0.1:0/elsewhere/env")
        server.start()
        try:
            served = rlmesh.Model(address).run(server.address, episodes=1)
            assert served.total_steps == 3
        finally:
            server.shutdown()
