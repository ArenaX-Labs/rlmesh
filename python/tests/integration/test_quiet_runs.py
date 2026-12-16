from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from live_support import wait_until

pytest.importorskip("gymnasium")
pytest.importorskip("numpy")
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")

SERVED = textwrap.dedent(
    """
    import os
    import time

    import gymnasium as gym
    import numpy as np
    from rlmesh import EnvFactory


    class StepEnv(gym.Env):
        observation_space = gym.spaces.Box(0.0, 100.0, (1,), np.float32)
        action_space = gym.spaces.Discrete(2)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.t = 0
            return np.zeros(1, np.float32), {}

        def step(self, action):
            self.t += 1
            if os.environ.get("STEP_MARK"):
                open(os.environ["STEP_MARK"], "a").close()
            time.sleep(float(os.environ.get("STEP_SECONDS", "0")))
            return np.full(1, self.t, np.float32), 1.0, False, self.t >= 3, {}


    class Env(EnvFactory):
        def make(self, **kwargs):
            return StepEnv()
    """
)

LOCAL_RUN = textwrap.dedent(
    """
    import rlmesh.numpy
    from served import StepEnv

    result = rlmesh.numpy.Model(lambda observation: 0).run(StepEnv(), episodes=2)
    print(f"DONE {len(result.episodes)}", flush=True)
    """
)

RUN_THEN_SHUTDOWN = textwrap.dedent(
    """
    import rlmesh.numpy
    from served import StepEnv

    for _ in range(5):
        server = rlmesh.EnvServer(StepEnv(), ":0/env")
        server.start()
        rlmesh.numpy.Model(lambda observation: 0).run(server.address, episodes=1)
        server.shutdown()
    print("DONE", flush=True)
    """
)

DRIVER = textwrap.dedent(
    """
    import sys

    import rlmesh

    try:
        env = rlmesh.RemoteEnv(sys.argv[1], connect_timeout_seconds=30)
        for episode in range(int(sys.argv[2])):
            env.reset(seed=episode)
            print("EPISODE", flush=True)
            done = False
            while not done:
                _, _, terminated, truncated, _ = env.step(0)
                done = terminated or truncated
        env.close()
        print("DONE", flush=True)
    except KeyboardInterrupt:
        print("INTERRUPTED", flush=True)
    """
)

NOISE = re.compile(r"\b(WARN|ERROR)\b|Warning:|\.cargo/registry|panicked at")


def _quiet(output: str) -> None:
    noisy = [line for line in output.splitlines() if NOISE.search(line)]
    assert noisy == [], output


def _environment(tmp: Path) -> dict[str, str]:
    environment = {
        **os.environ,
        "PYTHONPATH": str(tmp),
        "RLMESH_STATE_DIR": str(tmp / "state"),
    }
    environment.pop("RUST_LOG", None)
    return environment


@pytest.fixture
def project(tmp_path: Path) -> Path:
    _ = (tmp_path / "served.py").write_text(SERVED, encoding="utf-8")
    _ = (tmp_path / "local_run.py").write_text(LOCAL_RUN, encoding="utf-8")
    _ = (tmp_path / "driver.py").write_text(DRIVER, encoding="utf-8")
    _ = (tmp_path / "run_then_shutdown.py").write_text(
        RUN_THEN_SHUTDOWN, encoding="utf-8"
    )
    return tmp_path


def test_a_local_run_is_quiet(project: Path) -> None:
    done = subprocess.run(
        [sys.executable, "local_run.py"],
        cwd=project,
        env=_environment(project),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    output = done.stdout + done.stderr
    assert done.returncode == 0 and "DONE 2" in output, output
    _quiet(output)


def test_shutting_down_an_env_right_after_a_run_on_it_is_quiet(
    project: Path,
) -> None:
    done = subprocess.run(
        [sys.executable, "run_then_shutdown.py"],
        cwd=project,
        env=_environment(project),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    output = done.stdout + done.stderr
    assert done.returncode == 0 and "DONE" in output, output
    _quiet(output)


class _Served:
    def __init__(self, project: Path, step_seconds: float = 0.0) -> None:
        from rlmesh import launch

        identity, _ = launch.launch_identity()
        self.ready = project / "ready" / "env.json"
        self.ready.parent.mkdir()
        self.stepping = project / "stepping"
        self.environment = {
            **_environment(project),
            "STEP_SECONDS": str(step_seconds),
            "STEP_MARK": str(self.stepping),
        }
        self.log = project / "served.log"
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "rlmesh.serve",
                "--env",
                "served:Env",
                "--address",
                "127.0.0.1:0",
            ],
            cwd=project,
            env={
                **self.environment,
                "RLMESH_HOST_IDENTITY": identity,
                "RLMESH_READY_FILE": str(self.ready),
            },
            stdout=self.log.open("w"),
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            wait_until(
                "the env to serve",
                lambda: self.ready.exists() or self.process.poll() is not None,
                interval=0.05,
            )
        finally:
            if not self.ready.exists():
                self.process.kill()
                pytest.fail(self.output())
        port = json.loads(self.ready.read_text(encoding="utf-8"))["port"]
        self.address = launch.launched_address(identity, f"127.0.0.1:{port}", "env")

    def output(self) -> str:
        return self.log.read_text(encoding="utf-8")

    def driver(self, project: Path, episodes: int) -> subprocess.Popen[str]:
        return subprocess.Popen(
            [sys.executable, "driver.py", self.address, str(episodes)],
            cwd=project,
            env=self.environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            assert self.process.wait(timeout=30) == 0, self.output()


def test_a_served_env_and_its_driver_are_quiet_and_ready_says_so(
    project: Path,
) -> None:
    served = _Served(project)
    try:
        ready = json.loads(served.ready.read_text(encoding="utf-8"))
        assert set(ready) == {"kind", "participant", "address", "port", "pid"}
        assert ready["kind"] == "env"
        assert ready["participant"] == "env"
        assert ready["pid"] == served.process.pid
        key = served.address.split("#", 1)[1].split("/", 1)[0]
        assert key not in served.ready.read_text(encoding="utf-8")
        assert "#…/env" in ready["address"]
        assert f"RLMesh serving env on {ready['address']} " in served.output()

        out, _ = served.driver(project, episodes=2).communicate(timeout=120)
        assert "DONE" in out, out + served.output()
        _quiet(out)
    finally:
        served.stop()
    assert not served.ready.exists()
    _quiet(served.output())


def test_ctrl_c_of_a_driver_is_quiet_on_both_sides(project: Path) -> None:
    served = _Served(project, step_seconds=0.2)
    try:
        driver = served.driver(project, episodes=50)
        assert driver.stdout is not None
        assert driver.stdout.readline().strip() == "EPISODE"
        wait_until("the driver to wait on a step", served.stepping.exists)
        driver.send_signal(signal.SIGINT)
        out, _ = driver.communicate(timeout=60)
        assert "INTERRUPTED" in out, out
        _quiet(out)
        out, _ = served.driver(project, episodes=1).communicate(timeout=120)
        assert "DONE" in out, out + served.output()
    finally:
        served.stop()
    _quiet(served.output())
