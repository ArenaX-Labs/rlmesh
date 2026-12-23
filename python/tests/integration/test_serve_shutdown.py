from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import final

import gymnasium  # noqa: F401
import numpy  # noqa: F401
import pytest
from live_support import wait_until

pytestmark = pytest.mark.skipif(
    not hasattr(signal, "SIGTERM") or sys.platform == "win32", reason="POSIX signals"
)

SERVED = textwrap.dedent(
    """
    import os
    import time

    import gymnasium as gym
    import numpy as np
    import rlmesh.numpy
    from rlmesh import EnvFactory


    def slow():
        time.sleep(float(os.environ["SLOW"]))


    class SlowEnv(gym.Env):
        observation_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        action_space = gym.spaces.Discrete(2)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros(2, np.float32), {}

        def step(self, action):
            with open(os.environ["MARKS"], "a") as marks:
                marks.write("step\\n")
            slow()
            return np.zeros(2, np.float32), 1.0, False, False, {}

        def close(self):
            with open(os.environ["MARKS"], "a") as marks:
                marks.write("closed\\n")


    class Env(EnvFactory):
        def make(self, **kwargs):
            return SlowEnv()


    class Policy(rlmesh.numpy.Model):
        def predict(self, observation):
            with open(os.environ["MARKS"], "a") as marks:
                marks.write("predict\\n")
            slow()
            return 0
    """
)

STOPPED_BY_A_HANDLER = textwrap.dedent(
    """
    import os
    import signal

    import rlmesh


    class Env:
        observation_space = action_space = rlmesh.spaces.Discrete(2)

        def reset(self, *, seed=None, options=None):
            return 0, {}

        def step(self, action):
            return 0, 0.0, False, False, {}

        def close(self):
            print("closed", flush=True)


    def stop(*_):
        server.shutdown()
        print("waited", server.wait(), flush=True)


    server = rlmesh.EnvServer(Env(), ":0/env")
    signal.signal(signal.SIGUSR1, stop)
    rlmesh._rlmesh.set_ready_hook(lambda _: os.kill(os.getpid(), signal.SIGUSR1))
    server.serve()
    print("served", server.wait(), flush=True)
    """
)

DRIVER = textwrap.dedent(
    """
    import sys

    import rlmesh
    from served import SlowEnv

    kind, address = sys.argv[1], sys.argv[2]
    try:
        if kind == "env":
            env = rlmesh.RemoteEnv(address, connect_timeout_seconds=30)
            env.reset(seed=0)
            while True:
                env.step(0)
        else:
            rlmesh.numpy.Model(address).run(SlowEnv(), seeds=[0])
    except Exception as exc:
        print(f"DRIVER {type(exc).__name__}: {exc}", flush=True)
    """
)


def served_at(lines: list[str]) -> str:
    """The ``host:port`` a serving line names."""
    line = next(line for line in lines if "RLMesh serving" in line)
    return line.split(" on ", 1)[1].split("#", 1)[0]


@final
class Served:
    def __init__(self, tmp: Path, kind: str, slow: float) -> None:
        from rlmesh import launch

        _ = (tmp / "served.py").write_text(SERVED, encoding="utf-8")
        _ = (tmp / "driver.py").write_text(DRIVER, encoding="utf-8")
        self.marks = tmp / "marks"
        self.marks.touch()
        identity, _ = launch.launch_identity()
        name = "env" if kind == "env" else "model"
        env = {
            **os.environ,
            "PYTHONPATH": str(tmp),
            "MARKS": str(self.marks),
            "SLOW": str(slow),
            "RLMESH_STATE_DIR": str(tmp / "state"),
        }
        target = ["--env", "served:Env"] if kind == "env" else ["served:Policy"]
        self.server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "rlmesh.serve",
                "--address",
                "127.0.0.1:0",
                *target,
            ],
            cwd=tmp,
            env={**env, "RLMESH_HOST_IDENTITY": identity},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.server_out: list[str] = []
        threading.Thread(target=self._read, daemon=True).start()
        self._wait(lambda: any("RLMesh serving" in line for line in self.server_out))
        address = launch.launched_address(identity, served_at(self.server_out), name)
        self.driver = subprocess.Popen(
            [sys.executable, str(tmp / "driver.py"), kind, address],
            cwd=tmp,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        call = "step" if kind == "env" else "predict"
        self._wait(lambda: call in self.marks.read_text(encoding="utf-8"))

    def _read(self) -> None:
        assert self.server.stdout is not None
        for line in self.server.stdout:
            self.server_out.append(line)

    def _wait(self, ready: Callable[[], bool], timeout: float = 60) -> None:
        try:
            wait_until(
                "the server",
                lambda: ready() or self.server.poll() is not None,
                lambda: "".join(self.server_out),
                timeout=timeout,
                interval=0.05,
            )
        except AssertionError:
            self.close()
            raise
        if not ready():
            self.close()
            pytest.fail("".join(self.server_out))

    def _pending(self, signum: int) -> bool:
        try:
            status = Path(f"/proc/{self.server.pid}/status").read_text(encoding="ascii")
        except OSError:
            return False
        masks = (line.split()[1] for line in status.splitlines() if "Pnd:" in line)
        return any(int(mask, 16) >> (signum - 1) & 1 for mask in masks)

    def stop(self, signum: int, times: int = 1) -> int:
        """Send ``signum`` ``times`` times, each once the last was delivered."""
        for sent in range(times):
            if sent:
                # A signal counts once the server's handler has run, which nothing outside shows.
                time.sleep(0.3)
            self.server.send_signal(signum)
            if sys.platform.startswith("linux"):
                wait_until("the signal delivered", lambda: not self._pending(signum))
        # Shorter than the server's 15 s finalize join and the 60 s call.
        return self.server.wait(timeout=10)

    def driver_error(self) -> str:
        out, _ = self.driver.communicate(timeout=30)
        return out

    def close(self) -> None:
        for proc in (self.server, self.driver):
            if proc.poll() is None:
                proc.kill()
                _ = proc.wait()


@pytest.mark.parametrize("kind", ["env", "model"])
def test_sigterm_drains_the_call_in_progress_then_exits_zero(
    tmp_path: Path, kind: str
) -> None:
    served = Served(tmp_path, kind, slow=1.5)
    try:
        code = served.stop(signal.SIGTERM)
        assert code == 0, served.server_out
        if kind == "env":
            assert served.marks.read_text(encoding="utf-8").endswith("closed\n")
        error = served.driver_error()
        assert "went away" in error and "timed out" not in error, error
    finally:
        served.close()


@pytest.mark.parametrize("kind", ["env", "model"])
def test_a_second_sigterm_ends_a_call_that_will_not_return(
    tmp_path: Path, kind: str
) -> None:
    served = Served(tmp_path, kind, slow=60)
    try:
        assert served.stop(signal.SIGTERM, times=2) == -signal.SIGTERM
        assert "went away" in served.driver_error()
    finally:
        served.close()


def test_a_second_ctrl_c_ends_a_model_call_that_will_not_return(tmp_path: Path) -> None:
    served = Served(tmp_path, "model", slow=60)
    try:
        assert served.stop(signal.SIGINT, times=2) == -signal.SIGINT
    finally:
        served.close()


def test_a_signal_handler_that_stops_the_serve_it_interrupts_and_waits_returns() -> (
    None
):
    ended = subprocess.run(
        [sys.executable, "-c", STOPPED_BY_A_HANDLER],
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert ended.returncode == 0, ended.stderr
    assert ended.stdout.split("\n")[:3] == ["waited True", "closed", "served True"]
