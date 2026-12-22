from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from live_support import wait_until

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX processes")

_HERE = Path(__file__).parent


class Served:
    def __init__(self, proc: subprocess.Popen[str], address: str, log: Path) -> None:
        self.proc = proc
        self.address = address
        self.log = log

    def output(self) -> str:
        return self.log.read_text()


@pytest.fixture
def serve(tmp_path: Path) -> Iterator[Any]:
    started: list[Served] = []
    temp = tmp_path / "temp"
    temp.mkdir()

    def start(
        lanes: int,
        mode: str | None,
        target: str = "Factory",
        extra: dict[str, str] | None = None,
        **make: object,
    ) -> Served:
        ready = tmp_path / f"ready-{len(started)}.json"
        log = tmp_path / f"serve-{len(started)}.log"
        from rlmesh.launch import launch_identity, launched_address

        identity, _ = launch_identity()
        env = (
            {k: v for k, v in os.environ.items() if not k.startswith("RLMESH_")}
            | {
                "PYTHONPATH": os.pathsep.join([str(_HERE), *sys.path]),
                "RLMESH_HOST_IDENTITY": identity,
                "RLMESH_ADDRESS": "127.0.0.1:0",
                "RLMESH_READY_FILE": str(ready),
                "RLMESH_NUM_ENVS": str(lanes),
                "RLMESH_MAKE_KWARGS": json.dumps(make),
                "TMPDIR": str(temp),
            }
            | (extra or {})
        )
        if mode is not None:
            env["RLMESH_LANE_MODE"] = mode
        proc = subprocess.Popen(
            [sys.executable, "-m", "rlmesh.serve", "--env", f"lane_toy:{target}"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=log.open("w"),
            text=True,
        )
        served = Served(proc, "", log)
        started.append(served)
        wait_until(
            "the server to be ready or exit",
            lambda: ready.exists() or proc.poll() is not None,
            served.output,
            timeout=60,
            interval=0.05,
        )
        if not ready.exists():
            return served
        port = json.loads(ready.read_text())["port"]
        served.address = launched_address(identity, f"127.0.0.1:{port}", "env")
        return served

    yield start
    for served in started:
        if served.proc.poll() is None:
            served.proc.kill()
        served.proc.wait()


def _client(address: str) -> Any:
    import rlmesh.numpy as rlmesh_numpy

    return rlmesh_numpy.RemoteVectorEnv(address)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _lane_pids(client: Any) -> list[int]:
    _, info = client.reset(seed=[1, 2])
    return [lane["pid"] for lane in info["final_info"]]


def _wait_gone(pids: list[int]) -> None:
    wait_until(
        f"lane processes {pids} to exit",
        lambda: not any(_alive(pid) for pid in pids),
        timeout=20,
    )


def _observe(served: Served) -> dict[str, Any]:
    client = _client(served.address)
    seen: dict[str, Any] = {
        "contract": client.env_contract.to_dict(),
        "metadata": client.metadata,
        "spaces": (repr(client.single_observation_space), repr(client.action_space)),
        "render_mode": client.render_mode,
    }
    _, info = client.reset(seed=[11, 12], options={"trial_index": 4})
    seen["reset"] = [
        {k: v for k, v in lane.items() if k != "pid"} for lane in info["final_info"]
    ]
    seen["reset_pids"] = [lane["pid"] for lane in info["final_info"]]
    _, _, _, _, info = client.step(np.array([0, 1]))
    lanes = info["final_info"]
    seen["step_keys"] = [sorted(lane) for lane in lanes]
    seen["pair"] = [lane["pair"] for lane in lanes]
    seen["spans"] = [(lane["started"], lane["ended"]) for lane in lanes]
    seen["render"] = client.render(env_index=0)
    with pytest.raises(ValueError) as raised:
        client.step(np.array([2, 0]))
    seen["error"] = (type(raised.value).__mro__[:2], str(raised.value))
    client.close()
    return seen


def test_process_lanes_serve_what_thread_lanes_serve_in_parallel(serve: Any) -> None:
    threads = serve(2, "thread")
    processes = serve(2, "process")
    on_threads, on_processes = _observe(threads), _observe(processes)

    for key in ("contract", "metadata", "spaces", "render_mode", "reset", "step_keys"):
        assert on_threads[key] == on_processes[key], key
    assert on_threads["pair"] == on_processes["pair"] == [[1, 2], [1, 2]]
    assert np.array_equal(on_threads["render"], on_processes["render"])
    assert on_threads["error"] == on_processes["error"]
    assert on_processes["reset"] == [
        {"seed": 11, "options": {"trial_index": 4}},
        {"seed": 12, "options": {"trial_index": 4}},
    ]
    assert set(on_threads["reset_pids"]) == {threads.proc.pid}
    assert len(set(on_processes["reset_pids"])) == 2
    assert processes.proc.pid not in on_processes["reset_pids"]

    (a_start, a_end), (b_start, b_end) = on_processes["spans"]
    assert a_start < b_end and b_start < a_end, "process lanes stepped in turn"

    assert "2 lanes on threads" in threads.output()
    assert "2 lanes in 2 processes" in processes.output()


def test_process_lanes_run_a_driver_to_completion(serve: Any) -> None:
    import rlmesh.numpy as rlmesh_numpy

    served = serve(2, "process", work=1000)
    result = rlmesh_numpy.Model(lambda _obs: 0)._run_local_for_episodes(
        served.address, episodes=4, seeds=[11, 12, 13, 14]
    )
    assert len(result["episodes"]) == 4


def test_a_lane_whose_process_dies_stops_the_endpoint(serve: Any) -> None:
    import threading

    served = serve(2, "process", work=200_000_000)
    client = _client(served.address)
    pids = _lane_pids(client)
    started = time.monotonic()
    threading.Timer(0.3, os.kill, (pids[1], signal.SIGKILL)).start()
    with pytest.raises(
        Exception, match="lane 1: its environment process was killed by signal 9"
    ):
        client.step(np.array([0, 0]))
    assert served.proc.wait(30) == 1
    assert time.monotonic() - started < 30
    assert "RLMesh stopped: lane 1" in served.output()
    _wait_gone(pids)


@pytest.mark.parametrize("ending", [signal.SIGTERM, signal.SIGKILL])
def test_no_lane_process_outlives_the_server(
    serve: Any, ending: int, tmp_path: Path
) -> None:
    served = serve(2, "process", work=1000)
    pids = _lane_pids(_client(served.address))
    served.proc.send_signal(ending)
    served.proc.wait(30)
    _wait_gone(pids)
    if ending == signal.SIGTERM or not sys.platform.startswith("linux"):
        assert not list((tmp_path / "temp").glob("rlmesh-lanes-*"))


def test_a_lane_that_fails_to_start_fails_the_server(serve: Any) -> None:
    served = serve(2, "process", fail=True)
    assert served.proc.wait(60) == 1
    output = served.output()
    assert "make was told to fail" in output
    assert "before the server was ready" in output


def test_a_lane_that_dies_before_the_server_listens_is_the_error(
    serve: Any, tmp_path: Path
) -> None:
    alive = tmp_path / "alive"
    os.mkfifo(alive)
    served = serve(
        2, "process", "DiesBeforeServing", extra={"LANE_TOY_ALIVE": str(alive)}
    )
    assert served.proc.wait(60) == 1
    output = served.output()
    assert output.splitlines()[-1].endswith(
        "its environment process was killed by signal 9, as the kernel does when "
        "memory runs out"
    ), output
    assert "panic" not in output.lower(), output


def test_one_lane_serves_in_this_process(serve: Any) -> None:
    import rlmesh.numpy as rlmesh_numpy

    served = serve(1, "process")
    _, info = rlmesh_numpy.RemoteEnv(served.address).reset(seed=1)
    assert info["pid"] == served.proc.pid
    assert "lanes" not in served.output()


def test_an_undeclared_env_runs_its_lanes_in_processes_and_2026_10_is_refused(
    serve: Any,
) -> None:
    undeclared = serve(2, None)
    assert len(set(_lane_pids(_client(undeclared.address)))) == 2
    assert "2 lanes in 2 processes" in undeclared.output()
    renamed = serve(2, None, "DeclaresProvisionalName")
    assert renamed.proc.wait(60) != 0
    assert "declare 2026.12" in renamed.output()


def test_prepare_finishes_once_before_any_lane_process_runs_its_own(
    serve: Any, tmp_path: Path
) -> None:
    log = tmp_path / "prepare.log"
    served = serve(2, "process", extra={"LANE_TOY_PREPARE_LOG": str(log)}, work=1000)
    pids = _lane_pids(_client(served.address))
    calls = [line.split() for line in log.read_text().splitlines()]
    assert [int(pid) for pid, _, _ in calls].count(served.proc.pid) == 1
    assert sorted(
        int(pid) for pid, _, _ in calls if int(pid) != served.proc.pid
    ) == sorted(pids)
    parent_end = next(
        float(end) for pid, _, end in calls if int(pid) == served.proc.pid
    )
    assert all(
        float(start) >= parent_end
        for pid, start, _ in calls
        if int(pid) != served.proc.pid
    )


def test_an_env_error_from_a_live_lane_returns_promptly(serve: Any) -> None:
    served = serve(2, "process", work=1000)
    client = _client(served.address)
    client.reset(seed=[1, 2])
    started = time.monotonic()
    with pytest.raises(ValueError, match="action 2 is refused"):
        client.step(np.array([2, 0]))
    assert time.monotonic() - started < 10, "before the 15 s lane finalize wait"


def _raised(served: Served, actions: list[int]) -> tuple[list[str], str]:
    client = _client(served.address)
    client.reset(seed=[1, 2])
    with pytest.raises(Exception) as raised:
        client.step(np.array(actions))
    client.close()
    return [cls.__name__ for cls in type(raised.value).__mro__], str(raised.value)


@pytest.mark.parametrize(
    "actions", [[2, 0], [3, 0], [4, 4]], ids=["builtin", "custom", "recoverable"]
)
def test_a_process_lane_raises_what_a_thread_lane_raises(
    serve: Any, actions: list[int]
) -> None:
    on_threads = _raised(serve(2, "thread", work=1000), actions)
    on_processes = _raised(serve(2, "process", work=1000), actions)
    assert on_processes == on_threads
    assert on_processes[1].count("failed: ") <= 1, on_processes[1]


def test_a_supervisor_stopping_the_server_and_its_lanes_is_a_clean_stop(
    serve: Any,
) -> None:
    served = serve(2, "process", work=1000)
    pids = _lane_pids(_client(served.address))
    for pid in pids:
        os.kill(pid, signal.SIGTERM)
    _wait_gone(pids)
    served.proc.send_signal(signal.SIGTERM)
    assert served.proc.wait(30) == 0, served.output()
    assert "RLMesh stopped" not in served.output()


def test_a_command_line_target_a_child_can_resolve_again_runs_in_processes(
    serve: Any,
) -> None:
    served = serve(2, None, "instance", work=1000)
    assert len(set(_lane_pids(_client(served.address)))) == 2
    assert "2 lanes in 2 processes" in served.output()


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_each_lane_renders_its_own_env(serve: Any, mode: str) -> None:
    client = _client(serve(3, mode, target="FilmedFactory").address)
    try:

        def frames() -> list[tuple[int, ...]]:
            shown = [client.render(env_index=lane) for lane in range(3)]
            return [tuple(int(v) for v in frame[0, 0]) for frame in shown]

        client.reset(seed=[11, 12, 13])
        assert frames() == [(11, 0, 0), (12, 0, 0), (13, 0, 0)]
        client.step(np.array([0, 1, 0]))
        assert frames() == [(11, 1, 0), (12, 1, 1), (13, 1, 0)]
        with pytest.raises(Exception, match="out of range"):
            client.render(env_index=3)
    finally:
        client.close()
