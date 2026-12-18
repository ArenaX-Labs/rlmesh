from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[2] / "bench"
WARMUP, STEPS, ATTEMPTS = 10, 60, 3

# Bytes a step may allocate in each process: (server, client), each the highest of ten quiet runs
# plus twice its rise over their median, at least 1 KiB. A ratchet: lower a budget when a change
# saves bytes; raising one is a decision. The cameras and vector budgets carry the pair channel's
# fixed per-call cost: the request kept for a retry and the call's cancellation registration.
BUDGETS = {
    "small": (39_228, 62_568),
    "image_640x480": (964_713, 2_797_170),
    "cameras_2x256x256": (445_246, 1_252_237),
    "vector_16x64": (130_843, 113_850),
}

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or platform.libc_ver()[0] != "glibc",
    reason=f"the allocation counter preloads over glibc's malloc, so it runs on Linux with glibc, "
    f"not on {platform.system()}; the Rust check (crates/rlmesh/tests/step_allocations.rs) still runs here",
)


@pytest.fixture(scope="module")
def counter(tmp_path_factory: pytest.TempPathFactory) -> Path:
    compiler = shutil.which("cc")
    assert compiler, "cc is needed to build the allocation counter"
    library = tmp_path_factory.mktemp("counter") / "count_allocations.so"
    subprocess.run(
        [
            compiler,
            "-O2",
            "-shared",
            "-fPIC",
            "-o",
            str(library),
            str(BENCH / "count_allocations.c"),
        ],
        check=True,
    )
    return library


def stepped(workload: str, counter: Path, logs: Path) -> dict[str, int]:
    env = {**os.environ, "LD_PRELOAD": str(counter), "PYTHONMALLOC": "malloc"}
    program = [sys.executable, str(BENCH / "env_step.py")]
    window = ["--warmup", str(WARMUP), "--steps", str(STEPS)]
    log = logs / "server.log"
    with open(log, "w") as errors:
        server = subprocess.Popen(
            [*program, "serve", workload, *window],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
        )
    assert server.stdin is not None and server.stdout is not None
    try:
        address = server.stdout.readline().strip()
        assert address, f"the server printed no address:\n{log.read_text()}"
        driven = subprocess.run(
            [*program, "drive", workload, address, *window],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert driven.returncode == 0, driven.stderr
    finally:
        server.stdin.close()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
    return json.loads(driven.stdout.splitlines()[-1])


@pytest.mark.parametrize("workload", sorted(BUDGETS))
def test_a_step_allocates_within_its_budget_on_each_side(
    workload: str, counter: Path, tmp_path: Path
) -> None:
    server_budget, client_budget = BUDGETS[workload]
    server, client = 1 << 62, 1 << 62
    # A busy machine only adds bytes and a copy is in every attempt, so the least of a few
    # attempts is the figure.
    for _ in range(ATTEMPTS):
        result = stepped(workload, counter, tmp_path)
        assert result["server_bytes"] >= 0 and result["client_bytes"] >= 0, (
            "the allocation counter was not loaded"
        )
        server = min(server, result["server_bytes"])
        client = min(client, result["client_bytes"])
        if server <= server_budget and client <= client_budget:
            break
    assert server <= server_budget and client <= client_budget, (
        f"{workload}: the server allocated {server} B a step (budget {server_budget}), "
        f"the client {client} B (budget {client_budget})"
    )
