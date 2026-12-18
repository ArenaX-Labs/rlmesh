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
WARMUP, STEPS = 10, 40

# Bytes a step may allocate in each process: (server, client). A ratchet: lower a budget when a
# change saves bytes; raising one is a decision.
BUDGETS = {
    "small": (44032, 73728),
    "image_640x480": (1200128, 3491840),
    "cameras_2x256x256": (541696, 1557504),
    "vector_16x64": (77824, 130048),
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


def stepped(workload: str, counter: Path) -> dict[str, int]:
    env = {**os.environ, "LD_PRELOAD": str(counter)}
    program = [sys.executable, str(BENCH / "env_step.py")]
    window = ["--warmup", str(WARMUP), "--steps", str(STEPS)]
    server = subprocess.Popen(
        [*program, "serve", workload, *window],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert server.stdin is not None and server.stdout is not None
    try:
        address = server.stdout.readline().strip()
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
        server.wait(timeout=30)
    return json.loads(driven.stdout.splitlines()[-1])


@pytest.mark.parametrize("workload", sorted(BUDGETS))
def test_a_step_allocates_within_its_budget_on_each_side(
    workload: str, counter: Path
) -> None:
    result = stepped(workload, counter)
    server_budget, client_budget = BUDGETS[workload]
    server, client = result["server_bytes"], result["client_bytes"]
    assert server >= 0 and client >= 0, "the allocation counter was not loaded"
    assert server <= server_budget and client <= client_budget, (
        f"{workload}: the server allocated {server} B a step (budget {server_budget}), "
        f"the client {client} B (budget {client_budget})"
    )
