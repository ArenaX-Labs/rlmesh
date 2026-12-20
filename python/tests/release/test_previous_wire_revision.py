"""This tree and the last release across a revision change: a side that can tell says so, naming both."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
VERSION_RS = "crates/rlmesh-protocol/src/wire/version.rs"
WIRE = re.compile(r"pub const WIRE_REVISION: u32 = (\d+);")
PAIR = re.compile(r"pub const PAIR_REVISION: u32 = (\d+);")
PAIR_SINCE = re.compile(r"pub const PAIR_SINCE_WIRE_REVISION: u32 = (\d+);")
ADVICE = "rebuild both from the same release"

pytestmark = pytest.mark.timeout(300)

SERVE = """
import sys
import gymnasium as gym
import rlmesh

server = rlmesh.EnvServer(gym.make("CartPole-v1"), ":0/env")
server.start()
print("ADDRESS", server.address, flush=True)
sys.stdin.read()
server.shutdown()
"""

DIAL = """
import sys
import rlmesh.numpy as rn

try:
    rn.RemoteEnv(sys.argv[1], connect_timeout_seconds=float(sys.argv[2]))
except Exception as exc:
    print("REFUSED", type(exc).__name__, exc, flush=True)
else:
    print("CONNECTED", flush=True)
"""


@dataclass(frozen=True)
class Revisions:
    wire: int
    pair: int | None
    pair_since: int | None = None


@dataclass(frozen=True)
class Previous:
    python: Path
    released: Revisions
    current: Revisions


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


def _pep440(version: str) -> str:
    for tag, short in (("-alpha.", "a"), ("-beta.", "b"), ("-rc.", "rc")):
        if tag in version:
            base, number = version.split(tag, 1)
            return f"{base}{short}{number}"
    return version


def _at_tag(tag: str, pattern: re.Pattern[str], constant: str) -> int | None:
    # The last release may have kept the constant in another crate, or had none.
    found = subprocess.run(
        ["git", "grep", "-l", f"pub const {constant}: u32", tag, "--", "crates"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    if not found:
        return None
    match = pattern.search(_git("show", found[0]))
    return int(match.group(1)) if match else None


@pytest.fixture(scope="module")
def previous(tmp_path_factory: pytest.TempPathFactory) -> Previous:
    tag = _git("describe", "--tags", "--abbrev=0", "--match", "v*").strip()
    wire = _at_tag(tag, WIRE, "WIRE_REVISION")
    assert wire is not None, f"{tag} has no WIRE_REVISION"
    released = Revisions(wire, _at_tag(tag, PAIR, "PAIR_REVISION"))
    source = (ROOT / VERSION_RS).read_text(encoding="utf-8")
    current_wire, current_pair = WIRE.search(source), PAIR.search(source)
    pair_since = PAIR_SINCE.search(source)
    assert current_wire and current_pair and pair_since
    current = Revisions(
        int(current_wire.group(1)), int(current_pair.group(1)), int(pair_since.group(1))
    )
    if (released.wire, released.pair) == (current.wire, current.pair):
        pytest.skip(f"{tag} speaks this tree's revisions {current}")
    venv = tmp_path_factory.mktemp("previous") / "venv"
    subprocess.run(["uv", "venv", "-q", "-p", "3.11", str(venv)], check=True)
    python = venv / "bin" / "python"
    requirement = f"rlmesh[gymnasium,numpy]=={_pep440(tag.removeprefix('v'))}"
    install = subprocess.run(
        ["uv", "pip", "install", "-q", "-p", str(python), requirement],
        capture_output=True,
        text=True,
    )
    if install.returncode != 0:
        pytest.fail(
            f"could not install the last release {requirement} from the package index "
            f"(this test needs network access to PyPI):\n{install.stderr}",
            pytrace=False,
        )
    return Previous(python, released, current)


def _session(
    host: Path | str,
    client: Path | str,
    runtime: Path,
    *,
    over_session: bool = False,
    connect_timeout: float = 20,
) -> tuple[str, str]:
    """The driver's outcome and the env server's log, the server served over the robot
    session when `over_session` (a build without that setting ignores it)."""
    env = {**os.environ, "RLMESH_RUNTIME_DIR": str(runtime), "RLMESH_STALE_CHECK": "0"}
    host_env = {**env, "RUST_LOG": "warn,zenoh=off"}
    if over_session:
        host_env["RLMESH_ENV_OVER_SESSION"] = "1"
    server = subprocess.Popen(
        [str(host), "-c", SERVE],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=host_env,
    )
    outcome = ""
    try:
        assert server.stdout is not None
        address = ""
        for line in server.stdout:
            if line.startswith("ADDRESS "):
                address = line.split(" ", 1)[1].strip()
                break
        assert address, "the host printed no address"
        dial = subprocess.run(
            [str(client), "-c", DIAL, address, str(connect_timeout)],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        outcome = dial.stdout.strip()
    finally:
        _, log = server.communicate(input="", timeout=30)
    return outcome, log


def _names_both(text: str, label: str, released: int, current: int) -> None:
    # The status label is not compared: two revisions may number their statuses differently.
    for named in (f"{label} {released}", f"{label} {current}", ADVICE):
        assert named in text, text


def test_a_previous_release_and_this_tree_refuse_each_other_by_session_wire_revision(
    previous: Previous, tmp_path: Path
) -> None:
    old, released, current = previous.python, previous.released, previous.current
    if released.wire == current.wire:
        pytest.skip(f"both speak session wire revision {current.wire}")
    for host, client in ((old, sys.executable), (sys.executable, old)):
        outcome, _ = _session(host, client, tmp_path, over_session=True)
        assert outcome.startswith("REFUSED"), outcome
        _names_both(outcome, "revision", released.wire, current.wire)


def test_a_previous_release_and_this_tree_name_both_revisions_on_the_env_path(
    previous: Previous, tmp_path: Path
) -> None:
    old, released, current = previous.python, previous.released, previous.current
    if released.pair is None:
        outcome, _ = _session(old, sys.executable, tmp_path)
        assert outcome.startswith("REFUSED"), outcome
        _names_both(outcome, "revision", released.wire, current.wire)
        # A release from before the pair waits for a session host and cannot say why; the
        # server it dialled says so, naming its own revision and the last one before the pair.
        assert current.pair_since is not None and released.wire < current.pair_since
        outcome, log = _session(sys.executable, old, tmp_path, connect_timeout=5)
        assert outcome.startswith("REFUSED"), outcome
        before = current.pair_since - 1
        for named in (
            f"session wire revision {current.wire}",
            f"session wire revision {before} (",
            "or earlier dials it as a robot session",
            ADVICE,
        ):
            assert named in log, log
    elif released.pair != current.pair:
        for host, client in ((old, sys.executable), (sys.executable, old)):
            outcome, _ = _session(host, client, tmp_path)
            assert outcome.startswith("REFUSED"), outcome
            _names_both(outcome, "pair revision", released.pair, current.pair)
    else:
        for host, client in ((old, sys.executable), (sys.executable, old)):
            outcome, _ = _session(host, client, tmp_path)
            assert outcome == "CONNECTED", outcome
