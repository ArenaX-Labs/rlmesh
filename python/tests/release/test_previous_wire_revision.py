"""This tree, the last release and the one that froze the pair: each drives what the other serves, or, across a revision
change, a side that can tell says so, naming both."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import tomllib

ROOT = Path(__file__).resolve().parents[3]
VERSION_RS = "crates/rlmesh-protocol/src/wire/version.rs"
WIRE = re.compile(r"pub const WIRE_REVISION: u32 = (\d+);")
PAIR = re.compile(r"pub const PAIR_REVISION: u32 = (\d+);")
PAIR_SINCE = re.compile(r"pub const PAIR_SINCE_WIRE_REVISION: u32 = (\d+);")
ADVICE = "rebuild both from the same release"

pytestmark = pytest.mark.timeout(300)

SERVE = """
import socket
import sys
import threading
import gymnasium as gym
import numpy as np
import rlmesh
import rlmesh.numpy as rn

class Lean(rn.Model):
    native_chunk = 4

    def predict_chunk(self, observation):
        return np.full(4, int(observation[2] > 0), np.int64)

server = rlmesh.EnvServer(gym.make("CartPole-v1"), ":0/env")
server.start()
with socket.create_server(("127.0.0.1", 0)) as free:
    base = f"127.0.0.1:{free.getsockname()[1]}"
model = Lean()
serving = threading.Thread(target=model.serve, args=(base,), kwargs={"name": "lean"})
serving.start()
print("ADDRESS", server.address, base + "/lean", flush=True)
sys.stdin.read()
model.close()
serving.join()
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

# Steps the env itself, then drives it by the served model.
PLAY = """
import sys
import rlmesh
import rlmesh.numpy as rn

address, model = sys.argv[1], sys.argv[3]
env = rn.RemoteEnv(address, connect_timeout_seconds=float(sys.argv[2]))
observation, _ = env.reset(seed=7)
steps, done = [], False
while not done:
    observation, reward, terminated, truncated, _ = env.step(int(observation[2] > 0))
    steps.append((observation.tolist(), float(reward)))
    done = terminated or truncated
env.close()
run = rn.Model(model).run(
    address, seeds=[7, 8], clock=rlmesh.Clock.stepped(replan_every=4)
)
print("PLAYED", steps, [(e.steps, float(e.reward)) for e in run.episodes], flush=True)
"""

HOST = """
import sys
try:
    from rlmesh.realtime import Host
except ImportError:
    from rlmesh import Host

with Host() as host:
    print("ADDRESS", host.address, flush=True)
    sys.stdin.read()
"""

ATTACH = """
import sys
try:
    from rlmesh.realtime import Robot, parts
except ImportError:
    from rlmesh import Robot, parts

robot = Robot("arm", session=sys.argv[1])
robot.add("joints", parts.Joints(names=["pan"], hz=10))
try:
    robot.connect()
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


def _releases() -> list[str]:
    """The last release and, once there is one, the release that froze the pair."""
    last = _git("describe", "--tags", "--abbrev=0", "--match", "v*").strip()
    registry = tomllib.loads((ROOT / "registry.toml").read_text(encoding="utf-8"))
    froze = [entry.get("frozen_in", last) for entry in registry["protocols"].values()]
    return [last, *(tag for tag in froze if tag != last and _git("tag", "--list", tag))]


@pytest.fixture(scope="module", params=_releases())
def previous(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Previous:
    tag: str = request.param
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


def _tried(
    host: Path | str,
    client: Path | str,
    runtime: Path,
    *,
    serve: str = SERVE,
    dial: str = DIAL,
    connect_timeout: float = 20,
) -> tuple[str, str]:
    """What `dial` printed in `client` against `serve` in `host`, and the server's log."""
    env = {**os.environ, "RLMESH_RUNTIME_DIR": str(runtime), "RLMESH_STALE_CHECK": "0"}
    host_env = {**env, "RUST_LOG": "warn,zenoh=off"}
    server = subprocess.Popen(
        [str(host), "-c", serve],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=host_env,
    )
    outcome = ""
    try:
        assert server.stdout is not None
        address, model = "", ""
        for line in server.stdout:
            if line.startswith("ADDRESS "):
                _, address, *served = line.split()
                model = "".join(served)
                break
        assert address, "the host printed no address"
        dialled = subprocess.run(
            [str(client), "-c", dial, address, str(connect_timeout), model],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        outcome = dialled.stdout.strip() or dialled.stderr
    finally:
        _, log = server.communicate(input="", timeout=30)
    return outcome, log


def _names_both(text: str, label: str, released: int, current: int) -> None:
    # The status label is not compared: two revisions may number their statuses differently.
    for named in (f"{label} {released}", f"{label} {current}", ADVICE):
        assert named in text, text


def test_a_previous_release_and_this_tree_meet_on_the_robot_session_by_wire_revision(
    previous: Previous, tmp_path: Path
) -> None:
    old, released, current = previous.python, previous.released, previous.current
    for host, client in ((old, sys.executable), (sys.executable, old)):
        outcome, _ = _tried(host, client, tmp_path, serve=HOST, dial=ATTACH)
        if released.wire == current.wire:
            assert outcome == "CONNECTED", outcome
            continue
        assert outcome.startswith("REFUSED"), outcome
        _names_both(outcome, "revision", released.wire, current.wire)


def test_a_previous_release_and_this_tree_play_on_the_pair_or_name_both_revisions(
    previous: Previous, tmp_path: Path
) -> None:
    old, released, current = previous.python, previous.released, previous.current
    if released.pair is None:
        outcome, _ = _tried(old, sys.executable, tmp_path)
        assert outcome.startswith("REFUSED"), outcome
        _names_both(outcome, "revision", released.wire, current.wire)
        # A release from before the pair waits for a session host and cannot say why; the
        # server it dialled says so, naming its own revision and the last one before the pair.
        assert current.pair_since is not None and released.wire < current.pair_since
        outcome, log = _tried(sys.executable, old, tmp_path, connect_timeout=5)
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
            outcome, _ = _tried(host, client, tmp_path)
            assert outcome.startswith("REFUSED"), outcome
            _names_both(outcome, "pair revision", released.pair, current.pair)
    else:
        alone, _ = _tried(sys.executable, sys.executable, tmp_path, dial=PLAY)
        assert alone.startswith("PLAYED [("), alone
        for host, client in ((old, sys.executable), (sys.executable, old)):
            outcome, _ = _tried(host, client, tmp_path, dial=PLAY)
            assert outcome == alone, outcome
