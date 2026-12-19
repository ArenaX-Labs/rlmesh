from __future__ import annotations

import fcntl
import os
import stat
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tools.dev import nextest_runtime_dir as rd

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="nextest runs the setup script on Unix only"
)

REPO = Path(__file__).resolve().parents[2]
HELPER = REPO / "tools" / "dev" / "nextest_runtime_dir.py"
SETUP = REPO / "tools" / "dev" / "nextest-runtime-dir.sh"


def dead_pid() -> int:
    child = subprocess.Popen(["true"])
    child.wait()
    return child.pid


def run_dir(root: Path, owner: int, keys: int = 1) -> Path:
    run = root / str(uuid.uuid4())
    hosts = run / "hosts"
    hosts.mkdir(parents=True)
    (run / rd.OWNER).write_text(f"{owner}\n")
    for port in range(keys):
        (hosts / f"127.0.0.1-{40000 + port}.key").write_text("key")
    return run


def lock_shared(path: Path) -> int:
    fd = os.open(path, os.O_RDONLY)
    fcntl.flock(fd, fcntl.LOCK_SH)
    return fd


def test_the_run_gets_its_own_private_directory_naming_its_owner(
    tmp_path: Path,
) -> None:
    run_id = str(uuid.uuid4())
    out = subprocess.run(
        [sys.executable, HELPER, tmp_path / "rt", run_id, str(os.getpid())],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert Path(out) == tmp_path / "rt" / run_id
    assert stat.S_IMODE(Path(out).stat().st_mode) == 0o700
    assert stat.S_IMODE((tmp_path / "rt").stat().st_mode) == 0o700
    assert (Path(out) / rd.OWNER).read_text().strip() == str(os.getpid())


def test_a_finished_run_is_swept_and_a_live_one_kept(tmp_path: Path) -> None:
    finished = run_dir(tmp_path, dead_pid())
    live = run_dir(tmp_path, os.getpid())
    assert rd.sweep(tmp_path, keep="none") == [finished]
    assert not finished.exists()
    assert live.exists()


def test_a_finished_run_with_a_host_still_listening_is_kept(tmp_path: Path) -> None:
    run = run_dir(tmp_path, dead_pid(), keys=3)
    fd = lock_shared(next((run / "hosts").glob("*.key")))
    try:
        assert rd.sweep(tmp_path, keep="none") == []
        assert len(list((run / "hosts").glob("*.key"))) == 3
    finally:
        os.close(fd)
    assert rd.sweep(tmp_path, keep="none") == [run]


def test_a_key_locked_after_the_rename_keeps_the_directory(tmp_path: Path) -> None:
    run = run_dir(tmp_path, dead_pid())
    trash = run.with_name(f".{run.name}.1{rd.TRASH}")
    os.rename(run, trash)
    fd = lock_shared(next((trash / "hosts").glob("*.key")))
    try:
        assert not rd.remove_trash(trash)
        assert trash.exists()
    finally:
        os.close(fd)
    assert rd.sweep(tmp_path, keep="none") == [trash]


def test_an_unowned_directory_is_kept_while_it_is_new(tmp_path: Path) -> None:
    run = run_dir(tmp_path, os.getpid())
    (run / rd.OWNER).unlink()
    assert rd.sweep(tmp_path, keep="none") == []
    old = 1_000_000_000
    os.utime(run, (old, old))
    assert rd.sweep(tmp_path, keep="none") == [run]


def test_only_run_directories_are_removed(tmp_path: Path) -> None:
    other = tmp_path / "not-a-run"
    other.mkdir()
    (tmp_path / "file").write_text("")
    target = run_dir(tmp_path, dead_pid())
    (tmp_path / "link").symlink_to(target)
    os.rename(target, tmp_path / "moved")
    assert rd.sweep(tmp_path, keep="none") == []
    assert other.exists() and (tmp_path / "moved").exists()


def test_unlocked_keys_of_the_shared_layout_are_removed(tmp_path: Path) -> None:
    hosts = tmp_path / rd.LEGACY_HOSTS
    hosts.mkdir()
    stale, live = hosts / "127.0.0.1-1.key", hosts / "127.0.0.1-2.key"
    stale.write_text("key")
    live.write_text("key")
    fd = lock_shared(live)
    try:
        rd.sweep(tmp_path, keep="none")
    finally:
        os.close(fd)
    assert not stale.exists()
    assert live.exists()


def test_runs_starting_at_once_sweep_without_error_or_touching_each_other(
    tmp_path: Path,
) -> None:
    root = tmp_path / "rt"
    root.mkdir()
    finished = [run_dir(root, dead_pid()) for _ in range(20)]
    listening = run_dir(root, dead_pid())
    fd = lock_shared(next((listening / "hosts").glob("*.key")))
    ids = [str(uuid.uuid4()) for _ in range(8)]

    def start(run_id: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, HELPER, root, run_id, str(os.getpid())],
            capture_output=True,
            text=True,
        )

    try:
        with ThreadPoolExecutor(len(ids)) as pool:
            results = list(pool.map(start, ids))
        for result in results:
            assert result.returncode == 0, result.stderr
        assert not any(run.exists() for run in finished)
        assert listening.exists()
        assert all((root / run_id).is_dir() for run_id in ids)
        assert not [p for p in root.iterdir() if p.name.endswith((rd.TRASH, ".new"))]
    finally:
        os.close(fd)


def setup_script(tmp_path: Path, **env: str) -> str:
    nextest_env = tmp_path / "nextest-env"
    nextest_env.write_text("")
    base = {k: v for k, v in os.environ.items() if k != "RLMESH_RUNTIME_DIR"}
    subprocess.run(
        ["sh", SETUP],
        check=True,
        env={
            **base,
            "NEXTEST_ENV": str(nextest_env),
            "NEXTEST_RUN_ID": str(uuid.uuid4()),
            **env,
        },
    )
    return nextest_env.read_text()


def test_the_setup_script_points_the_run_at_its_directory(tmp_path: Path) -> None:
    written = setup_script(tmp_path, CARGO_TARGET_DIR=str(tmp_path / "target"))
    name, _, value = written.strip().partition("=")
    assert name == "RLMESH_RUNTIME_DIR"
    assert Path(value).parent == tmp_path / "target" / "rlmesh-test-runtime"
    assert rd.is_run_id(Path(value).name) and Path(value).is_dir()


def test_the_setup_script_keeps_a_runtime_dir_already_set(tmp_path: Path) -> None:
    assert setup_script(tmp_path, RLMESH_RUNTIME_DIR=str(tmp_path / "mine")) == ""
