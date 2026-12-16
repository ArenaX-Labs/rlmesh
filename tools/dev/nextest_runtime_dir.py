"""Make this nextest run's runtime directory and sweep the ones no live run or host uses.

Usage: nextest_runtime_dir.py ROOT RUN_ID OWNER_PID. Prints the run's directory.

A live run is one whose owner process (the nextest that ran the setup script) still
exists. A live host holds a shared flock on its key file for as long as it listens, so a
directory is removed only when its owner is gone and every key file in it can be locked
exclusively, checked again after the directory is renamed out of reach.
"""

from __future__ import annotations

import fcntl
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

OWNER = "owner"
TRASH = ".trash"
LEGACY_HOSTS = "hosts"
UNOWNED_GRACE_S = 600


def is_run_id(name: str) -> bool:
    try:
        return str(uuid.UUID(name)) == name
    except ValueError:
        return False


def make_run_dir(root: Path, run_id: str, owner_pid: int) -> Path:
    mine = root / run_id
    staging = root / f".{run_id}.{os.getpid()}.new"
    staging.mkdir(mode=0o700)
    (staging / OWNER).write_text(f"{owner_pid}\n")
    try:
        os.rename(staging, mine)
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        (mine / OWNER).write_text(f"{owner_pid}\n")
    return mine


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def owned_by_live_run(run: Path) -> bool:
    try:
        pid = int((run / OWNER).read_text().strip())
    except (OSError, ValueError):
        try:
            return time.time() - run.stat().st_mtime < UNOWNED_GRACE_S
        except FileNotFoundError:
            return False
    return pid > 0 and alive(pid)


def held(key: Path) -> bool:
    """Whether another process holds a lock on the key file."""
    try:
        fd = os.open(key, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


def any_key_held(run: Path) -> bool:
    """Gone counts as free (another sweep took it); any other unreadable part counts as held."""
    unreadable = []

    def note(err: OSError) -> None:
        if not isinstance(err, FileNotFoundError):
            unreadable.append(err)

    for parent, _, files in os.walk(run, onerror=note):
        if any(held(Path(parent, name)) for name in files if name.endswith(".key")):
            return True
    return bool(unreadable)


def remove_unused(run: Path) -> bool:
    if any_key_held(run):
        return False
    trash = run.with_name(f".{run.name}.{os.getpid()}{TRASH}")
    try:
        os.rename(run, trash)
    except OSError:
        return False
    return remove_trash(trash)


def remove_trash(trash: Path) -> bool:
    if any_key_held(trash):
        return False
    shutil.rmtree(trash, ignore_errors=True)
    return True


def sweep_legacy_keys(hosts: Path) -> None:
    for key in hosts.glob("*.key"):
        try:
            fd = os.open(key, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError:
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            opened = os.fstat(fd)
            named = os.stat(key, follow_symlinks=False)
            # A host that renamed a new key over this name owns a different inode.
            if (opened.st_dev, opened.st_ino) == (named.st_dev, named.st_ino):
                key.unlink()
        except (BlockingIOError, FileNotFoundError):
            pass
        finally:
            os.close(fd)


def sweep(root: Path, keep: str) -> list[Path]:
    removed = []
    for entry in sorted(root.iterdir()):
        if entry.name == keep or entry.is_symlink() or not entry.is_dir():
            continue
        if entry.name == LEGACY_HOSTS:
            sweep_legacy_keys(entry)
        elif is_run_id(entry.name):
            if not owned_by_live_run(entry) and remove_unused(entry):
                removed.append(entry)
        elif entry.name.startswith(".") and entry.name.endswith(TRASH):
            if remove_trash(entry):
                removed.append(entry)
    return removed


def main(argv: list[str]) -> int:
    if len(argv) != 3 or not is_run_id(argv[1]):
        print("usage: nextest_runtime_dir.py ROOT RUN_ID OWNER_PID", file=sys.stderr)
        return 2
    root, run_id, owner_pid = Path(argv[0]), argv[1], int(argv[2])
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    root.chmod(0o700)
    mine = make_run_dir(root, run_id, owner_pid)
    sweep(root, keep=run_id)
    print(mine)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
