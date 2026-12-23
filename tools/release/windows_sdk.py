#!/usr/bin/env python3
"""Drop a cached Windows SDK that is not the one named in windows-sdk.sha256.

cargo-xwin checks what it downloads, but takes an unpacked SDK as it finds it.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXPECTED = Path(__file__).with_name("windows-sdk.sha256")
DEFAULT_SDK = Path.home() / ".cache" / "cargo-xwin" / "xwin"


def _entry(root: Path, path: Path) -> str:
    name = path.relative_to(root).as_posix()
    if path.is_symlink():
        return f"link {name} {os.readlink(path)}"
    with path.open("rb") as file:
        return f"file {name} {hashlib.file_digest(file, 'sha256').hexdigest()}"


def tree_digest(root: Path) -> str:
    """One digest for the names, contents and links under a folder."""
    paths = [path for path in root.rglob("*") if path.is_symlink() or path.is_file()]
    with ThreadPoolExecutor() as pool:
        entries = sorted(pool.map(lambda path: _entry(root, path), paths))
    return hashlib.sha256("\n".join(entries).encode()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, default=DEFAULT_SDK)
    parser.add_argument("--expected", type=Path, default=EXPECTED)
    parser.add_argument(
        "--print", action="store_true", help="print the digest and change nothing"
    )
    args = parser.parse_args(argv)
    if not args.sdk.is_dir():
        print(f"no Windows SDK in {args.sdk}: the build downloads it")
        return 0
    found = tree_digest(args.sdk)
    if args.print:
        print(found)
        return 0
    if found == args.expected.read_text(encoding="utf-8").strip():
        print("the cached Windows SDK is the expected one")
        return 0
    shutil.rmtree(args.sdk)
    print(
        f"::warning::the cached Windows SDK has digest {found}, not the one in "
        f"{args.expected.name}: removed, the build downloads it"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
