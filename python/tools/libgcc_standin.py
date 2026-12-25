#!/usr/bin/env python3
"""Link the glibc wheels against the system's unwinder, libgcc_s.so.1.

Zig links one of its own instead. Python 3.10 to 3.12 end a daemon thread with `pthread_exit`, which
unwinds through our frames with libgcc_s: two unwinders in one stack crash the program.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

SONAME = "libgcc_s.so.1"
#: What the extension takes from libgcc_s, under the versions a real one has on x86_64 and aarch64.
SYMBOLS = {
    "GCC_3.0": (
        "_Unwind_DeleteException",
        "_Unwind_GetDataRelBase",
        "_Unwind_GetIP",
        "_Unwind_GetLanguageSpecificData",
        "_Unwind_GetRegionStart",
        "_Unwind_GetTextRelBase",
        "_Unwind_RaiseException",
        "_Unwind_Resume",
        "_Unwind_SetGR",
        "_Unwind_SetIP",
    ),
    "GCC_3.3": (
        "_Unwind_Backtrace",
        "_Unwind_FindEnclosingFunction",
        "_Unwind_GetCFA",
    ),
    "GCC_4.2.0": ("_Unwind_GetIPInfo",),
}


def build(triple: str, folder: Path) -> None:
    """A library with these names and no code, for the linker only."""
    folder.mkdir(parents=True, exist_ok=True)
    source, versions = folder / "standin.c", folder / "standin.map"
    names = [name for group in SYMBOLS.values() for name in group]
    source.write_text("".join(f"void {name}(void) {{}}\n" for name in names))
    versions.write_text(
        "".join(
            f"{version} {{ global: {' '.join(f'{name};' for name in group)} }};\n"
            for version, group in SYMBOLS.items()
        )
    )
    arch = triple.split("-", 1)[0]
    subprocess.run(
        [
            "zig", "cc", "-target", f"{arch}-linux-gnu", "-shared", "-nostdlib",
            f"-Wl,-soname,{SONAME}", f"-Wl,--version-script={versions}",
            "-o", str(folder / SONAME), str(source),
        ],
        check=True,
    )  # fmt: skip


def check(wheel: Path) -> list[str]:
    """What is wrong with the extension's unwinder: nothing, or one line each."""
    with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(wheel) as archive:
        name = next(n for n in archive.namelist() if n.startswith("rlmesh/_rlmesh."))
        extension = archive.extract(name, folder)
        needed = subprocess.run(
            ["readelf", "--dynamic", "--wide", extension],
            capture_output=True, text=True, check=True,
        ).stdout  # fmt: skip
        symbols = subprocess.run(
            ["readelf", "--dyn-syms", "--wide", extension],
            capture_output=True, text=True, check=True,
        ).stdout  # fmt: skip
    errors = []
    if f"[{SONAME}]" not in needed:
        errors.append(f"{wheel.name}: the extension does not need {SONAME}")
    found = set(re.findall(r" UND (_Unwind_\w+)@{1,2}(\S+)", symbols))
    expected = {(name, version) for version, group in SYMBOLS.items() for name in group}
    for title, extra in (
        ("asks for", found - expected),
        ("no longer asks for", expected - found),
    ):
        errors += [f"{wheel.name}: {title} {n}@{v}" for n, v in sorted(extra)]
    if errors:
        errors.append("bring SYMBOLS in python/tools/libgcc_standin.py up to date")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("build", help="write the stand-in for a target")
    one.add_argument("triple")
    one.add_argument("folder", type=Path)
    two = commands.add_parser("check", help="compare built wheels with the stand-in")
    two.add_argument("wheels", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.command == "build":
        build(args.triple, args.folder)
        return 0
    errors = [error for wheel in args.wheels for error in check(wheel)]
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
