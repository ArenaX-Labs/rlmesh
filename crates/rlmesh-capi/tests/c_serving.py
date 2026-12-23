"""Probe C model serve signal modes."""

from __future__ import annotations

import os
import select
import subprocess
import sys


def read_checked(process: subprocess.Popen[str]) -> None:
    assert process.stdout is not None
    output = b""
    while b"checked signals\n" not in output:
        ready, _, _ = select.select([process.stdout], [], [], 10)
        assert ready, "C consumer did not finish its signal assertions"
        chunk = os.read(process.stdout.fileno(), 4096)
        assert chunk, "C consumer exited before checking signals"
        output += chunk


def probe(binary: str, mode: str) -> None:
    process = subprocess.Popen(
        [binary, mode, ":0/policy"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert process.stdin is not None
    try:
        process.stdin.write("i\n")
        process.stdin.flush()
        read_checked(process)
        if mode == "no-signals":
            process.stdin.write("q\n")
            process.stdin.flush()
        stdout, _ = process.communicate(timeout=15)
        assert process.returncode == 0, (mode, stdout)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


if __name__ == "__main__":
    for case in ("no-signals", "signals"):
        probe(sys.argv[1], case)
        print(f"C serving probe: {case} OK", flush=True)
