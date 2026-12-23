"""The glibc wheels take their unwinder from the system, under names a real libgcc_s has."""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/tools"))

import libgcc_standin as standin

ASKED = "".join(
    f"  7: 0000000000000000  0 FUNC GLOBAL DEFAULT UND {name}@{version} (3)\n"
    for version, names in standin.SYMBOLS.items()
    for name in names
)
NEEDED = " 0x0001 (NEEDED)  Shared library: [libgcc_s.so.1]\n"


@pytest.mark.parametrize(
    ("needed", "symbols", "error"),
    [
        (NEEDED, ASKED, None),
        ("", ASKED, "does not need libgcc_s.so.1"),
        (NEEDED, "", "no longer asks for _Unwind_Resume@GCC_3.0"),
        (
            NEEDED,
            ASKED
            + "  8: 0  0 FUNC GLOBAL DEFAULT UND _Unwind_ForcedUnwind@GCC_3.0 (3)\n",
            "asks for _Unwind_ForcedUnwind@GCC_3.0",
        ),
    ],
)
def test_a_wheel_whose_unwinder_is_not_the_systems_fails_the_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    needed: str,
    symbols: str,
    error: str | None,
) -> None:
    wheel = tmp_path / "rlmesh.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("rlmesh/_rlmesh.abi3.so", "")

    def readelf(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        shown = needed if "--dynamic" in command else symbols
        return subprocess.CompletedProcess(command, 0, stdout=shown)

    monkeypatch.setattr(standin.subprocess, "run", readelf)
    errors = standin.check(wheel)
    assert (error is None) == (not errors), errors
    assert error is None or any(error in line for line in errors), errors
