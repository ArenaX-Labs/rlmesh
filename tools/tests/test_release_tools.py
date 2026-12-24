"""What a release job does when a tool's download fails."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(("failures", "status"), [(0, 0), (2, 0), (3, 1)])
def test_a_tool_install_is_tried_three_times_and_last_without_zigs_mirrors(
    tmp_path: Path, failures: int, status: int
) -> None:
    calls = tmp_path / "calls"
    mise = tmp_path / "mise"
    mise.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$* mirrors=${{MISE_ZIG_USE_COMMUNITY_MIRRORS:-true}}" >> {calls}\n'
        f'[ "$(wc -l < {calls})" -gt {failures} ]\n'
    )
    mise.chmod(0o755)
    ran = subprocess.run(
        ["bash", str(ROOT / "tools/release/install-tools.sh"), "rust", "zig"],
        env=dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert ran.returncode == status, ran.stderr
    tries = calls.read_text().splitlines()
    mirrors = ["true", "true", "false"][: min(failures + 1, 3)]
    assert tries == [f"install --locked rust zig mirrors={each}" for each in mirrors]
