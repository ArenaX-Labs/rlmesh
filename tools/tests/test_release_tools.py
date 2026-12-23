"""What a release job does when a download fails or a cache holds something else."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/release"))

import windows_sdk  # noqa: E402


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


@pytest.mark.parametrize("change", ["nothing", "content", "link", "extra file"])
def test_a_cached_windows_sdk_is_kept_only_as_it_was(
    tmp_path: Path, change: str
) -> None:
    sdk = tmp_path / "xwin"
    (sdk / "crt").mkdir(parents=True)
    (sdk / "crt/vcruntime.h").write_text("one")
    (sdk / "crt/VCRuntime.h").symlink_to("vcruntime.h")
    expected = tmp_path / "expected"
    expected.write_text(windows_sdk.tree_digest(sdk) + "\n")
    if change == "content":
        (sdk / "crt/vcruntime.h").write_text("two")
    elif change == "link":
        (sdk / "crt/VCRuntime.h").unlink()
        (sdk / "crt/VCRuntime.h").symlink_to("/elsewhere")
    elif change == "extra file":
        (sdk / "crt/extra.h").touch()

    assert windows_sdk.main(["--sdk", str(sdk), "--expected", str(expected)]) == 0
    assert sdk.exists() == (change == "nothing")
