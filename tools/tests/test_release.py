from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from tools.release import release
from tools.release.release import changelog_section, distribution_uploads


def test_a_changelog_section_stops_before_the_link_references(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(
        "## [1.0.0]\n- a change\n\n[Unreleased]: http://x\n[1.0.0]: http://x\n"
    )
    monkeypatch.setattr(release, "CHANGELOG", changelog)
    assert changelog_section("1.0.0") == "- a change"


def test_a_missing_half_comes_from_the_published_half_never_the_rebuild(
    tmp_path: Path,
) -> None:
    tarball = tmp_path / "rlmesh-1.0.0-x.tar.gz"
    tarball.write_bytes(b"rebuilt bytes")
    published = tmp_path / "published"
    published.mkdir()
    (published / tarball.name).write_bytes(b"published bytes")
    (published / f"{tarball.name}.sha256").write_text(f"{'0' * 64}  {tarball.name}\n")

    def fetch(name: str) -> Path:
        return published / name

    name, checksum = tarball.name, f"{tarball.name}.sha256"
    assert distribution_uploads(tarball, {name, checksum}, fetch) == []
    (uploaded,) = distribution_uploads(tarball, {name}, fetch)
    assert (
        uploaded.read_text().split()[0]
        == hashlib.sha256(b"published bytes").hexdigest()
    )
    with pytest.raises(SystemExit, match="does not describe this build"):
        distribution_uploads(tarball, {checksum}, fetch)
    both = distribution_uploads(tarball, set(), fetch)
    assert both[0] == tarball
    assert (
        both[1].read_text().split()[0] == hashlib.sha256(b"rebuilt bytes").hexdigest()
    )
