from __future__ import annotations

from pathlib import Path

import pytest

from tools.release import release
from tools.release.release import changelog_section


def test_a_changelog_section_stops_before_the_link_references(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(
        "## [1.0.0]\n- a change\n\n[Unreleased]: http://x\n[1.0.0]: http://x\n"
    )
    monkeypatch.setattr(release, "CHANGELOG", changelog)
    assert changelog_section("1.0.0") == "- a change"
