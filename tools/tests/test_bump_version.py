from __future__ import annotations

import re

import tomllib

from tools.release import bump_version
from tools.release.bump_version import ROOT, SEMVER, _seal_current_edition, pep440

registry = bump_version.registry


def test_versions_spell_in_pep440_and_semver() -> None:
    assert pep440("0.1.0-alpha.1") == "0.1.0a1"
    assert pep440("0.1.0-beta.2") == "0.1.0b2"
    assert pep440("0.1.0-rc.3") == "0.1.0rc3"
    assert pep440("0.1.0") == "0.1.0"
    assert registry.release_status("0.1.0-alpha.1") == "alpha"
    assert registry.release_status("0.1.0-beta.2") == "beta"
    assert registry.release_status("0.1.0-rc.3") == "rc"
    assert registry.release_status("0.1.0") == "stable"
    assert registry.package_family("0.1.1") == "0.1"
    assert registry.package_family("0.2.0-rc.1") == "0.2"
    assert registry.package_family("1.4.0") == "1"
    assert SEMVER.match("0.2.0") and SEMVER.match("1.0.0-rc.1")
    assert not SEMVER.match("0.1") and not SEMVER.match("0.1.0b3")


def test_prose_takes_the_pep440_spelling_only_after_a_pin() -> None:
    stable_to_rc = re.compile(r'(?P<pep>(?<===)|(?<="package_version": "))?0\.1\.0')
    assert (
        stable_to_rc.sub(
            lambda m: "0.1.0rc13" if m.group("pep") is not None else "0.1.0-rc.13",
            'rlmesh==0.1.0 "package_version": "0.1.0" 2026.06-0.1.0',
        )
        == 'rlmesh==0.1.0rc13 "package_version": "0.1.0rc13" 2026.06-0.1.0-rc.13'
    )


def test_the_bump_reaches_every_version_file_and_skips_edition_specs() -> None:
    inventory = registry.load(ROOT)
    prose = {path.relative_to(ROOT).as_posix() for path in inventory.prose_files()}
    assert not any(name.startswith("docs/editions/") for name in prose)
    assert "docs/release.md" in prose
    assert "python/README.md" in prose
    current = registry.workspace_version(ROOT)
    for entry in inventory.version_files():
        assert entry.render(current) in (ROOT / entry.path).read_text(), entry.path


def test_a_stable_release_seals_the_provisional_edition_once() -> None:
    manifest = """[editions]
current = "2026.12"

[editions.sealed."2026.06"]
sealed_in = "0.1.0"
spec_sha256 = "already-sealed"

[protocols."rlmesh-realtime-v1"]
proto = "proto"
"""
    assert _seal_current_edition(manifest, "0.2.0-beta.1") == manifest
    stable = _seal_current_edition(manifest, "0.2.0")
    assert (
        tomllib.loads(stable)["editions"]["sealed"]["2026.12"]["sealed_in"] == "0.2.0"
    )
    assert 'spec_sha256 = "already-sealed"\n\n[editions.sealed."2026.12"]' in stable
    assert stable.endswith('\n\n[protocols."rlmesh-realtime-v1"]\nproto = "proto"\n')
    assert _seal_current_edition(stable, "0.2.1") == stable
