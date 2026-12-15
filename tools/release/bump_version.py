#!/usr/bin/env python3
"""Bump the RLMesh version across every manifest and install snippet.

SemVer is the source of truth: `Cargo.toml [workspace.package].version`. The PEP 440
spelling for the Python package is derived from it (as `python_package_version` does
in the Python extension crate). The files that carry the version are the Cargo
manifests, the `version_files` of each binding and integration in `registry.toml`, and
the prose `tools/registry.py` lists. `check:policy` is the backstop: it fails loudly
if any of them is missed.

Usage:
    python tools/release/bump_version.py X.Y.Z[-{alpha,beta,rc}.N]
    python tools/release/bump_version.py --check   # run self-tests, change nothing
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path

import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import registry
from registry import pep440

ROOT = Path(__file__).resolve().parents[2]
SEMVER = re.compile(r"^\d+\.\d+\.\d+(-(?:alpha|beta|rc)\.\d+)?$")
TABLE_OUTSIDE_EDITIONS = re.compile(r"^\[(?!editions[.\]])", re.MULTILINE)


def _canonical_spec_sha256(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        sys.exit(f"{path.relative_to(ROOT)} has a UTF-8 BOM")
    text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    text = text.rstrip("\n") + "\n"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _seal_current_edition(text: str, version: str) -> str:
    """A stable release seals a provisional current edition.

    Editions do not follow versions: a new edition is cut by hand, only when a
    default changes.
    """
    if registry.release_status(version) != "stable":
        return text
    editions = tomllib.loads(text)["editions"]
    edition = editions["current"]
    if edition in editions.get("sealed", {}):
        return text
    spec = registry.EDITION_SPEC.format(edition=edition)
    block = (
        f'[editions.sealed."{edition}"]\n'
        f'sealed_in = "{version}"\n'
        f'spec_sha256 = "{_canonical_spec_sha256(ROOT / spec)}"\n\n'
    )
    after = TABLE_OUTSIDE_EDITIONS.search(text, text.index("[editions]"))
    at = len(text) if after is None else after.start()
    return text[:at] + block + text[at:]


def sub_file(path: Path, pairs: list[tuple[str, str]]) -> None:
    text = path.read_text()
    new = text
    for pat, repl in pairs:
        new = re.sub(pat, repl, new)
    if new != text:
        path.write_text(new)
        print(f"  {path.relative_to(ROOT)}")


def bump(old: str, new: str) -> None:
    old_pep, new_pep = pep440(old), pep440(new)
    o, op = re.escape(old), re.escape(old_pep)
    print(f"bump {old} -> {new}  (PEP 440 {old_pep} -> {new_pep})")

    inventory = registry.load(ROOT)
    manifests = [ROOT / crate.manifest for crate in inventory.crates.values()]
    for manifest in [ROOT / "Cargo.toml", *sorted(manifests)]:
        sub_file(manifest, [(rf'version = "(=?){o}"', rf'version = "\g<1>{new}"')])

    for entry in inventory.version_files():
        path = ROOT / entry.path
        text = path.read_text()
        rewritten = text.replace(entry.render(old), entry.render(new))
        if rewritten != text:
            path.write_text(rewritten)
            print(f"  {entry.path}")

    registry_toml = ROOT / registry.FILE
    text = registry_toml.read_text()
    sealed = _seal_current_edition(text, new)
    if sealed != text:
        registry_toml.write_text(sealed)
        print(f"  {registry.FILE}")

    literal = re.compile(rf'(?P<pep>(?<===)|(?<="package_version": "))?(?:{op}|{o})')

    def prose_spelling(match: re.Match[str]) -> str:
        if old != old_pep:
            return new_pep if match.group(0) == old_pep else new
        return new_pep if match.group("pep") is not None else new

    for prose in inventory.prose_files():
        text = prose.read_text()
        rewritten = literal.sub(prose_spelling, text)
        if rewritten != text:
            prose.write_text(rewritten)
            print(f"  {prose.relative_to(ROOT)}")

    print("sync lockfiles + policy check")
    subprocess.run(["cargo", "update", "--workspace"], cwd=ROOT, check=True)
    subprocess.run(["uv", "lock"], cwd=ROOT, check=True)
    subprocess.run(
        [sys.executable, "tools/policy/check_rlmesh_policy.py"], cwd=ROOT, check=True
    )
    print(f"done ({new}) — review the diff, then commit")


def selfcheck() -> None:
    assert pep440("0.1.0-alpha.1") == "0.1.0a1"
    assert pep440("0.1.0-beta.2") == "0.1.0b2"
    assert pep440("0.1.0-rc.3") == "0.1.0rc3"
    assert pep440("0.1.0") == "0.1.0"
    stable_to_rc = re.compile(r'(?P<pep>(?<===)|(?<="package_version": "))?0\.1\.0')
    assert (
        stable_to_rc.sub(
            lambda m: "0.1.0rc13" if m.group("pep") is not None else "0.1.0-rc.13",
            'rlmesh==0.1.0 "package_version": "0.1.0" 2026.06-0.1.0',
        )
        == 'rlmesh==0.1.0rc13 "package_version": "0.1.0rc13" 2026.06-0.1.0-rc.13'
    )
    assert registry.release_status("0.1.0-alpha.1") == "alpha"
    assert registry.release_status("0.1.0-beta.2") == "beta"
    assert registry.release_status("0.1.0-rc.3") == "rc"
    assert registry.release_status("0.1.0") == "stable"
    assert registry.package_family("0.1.1") == "0.1"
    assert registry.package_family("0.2.0-rc.1") == "0.2"
    assert registry.package_family("1.4.0") == "1"
    assert SEMVER.match("0.2.0") and SEMVER.match("1.0.0-rc.1")
    assert not SEMVER.match("0.1") and not SEMVER.match("0.1.0b3")

    inventory = registry.load(ROOT)
    prose = {path.relative_to(ROOT).as_posix() for path in inventory.prose_files()}
    assert not any(name.startswith("docs/editions/") for name in prose)
    assert "docs/release.md" in prose
    assert "python/README.md" in prose
    current = registry.workspace_version(ROOT)
    for entry in inventory.version_files():
        assert entry.render(current) in (ROOT / entry.path).read_text(), entry.path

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
    print("bump_version self-check passed")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    arg = sys.argv[1]
    if arg == "--check":
        selfcheck()
        return
    if not SEMVER.match(arg):
        sys.exit(
            f"not a SemVer version: {arg!r} (expected X.Y.Z or X.Y.Z-{{alpha,beta,rc}}.N)"
        )
    bump(registry.workspace_version(ROOT), arg)


if __name__ == "__main__":
    main()
