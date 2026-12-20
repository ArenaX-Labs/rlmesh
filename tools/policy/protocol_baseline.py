#!/usr/bin/env python3
"""Manage baselines for the governed realtime protocols in ``registry.toml``.

Provisional protocols are linted and checked for forbidden reserved fields.
At freeze, ``regen NAME`` snapshots the baseline. After the freeze additive
changes are allowed and breaking ones are not: ``verify`` keeps the live tree
identical to the baseline, so no proto edit lands unseen, and ``breaking`` runs
``buf breaking`` against the release tag that froze it, which is the guard. An
addition retakes the baseline with ``regen NAME`` in the same change as the
proto edit (docs/release.md, "Change a frozen protocol").
"""

from __future__ import annotations

import argparse
import filecmp
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import registry

RESERVED_RE = re.compile(r"(?:^|[{};])\s*reserved\b")
WIRE_REVISION_RE = re.compile(r"pub const WIRE_REVISION: u32 = (\d+);")
WIRE_VERSION = "crates/rlmesh-protocol/src/wire/version.rs"
# Where WIRE_VERSION lived before, newest first: an older ref keeps the constant there.
EARLIER_WIRE_VERSIONS = ("crates/rlmesh-session-core/src/wire/version.rs",)
WIRE_VECTORS = "crates/rlmesh-protocol/tests/vectors/wire"
CRYPTO_VECTORS = "crates/rlmesh-protocol/tests/vectors/crypto.json"

Git = Callable[..., str]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _protocols(root: Path) -> dict[str, dict]:
    manifest = tomllib.loads((root / registry.FILE).read_text(encoding="utf-8"))
    protocols = manifest.get("protocols", {})
    if not isinstance(protocols, dict):
        raise SystemExit("[protocols] must be a table of protocol tables")
    for name, entry in protocols.items():
        for key in ("proto", "baseline"):
            if not isinstance(entry.get(key), str):
                raise SystemExit(f"[protocols.{name!r}].{key} must be a string")
        frozen_in = entry.get("frozen_in")
        if frozen_in is not None and (not isinstance(frozen_in, str) or not frozen_in):
            raise SystemExit(
                f"[protocols.{name!r}].frozen_in names the release tag that froze it"
            )
    return protocols


def _protocol_paths(root: Path, entry: dict) -> tuple[Path, Path]:
    return root / entry["proto"] / "rlmesh", root / entry["baseline"] / "rlmesh"


def _reserved(root: Path, live: Path) -> list[str]:
    errors = []
    for proto in sorted(live.rglob("*.proto")):
        for lineno, line in enumerate(
            proto.read_text(encoding="utf-8").splitlines(), 1
        ):
            if RESERVED_RE.search(line):
                errors.append(
                    f"`reserved` keyword at {proto.relative_to(root)}:{lineno} "
                    "(clean-break policy forbids `reserved` anywhere)"
                )
    return errors


def _compare(live: Path, base: Path, errors: list[str]) -> None:
    _collect_diffs(filecmp.dircmp(str(live), str(base)), "", errors)
    for path in sorted(p for p in live.rglob("*") if p.is_file()):
        rel = path.relative_to(live)
        if (base / rel).is_file() and not filecmp.cmp(path, base / rel, shallow=False):
            msg = f"differs from baseline (content): {rel}"
            if msg not in errors:
                errors.append(msg)


def regen_protocol(root: Path, name: str) -> int:
    protocols = _protocols(root)
    if name not in protocols:
        raise SystemExit(f"no [protocols.{name!r}] in {registry.FILE}")
    live, base = _protocol_paths(root, protocols[name])
    if base.exists():
        shutil.rmtree(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(live, base)
    print(f"baseline re-snapshotted: {base.relative_to(root)} (protocol {name!r})")
    return 0


def verify_protocols(
    root: Path, git: Git | None = None, against: str | None = None
) -> list[str]:
    errors: list[str] = []
    for name, entry in _protocols(root).items():
        live, base = _protocol_paths(root, entry)
        if not live.is_dir():
            errors.append(f"{name}: live proto tree missing: {live}")
            continue
        errors.extend(f"{name}: {e}" for e in _reserved(root, live))
        if "frozen_in" not in entry:
            errors.extend(
                f"{name}: {e}" for e in _unbumped_wire_change(root, entry, git, against)
            )
            if base.exists():
                errors.append(
                    f"{name}: a provisional protocol has no baseline yet "
                    f"({base.relative_to(root)}); freeze it in {registry.FILE} first"
                )
            continue
        if not base.is_dir():
            errors.append(
                f"{name}: baseline missing: {base} (python tools/policy/protocol_baseline.py regen {name})"
            )
            continue
        diffs: list[str] = []
        _compare(live, base, diffs)
        errors.extend(f"{name}: {e}" for e in diffs)
        if diffs:
            errors.append(
                f"{name}: if the change is additive and `python "
                "tools/policy/protocol_baseline.py breaking` passes, retake the baseline "
                f"in this change with `python tools/policy/protocol_baseline.py regen {name}`; "
                "if the breaking check fails, the change is not allowed on a frozen protocol"
            )
    return errors


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=root, text=True)


def _reader(root: Path) -> Git:
    return lambda *args: _git(root, *args)


def _last_release_tag(git: Git) -> str:
    try:
        return git("describe", "--tags", "--abbrev=0", "--match", "v*").strip()
    except subprocess.CalledProcessError as error:
        raise SystemExit(
            "the protocol baseline check needs the last release tag to tell a wire change "
            "from none, and none is reachable (a shallow clone?): run "
            "`git fetch --tags --unshallow`"
        ) from error


def _default_base(git: Git) -> str:
    try:
        return git("merge-base", "HEAD", "origin/main").strip()
    except subprocess.CalledProcessError as error:
        raise SystemExit(
            "the protocol baseline check compares the wire against the commit this branch "
            "forked from (its merge base with origin/main) and cannot find it: run "
            "`git fetch origin main`, or pass --base REF"
        ) from error


def _wire_revision(text: str) -> int | None:
    match = WIRE_REVISION_RE.search(text)
    return int(match.group(1)) if match else None


def _wire_break(proto_changes: list[str], vector_diff: str) -> list[str]:
    """What changed the wire: any changed proto, and any vector changed or removed.

    A vector only added (a new message, or a new case of an existing one) is no
    wire change.
    """
    vectors = sorted(path for path, n in _removed_lines(vector_diff).items() if n)
    return [*proto_changes, *vectors]


def _removed_lines(diff: str) -> dict[str, int]:
    removed: dict[str, int] = {}
    current = ""
    for line in diff.splitlines():
        if line.startswith("--- a/"):
            current = line[len("--- a/") :]
            removed.setdefault(current, 0)
        elif line.startswith("-") and not line.startswith("---") and current:
            removed[current] += 1
    return removed


def _json_break(old: Any, new: Any, at: str = "") -> list[str]:
    """Where `new` changes or drops what `old` pinned; added keys and elements are free."""
    if isinstance(old, dict) and isinstance(new, dict):
        return [
            gone
            for key, value in old.items()
            for gone in (
                _json_break(value, new[key], f"{at}/{key}")
                if key in new
                else [f"{at}/{key} removed"]
            )
        ]
    if isinstance(old, list) and isinstance(new, list):
        return [
            gone
            for i, value in enumerate(old)
            for gone in (
                _json_break(value, new[i], f"{at}/{i}")
                if i < len(new)
                else [f"{at}/{i} removed"]
            )
        ]
    if type(old) is type(new) and old == new:
        return []
    return [f"{at or '/'} changed"]


def _crypto_break(root: Path, git: Git, ref: str) -> list[str]:
    try:
        old = json.loads(git("show", f"{ref}:{CRYPTO_VECTORS}"))
    except subprocess.CalledProcessError:
        return []
    path = root / CRYPTO_VECTORS
    new = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    for vectors in (old, new):
        if isinstance(vectors, dict):
            vectors.pop("about", None)
    where = _json_break(old, new)
    return [f"{CRYPTO_VECTORS} ({', '.join(where[:3])})"] if where else []


def _wire_changes(root: Path, entry: dict, git: Git, ref: str) -> list[str]:
    proto_changes = git("diff", "--name-only", ref, "--", entry["proto"]).split()
    vector_diff = git("diff", "-U0", ref, "--", WIRE_VECTORS)
    return [*_wire_break(proto_changes, vector_diff), *_crypto_break(root, git, ref)]


def _revision_at(git: Git, ref: str) -> int | None:
    for path in (WIRE_VERSION, *EARLIER_WIRE_VERSIONS):
        try:
            return _wire_revision(git("show", f"{ref}:{path}"))
        except subprocess.CalledProcessError:
            continue
    return None


def _unbumped_wire_change(
    root: Path, entry: dict, git: Git | None = None, against: str | None = None
) -> list[str]:
    """A provisional wire that changed since the last release, or since the branch's base,
    must bump WIRE_REVISION past that commit's."""
    git = git or _reader(root)
    current = _wire_revision((root / WIRE_VERSION).read_text(encoding="utf-8"))
    tag = _last_release_tag(git)
    errors = []
    changed = _wire_changes(root, entry, git, tag)
    released = _revision_at(git, tag)
    if changed and released is not None and current == released:
        errors.append(
            f"the wire changed since {tag} ({', '.join(changed)}) but WIRE_REVISION is still "
            f"{current}; bump it in {WIRE_VERSION}, with a REVISIONS line naming the change"
        )
    base = against or _default_base(git)
    changed = _wire_changes(root, entry, git, base)
    forked = _revision_at(git, base)
    if changed and forked is not None and current == forked:
        errors.append(
            f"the wire changed since the base {base} ({', '.join(changed)}) but WIRE_REVISION "
            f"is {current} there too; every wire change needs its own bump in {WIRE_VERSION}, "
            "with a REVISIONS line naming it"
        )
    return errors


def breaking_protocols(root: Path) -> int:
    status = 0
    for name, entry in _protocols(root).items():
        if "frozen_in" not in entry:
            print(f"{name}: provisional, no breaking-change check until it freezes")
            continue
        status |= _breaking_against(root, entry["proto"], entry["frozen_in"])
    return status


def _collect_diffs(cmp: filecmp.dircmp, prefix: str, errors: list[str]) -> None:
    for name in cmp.left_only:
        errors.append(f"only in live proto tree: {prefix}{name}")
    for name in cmp.right_only:
        errors.append(f"only in baseline: {prefix}{name}")
    for name in cmp.diff_files:
        errors.append(f"differs from baseline: {prefix}{name}")
    for name in cmp.funny_files:
        errors.append(f"could not compare: {prefix}{name}")
    for name, sub in cmp.subdirs.items():
        _collect_diffs(sub, f"{prefix}{name}/", errors)


def verify(root: Path, against: str | None = None) -> int:
    errors = verify_protocols(root, against=against)

    if errors:
        print("protocol baseline check FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("baseline-verify OK: governed realtime protocols verified")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    regen_parser = sub.add_parser("regen", help="re-snapshot the baseline (idempotent)")
    regen_parser.add_argument("protocol", help="a [protocols.NAME] entry")
    verify_parser = sub.add_parser(
        "verify", help="verify baseline == live, no `reserved`, and wire revision bumps"
    )
    verify_parser.add_argument(
        "--base",
        help="also require a WIRE_REVISION bump for a wire change since REF "
        "(default: the merge base with origin/main)",
    )
    sub.add_parser("breaking", help="check wire compatibility against the release tag")
    args = parser.parse_args(argv)

    root = _repo_root()
    if args.command == "regen":
        return regen_protocol(root, args.protocol)
    if args.command == "verify":
        return verify(root, args.base)
    if args.command == "breaking":
        return breaking_protocols(root)
    parser.error(f"unknown command {args.command!r}")
    return 2


def _breaking_against(root: Path, prefix: str, tag: str) -> int:
    """`buf breaking` of the live tree under `prefix` against `tag`'s."""
    try:
        paths = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", tag, "--", prefix],
            cwd=root,
            text=True,
        ).splitlines()
    except subprocess.CalledProcessError as error:
        raise SystemExit(
            f"cannot read {tag}; fetch release tags before checking compatibility"
        ) from error
    if not paths:
        raise SystemExit(f"{tag} has no protocol tree")
    with tempfile.TemporaryDirectory(prefix="rlmesh-wire-") as temporary:
        baseline = Path(temporary)
        for name in paths:
            target = baseline / Path(name).relative_to(prefix)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(
                subprocess.check_output(["git", "show", f"{tag}:{name}"], cwd=root)
            )
        print(f"checking wire compatibility against {tag}", flush=True)
        return subprocess.run(
            ["buf", "breaking", str(root / prefix), "--against", str(baseline)],
            cwd=root,
            check=False,
        ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
