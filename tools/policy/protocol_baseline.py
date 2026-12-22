#!/usr/bin/env python3
"""Manage baselines for the governed realtime protocols in ``registry.toml``.

A freeze covers the one file an entry's ``freezes`` names. The rest of its
``proto`` tree may still change, and holds no ``reserved``: a break there is a
clean one, under a new wire revision. At freeze, ``regen NAME`` snapshots that file.
After it additive changes are allowed and breaking ones are not: ``verify``
keeps the live file identical to the baseline, so no edit lands unseen, and
compares the entry's ``pins`` (byte vectors and fixtures, for what the proto
cannot show) with the release tag that froze it. ``breaking`` runs ``buf
breaking`` against that tag. An addition retakes the baseline with ``regen
NAME`` in the same change as the proto edit (docs/release.md, "Change a frozen
protocol"). What did not freeze may still break under a new WIRE_REVISION, so
``verify`` compares its vectors with the last release's.
"""

from __future__ import annotations

import argparse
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
        for key in ("proto", "freezes", "baseline"):
            if not isinstance(entry.get(key), str):
                raise SystemExit(f"[protocols.{name!r}].{key} must be a string")
        pins = entry.get("pins")
        if not isinstance(pins, list) or not all(isinstance(p, str) for p in pins):
            raise SystemExit(f"[protocols.{name!r}].pins must be a list of strings")
        frozen_in = entry.get("frozen_in")
        if frozen_in is not None and (not isinstance(frozen_in, str) or not frozen_in):
            raise SystemExit(
                f"[protocols.{name!r}].frozen_in names the release tag that froze it"
            )
    return protocols


def _frozen_paths(root: Path, entry: dict) -> tuple[Path, Path]:
    """The live file a freeze covers and its baseline."""
    frozen = entry["freezes"]
    return root / entry["proto"] / frozen, root / entry["baseline"] / frozen


def _reserved(root: Path, live: Path, frozen: Path) -> list[str]:
    errors = []
    for proto in sorted(set(live.rglob("*.proto")) - {frozen}):
        for lineno, line in enumerate(
            proto.read_text(encoding="utf-8").splitlines(), 1
        ):
            if RESERVED_RE.search(line):
                errors.append(
                    f"`reserved` keyword at {proto.relative_to(root)}:{lineno} "
                    "(clean-break policy: only the file that freezes reserves)"
                )
    return errors


def regen_protocol(root: Path, name: str) -> int:
    protocols = _protocols(root)
    if name not in protocols:
        raise SystemExit(f"no [protocols.{name!r}] in {registry.FILE}")
    live, base = _frozen_paths(root, protocols[name])
    shutil.rmtree(root / protocols[name]["baseline"], ignore_errors=True)
    base.parent.mkdir(parents=True)
    shutil.copyfile(live, base)
    print(f"baseline re-snapshotted: {base.relative_to(root)} (protocol {name!r})")
    return 0


def verify_protocols(
    root: Path, git: Git | None = None, against: str | None = None
) -> list[str]:
    errors: list[str] = []
    for name, entry in _protocols(root).items():
        live, base = _frozen_paths(root, entry)
        if not live.is_file():
            errors.append(f"{name}: live proto file missing: {live}")
            continue
        errors.extend(
            f"{name}: {e}" for e in _reserved(root, root / entry["proto"], live)
        )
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
        if not base.is_file():
            errors.append(
                f"{name}: baseline missing: {base} (python tools/policy/protocol_baseline.py regen {name})"
            )
            continue
        if live.read_bytes() != base.read_bytes():
            errors.append(
                f"{name}: differs from baseline: {entry['freezes']}; if the change is additive and `python "
                "tools/policy/protocol_baseline.py breaking` passes, retake the baseline "
                f"in this change with `python tools/policy/protocol_baseline.py regen {name}`; "
                "if the breaking check fails, the change is not allowed on a frozen protocol"
            )
        tag, git = entry["frozen_in"], git or _reader(root)
        if not _being_cut(root, git, tag):
            errors.extend(
                f"{name}: changed or removed since {tag}: {broken}; {tag} froze it, so an "
                "addition may only add to it"
                for broken in _pin_breaks(root, git, tag, entry["pins"])
            )
            errors.extend(
                f"{name}: {e}" for e in _unbumped_robot_break(root, git, entry["pins"])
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
    return _json_file_break(root, git, ref, CRYPTO_VECTORS)


def _json_file_break(
    root: Path,
    git: Git,
    ref: str,
    name: str,
    picks: Callable[[str], bool] = lambda key: True,
) -> list[str]:
    """What the JSON file `name` changed or lost since `ref` under the top-level keys `picks` takes."""
    try:
        old = json.loads(git("show", f"{ref}:{name}"))
    except subprocess.CalledProcessError:
        return []
    path = root / name
    new = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    old, new = (
        {key: value for key, value in vectors.items() if key != "about" and picks(key)}
        for vectors in (old, new)
    )
    where = _json_break(old, new)
    return [f"{name} ({', '.join(where[:3])})"] if where else []


def _pin_breaks(root: Path, git: Git, tag: str, pins: list[str]) -> list[str]:
    """What of `pins` changed or lost something it held at `tag`."""
    texts = [pin for pin in pins if "#" not in pin]
    diff = git("diff", "-U0", tag, "--no-renames", "--", *texts) if texts else ""
    broken = _wire_break([], diff)
    for pin in pins:
        name, _, key = pin.partition("#")
        if key:
            broken += _json_file_break(root, git, tag, name, key.__eq__)
    return broken


def _unbumped_robot_break(root: Path, git: Git, pins: list[str]) -> list[str]:
    """The robot session's vectors, every one that is not pinned, against the last release's."""
    tag = _last_release_tag(git)
    revision = _wire_revision((root / WIRE_VERSION).read_text(encoding="utf-8"))
    if revision != _revision_at(git, tag):
        return []
    others = [f":(exclude){pin}" for pin in pins if "#" not in pin]
    diff = git("diff", "-U0", tag, "--no-renames", "--", WIRE_VECTORS, *others)
    broken = _wire_break([], diff) + _json_file_break(
        root,
        git,
        tag,
        CRYPTO_VECTORS,
        lambda key: f"{CRYPTO_VECTORS}#{key}" not in pins,
    )
    if not broken:
        return []
    return [
        f"the robot session's wire changed since {tag} ({', '.join(broken)}) but "
        f"WIRE_REVISION is still {revision}, so a build of each would not refuse the "
        f"other by name: bump it in {WIRE_VERSION}, with a REVISIONS line naming the "
        "change, or restore those lines and add new ones beside them"
    ]


def _being_cut(root: Path, git: Git, tag: str) -> bool:
    """Whether `tag` is the release this tree is about to become: the freeze lands in that
    release's own commit, whose checks run before it is tagged."""
    if git("tag", "--list", tag).strip():
        return False
    if tag == f"v{registry.workspace_version(root)}":
        return True
    raise SystemExit(
        f"cannot read {tag}; fetch release tags before checking compatibility"
    )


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
        if _being_cut(root, _reader(root), entry["frozen_in"]):
            print(
                f"{name}: {entry['frozen_in']} is not tagged yet, nothing to compare with"
            )
            continue
        live = f"{entry['proto']}/{entry['freezes']}"
        status |= _breaking_against(root, live, entry["frozen_in"])
    return status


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
        "verify",
        help="verify baseline == live, no stray `reserved`, and wire revision bumps",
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


def _breaking_against(root: Path, live: str, tag: str) -> int:
    """`buf breaking` of the file `live` alone, which imports no other, against `tag`'s."""
    with tempfile.TemporaryDirectory(prefix="rlmesh-wire-") as temporary:
        now, then = Path(temporary) / "now", Path(temporary) / "then"
        for tree, text in (
            (now, (root / live).read_text(encoding="utf-8")),
            (then, _git(root, "show", f"{tag}:{live}")),
        ):
            tree.mkdir()
            (tree / "frozen.proto").write_text(text, encoding="utf-8")
        print(f"checking wire compatibility against {tag}", flush=True)
        return subprocess.run(
            ["buf", "breaking", str(now), "--against", str(then)],
            cwd=root,
            check=False,
        ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
