#!/usr/bin/env python3
"""Manage baselines for the governed realtime protocols in ``registry.toml``.

A freeze covers the one file an entry's ``freezes`` names and its ``pins``: byte
vectors and fixtures, for what the proto cannot show. From then on one rule
holds: what the highest stable release shipped of them, by that release's own
registry and whatever this tree's says, may be added to and never changed or
removed. ``verify`` compares the pins and the entry, ``breaking`` runs ``buf
breaking`` on the file. ``verify``
also keeps the file identical to its baseline, so no edit lands unseen; ``regen
NAME`` retakes it, at the freeze and with each addition (docs/release.md,
"Change a frozen protocol"). What did not freeze may break under a new
WIRE_REVISION, so ``verify`` compares its vectors with the last release's. The
rest of the ``proto`` tree holds no ``reserved``: a break there is a clean one.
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
RELEASE_RE = re.compile(r"v(\d+)\.(\d+)\.(\d+)(-.+)?")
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
    git = git or _reader(root)
    protocols = _protocols(root)
    tag, shipped = _shipped(root, git, protocols)
    errors = [
        f"{name}: {e}"
        for name, was in shipped.items()
        for e in _unkept(root, git, protocols.get(name), tag, was)
    ]
    for name, entry in protocols.items():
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
        elif live.read_bytes() != base.read_bytes():
            errors.append(
                f"{name}: differs from baseline: {entry['freezes']}; if the change is additive and `python "
                "tools/policy/protocol_baseline.py breaking` passes, retake the baseline "
                f"in this change with `python tools/policy/protocol_baseline.py regen {name}`; "
                "if the breaking check fails, the change is not allowed on a frozen protocol"
            )
    return errors


def _shipped(
    root: Path, git: Git, protocols: dict[str, dict]
) -> tuple[str, dict[str, dict[str, Any]]]:
    """The highest stable release, and each entry of its registry that it had frozen.

    None before the first such release: while a protocol is provisional, and in the commit
    of the release that freezes it, whose checks run before it is tagged.
    """
    _last_release_tag(git)
    tag = next((tag for tag in _releases(git) if "-" not in tag), "")
    text = _at(git, tag, registry.FILE) if tag else None
    then = tomllib.loads(text or "").get("protocols", {})
    shipped = {name: was for name, was in then.items() if "frozen_in" in was}
    for name, entry in protocols.items():
        frozen_in = entry.get("frozen_in")
        if name not in shipped and frozen_in not in (
            None,
            f"v{registry.workspace_version(root)}",
        ):
            raise SystemExit(
                f"cannot read {frozen_in}, which froze {name}: fetch release tags. A freeze "
                "lands only in the commit of the release it names"
            )
    return tag, shipped


def _unkept(
    root: Path, git: Git, entry: dict | None, tag: str, shipped: dict
) -> list[str]:
    """What `tag` shipped frozen, by its own registry, that this tree changed or dropped."""
    now = entry or {"pins": []}
    kept = ("proto", "freezes", "frozen_in")
    if entry is None:
        broken = [f"{registry.FILE} the entry itself"]
    else:
        broken = [
            f"{registry.FILE} {key}" for key in kept if entry.get(key) != shipped[key]
        ]
        broken += [
            f"{registry.FILE} pins {pin}"
            for pin in shipped["pins"]
            if pin not in entry["pins"]
        ]
    for pin in shipped["pins"]:
        name, _, key = pin.partition("#")
        if key:
            broken += _json_file_break(root, git, tag, name, key.__eq__)
        else:
            broken += _changed_lines(root, git, tag, [name])
    return [
        f"changed or removed since {tag}: {what}; {tag} shipped it frozen, so an addition "
        "may only add to it"
        for what in broken
    ] + _unbumped_robot_break(root, git, [*shipped["pins"], *now["pins"]])


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=root, text=True, stderr=subprocess.PIPE
    )


def _reader(root: Path) -> Git:
    return lambda *args: _git(root, *args)


def _at(git: Git, ref: str, path: str) -> str | None:
    """The file `path` at `ref`, `None` where there is none."""
    try:
        return git("show", f"{ref}:{path}")
    except subprocess.CalledProcessError:
        return None


def _releases(git: Git) -> list[str]:
    """Every release tag, merged here or not, the highest version first."""

    def order(tag: str) -> tuple[Any, ...]:
        match = RELEASE_RE.fullmatch(tag)
        assert match
        *version, pre = match.groups()
        words = re.findall(r"\d+|[a-z]+", pre or "")
        return (
            *map(int, version),
            pre is None,
            [(w.isdigit(), int(w) if w.isdigit() else 0, w) for w in words],
        )

    try:
        tags = git("for-each-ref", "--format=%(refname:strip=2)", "refs/tags").split()
    except subprocess.CalledProcessError:
        return []
    return sorted(filter(RELEASE_RE.fullmatch, tags), key=order, reverse=True)


def _last_release_tag(git: Git) -> str:
    if releases := _releases(git):
        return releases[0]
    raise SystemExit(
        "the protocol baseline check needs the last release tag to tell a wire change "
        "from none, and there is none here (a shallow clone?): run "
        "`git fetch --tags --unshallow`"
    )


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


def _changed_lines(root: Path, git: Git, ref: str, paths: list[str]) -> list[str]:
    """Those of `paths` that changed, moved or lost a line they had at `ref`.

    A line only added (a new message, or a new case of an existing one) is no wire change.
    """
    changed = []
    for path in paths:
        now = root / path
        lines = iter(
            now.read_text(encoding="utf-8").splitlines() if now.is_file() else ()
        )
        before = (_at(git, ref, path) or "").splitlines()
        if not now.is_file() or not all(line in lines for line in before):
            changed.append(path)
    return changed


def _files_at(git: Git, ref: str, tree: str) -> list[str]:
    names = git("ls-tree", "-r", "-z", "--name-only", ref, "--", f"{tree}/")
    return [name for name in names.split("\0") if name]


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
    text = _at(git, ref, name)
    if text is None:
        return []
    old = json.loads(text)
    path = root / name
    new = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    old, new = (
        {key: value for key, value in vectors.items() if key != "about" and picks(key)}
        for vectors in (old, new)
    )
    where = _json_break(old, new)
    return [f"{name} ({', '.join(where[:3])})"] if where else []


def _unbumped_robot_break(root: Path, git: Git, pins: list[str]) -> list[str]:
    """The robot session's vectors, every one that is not pinned, against the last release's."""
    tag = _last_release_tag(git)
    revision = _wire_revision((root / WIRE_VERSION).read_text(encoding="utf-8"))
    if revision != _revision_at(git, tag):
        return []
    others = [name for name in _files_at(git, tag, WIRE_VECTORS) if name not in pins]
    broken = _changed_lines(root, git, tag, others) + _json_file_break(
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


def _wire_changes(root: Path, entry: dict, git: Git, ref: str) -> list[str]:
    protos = {*_files_at(git, ref, entry["proto"])}
    protos |= {
        path.relative_to(root).as_posix()
        for path in (root / entry["proto"]).rglob("*")
        if path.is_file()
    }
    return [
        *(
            name
            for name in sorted(protos)
            if not (root / name).is_file()
            or _at(git, ref, name) != (root / name).read_text(encoding="utf-8")
        ),
        *_changed_lines(root, git, ref, _files_at(git, ref, WIRE_VECTORS)),
        *_crypto_break(root, git, ref),
    ]


def _revision_at(git: Git, ref: str) -> int | None:
    for path in (WIRE_VERSION, *EARLIER_WIRE_VERSIONS):
        if (text := _at(git, ref, path)) is not None:
            return _wire_revision(text)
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
    protocols = _protocols(root)
    tag, shipped = _shipped(root, _reader(root), protocols)
    for name in protocols.keys() - shipped.keys():
        print(f"{name}: no stable release has frozen it yet, nothing to compare")
    for was in shipped.values():
        status |= _breaking_against(root, f"{was['proto']}/{was['freezes']}", tag)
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
    if not (root / live).is_file():
        print(f"{live} is gone, which {tag} shipped frozen", file=sys.stderr)
        return 1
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
