"""Check that every public Python export names a conformance capability.

An export's capability is `exports["<module>.<Name>"].capability` in
api_metadata.json, one id or a list of them; a member names its own only where
it differs, and a re-export of a tagged object takes its tag. There is no
module default and no module-wide pending entry, so a new export fails here
until it is tagged or listed by name in `capability_pending`, which may hold
at most `capability_pending_max` entries. `"none"` needs a
`capability_reason`. `conformance_exempt` says why a tagged symbol has no
conformance scenario; the snapshot does not carry it. The ids are the
`[capability."<id>"]` tables of the conformance catalogue, `[conformance].path`
in registry.toml.

`--write-pending` rewrites `capability_pending` as the untagged exports,
sorted, lowers `capability_pending_max` to their count when it is larger, and
changes nothing else; raising the maximum stays an edit by hand.

It also fails on a public module with `__all__` that is neither in
`module_order` nor in `implementation_modules`, the modules whose exports are
reached through a listed parent.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tomllib

from rlmesh_api_surface.api_surface import (
    METADATA_PATH,
    REPO_ROOT,
    ApiSurface,
    capabilities,
    collect_python_api_surface,
    registry,
)

NONE = "none"
EXEMPT = "conformance_exempt"
METADATA_FILE = METADATA_PATH.relative_to(REPO_ROOT).as_posix()
WRITE_PENDING = "uv run python -m rlmesh_api_surface.capabilities --write-pending"
HINT = (
    f"to fix: edit {METADATA_FILE}; `{WRITE_PENDING}` rewrites capability_pending "
    "and lowers capability_pending_max to its length"
)
_PENDING_LIST = re.compile(r'^([ \t]*)"capability_pending": \[[^\]]*\]', re.M)
_PENDING_MAX = re.compile(r'^([ \t]*"capability_pending_max": )(\d+)', re.M)


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    tagged: int = 0
    pending: int = 0

    def summary(self) -> str:
        return f"capabilities: {self.tagged} tagged, {self.pending} pending"

    def lines(self) -> list[str]:
        """The failures, the fix hint once if any failed, then the summary."""
        return [*self.errors, *([HINT] if self.errors else []), self.summary()]


def catalogue(directory: Path) -> set[str]:
    """The capability ids of every `*.toml` in `directory`."""
    ids: set[str] = set()
    for path in sorted(directory.glob("*.toml")):
        ids |= set(
            tomllib.loads(path.read_text(encoding="utf-8")).get("capability", {})
        )
    return ids


def public_modules(package: Path) -> set[str]:
    """The modules under `package` with `__all__` and no `_`-prefixed part."""
    modules: set[str] = set()
    for path in sorted(package.rglob("*.py")):
        parts = [package.name, *path.relative_to(package).with_suffix("").parts]
        if parts[-1] == "__init__":
            parts.pop()
        if any(part.startswith("_") for part in parts):
            continue
        if _defines_all(path):
            modules.add(".".join(parts))
    return modules


def _defines_all(path: Path) -> bool:
    for statement in ast.parse(path.read_text(encoding="utf-8")).body:
        targets = (
            statement.targets
            if isinstance(statement, ast.Assign)
            else [statement.target]
            if isinstance(statement, ast.AnnAssign)
            else []
        )
        if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
            return True
    return False


def exports(
    surface: ApiSurface, metadata: dict[str, Any]
) -> dict[str, tuple[str, ...]]:
    """Each export's `<module>.<Name>` and its capabilities, own or inherited.

    A listed module re-exported by its parent is left out: it is checked as a module.
    """
    listed = set(metadata["module_order"])
    result: dict[str, tuple[str, ...]] = {}
    for module in surface.modules:
        for export in module.exports:
            name = f"{module.name}.{export.name}"
            if not (export.kind == "module" and name in listed):
                result[name] = export.capability
    return result


def untagged(surface: ApiSurface, metadata: dict[str, Any]) -> list[str]:
    """The exports with no capability, sorted: what `capability_pending` lists."""
    return sorted(name for name, tags in exports(surface, metadata).items() if not tags)


def check(
    surface: ApiSurface,
    metadata: dict[str, Any],
    modules: set[str],
    ids: set[str],
) -> Report:
    report = Report()
    errors: list[str] = []
    listed = set(metadata["module_order"])
    implementation = set(metadata.get("implementation_modules", []))

    for name in sorted(modules - listed - implementation):
        errors.append(
            f"{name}: public module with __all__ missing from module_order "
            "(or implementation_modules if a listed parent re-exports it)"
        )
    for name in sorted(implementation - (modules - listed)):
        errors.append(
            f"implementation_modules: {name} is not an unlisted public module"
        )

    found = exports(surface, metadata)
    for key, entry in metadata.get("exports", {}).items():
        own = _check_tag(key, entry, ids, errors)
        export_tags = found.get(key, own)
        _check_exempt(key, entry, export_tags, errors)
        for member, member_entry in entry.get("members", {}).items():
            member_tags = _check_tag(f"{key}.{member}", member_entry, ids, errors)
            _check_exempt(
                f"{key}.{member}", member_entry, member_tags or export_tags, errors
            )

    pending = metadata.get("capability_pending", [])
    pending_set = set(pending)
    pending_max = metadata.get("capability_pending_max", 0)
    if len(pending) > pending_max:
        errors.append(
            f"capability_pending: {len(pending)} entries, more than "
            f"capability_pending_max {pending_max}. Tag the new exports instead "
            "where their area is catalogued. Raise the max only on purpose, by "
            f'editing the line "capability_pending_max": {pending_max}, for '
            "exports no catalogued area covers yet, such as those a split into "
            "a core module and a NumPy module adds"
        )
    for entry in sorted({e for e in pending if pending.count(e) > 1}):
        errors.append(f"capability_pending: {entry} is listed twice")

    for name, capability in found.items():
        if capability:
            report.tagged += 1
        elif name in pending_set:
            report.pending += 1
        else:
            errors.append(
                f"{name}: no capability; tag it, or list it in capability_pending"
            )

    for entry in pending:
        if entry in listed:
            errors.append(
                f"capability_pending: {entry} is a module; list its untagged exports by name"
            )
        elif entry not in found:
            errors.append(f"capability_pending: {entry} is no export")
        elif found[entry]:
            errors.append(f"capability_pending: {entry} is tagged; remove it")
    report.errors = errors
    return report


def _check_tag(
    name: str, entry: dict[str, Any], ids: set[str], errors: list[str]
) -> tuple[str, ...]:
    value = entry.get("capability")
    if value is None:
        if "capability_reason" in entry:
            errors.append(f"{name}: capability_reason without capability")
        return ()
    if not (
        isinstance(value, str)
        or (
            isinstance(value, list)
            and value
            and all(isinstance(item, str) for item in value)
        )
    ):
        errors.append(f"{name}: capability must be an id or a non-empty list of ids")
        return ()
    tags = capabilities(value)
    if len(set(tags)) != len(tags):
        errors.append(f"{name}: capability lists an id twice")
    if NONE in tags:
        if len(tags) > 1:
            errors.append(f'{name}: "none" cannot be listed with other capabilities')
        reason = entry.get("capability_reason")
        if not isinstance(reason, str) or not reason.strip():
            errors.append(f'{name}: "capability": "none" needs a capability_reason')
    for tag in tags:
        if tag != NONE and tag not in ids:
            errors.append(f"{name}: unknown capability {tag!r}")
    return tags


def _check_exempt(
    name: str, entry: dict[str, Any], tags: tuple[str, ...], errors: list[str]
) -> None:
    if EXEMPT not in entry:
        return
    reason = entry[EXEMPT]
    if not isinstance(reason, str) or not reason.strip():
        errors.append(f"{name}: {EXEMPT} must be a non-empty reason")
    if not tags:
        errors.append(f"{name}: {EXEMPT} on a symbol with no capability; tag it first")


def write_pending(path: Path, pending: list[str]) -> None:
    """Replace the `capability_pending` list in the metadata file and lower a larger
    `capability_pending_max` to its length, keeping the rest as written."""
    text = path.read_text(encoding="utf-8")
    match = _PENDING_LIST.search(text)
    if match is None:
        raise ValueError(f"{path}: no capability_pending list")
    indent = match.group(1)
    items = ",\n".join(f"{indent}  {json.dumps(name)}" for name in pending)
    replacement = (
        f'{indent}"capability_pending": [\n{items}\n{indent}]'
        if pending
        else f'{indent}"capability_pending": []'
    )
    text = text[: match.start()] + replacement + text[match.end() :]
    limit = _PENDING_MAX.search(text)
    if limit is not None and int(limit.group(2)) > len(pending):
        text = f"{text[: limit.start(2)]}{len(pending)}{text[limit.end(2) :]}"
    path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check every public Python export names a conformance capability."
    )
    parser.add_argument(
        "--write-pending",
        action="store_true",
        help="rewrite capability_pending as the untagged exports, lower "
        "capability_pending_max to match, then check",
    )
    args = parser.parse_args(argv)
    loaded = registry.load(REPO_ROOT)
    surface = collect_python_api_surface()
    if args.write_pending:
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        write_pending(METADATA_PATH, untagged(surface, metadata))
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    report = check(
        surface,
        metadata,
        public_modules(loaded.path("bindings.python.package")),
        catalogue(loaded.path("conformance.path")),
    )
    for line in report.lines():
        print(line)
    return 1 if report.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
