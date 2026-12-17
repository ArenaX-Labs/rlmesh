"""Check that every public Python export names a conformance capability.

An export's capability is `exports["<module>.<Name>"].capability` in
api_metadata.json, one id or a list of them; a member names its own only where
it differs, and a re-export of a tagged object takes its tag. There is no
module default and no module-wide pending entry, so a new export fails here
until it is tagged or listed by name in `capability_pending`, which may hold
at most `capability_pending_max` entries. `"none"` needs a
`capability_reason`. The ids are the `[capability."<id>"]` tables of the
conformance catalogue, `[conformance].path` in registry.toml.

It also fails on a public module with `__all__` that is neither in
`module_order` nor in `implementation_modules`, the modules whose exports are
reached through a listed parent.
"""

from __future__ import annotations

import ast
import json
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


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    tagged: int = 0
    pending: int = 0

    def summary(self) -> str:
        return f"capabilities: {self.tagged} tagged, {self.pending} pending"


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


def check(
    surface: ApiSurface,
    metadata: dict[str, Any],
    modules: set[str],
    ids: set[str],
) -> Report:
    report = Report()
    errors = report.errors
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

    for key, entry in metadata.get("exports", {}).items():
        _check_tag(key, entry, ids, errors)
        for member, member_entry in entry.get("members", {}).items():
            _check_tag(f"{key}.{member}", member_entry, ids, errors)

    pending = metadata.get("capability_pending", [])
    pending_set = set(pending)
    pending_max = metadata.get("capability_pending_max", 0)
    if len(pending) > pending_max:
        errors.append(
            f"capability_pending: {len(pending)} entries, more than capability_pending_max {pending_max}; tag the new exports instead"
        )
    for entry in sorted({e for e in pending if pending.count(e) > 1}):
        errors.append(f"capability_pending: {entry} is listed twice")

    exports: dict[str, tuple[str, ...]] = {}
    for module in surface.modules:
        for export in module.exports:
            name = f"{module.name}.{export.name}"
            if export.kind == "module" and name in listed:
                continue
            exports[name] = export.capability

    for name, capability in exports.items():
        if capability:
            report.tagged += 1
        elif name in pending_set:
            report.pending += 1
        else:
            errors.append(
                f"{name}: no capability; tag it in api_metadata.json or add it to capability_pending"
            )

    for entry in pending:
        if entry in listed:
            errors.append(
                f"capability_pending: {entry} is a module; list its untagged exports by name"
            )
        elif entry not in exports:
            errors.append(f"capability_pending: {entry} is no export")
        elif exports[entry]:
            errors.append(f"capability_pending: {entry} is tagged; remove it")
    return report


def _check_tag(
    name: str, entry: dict[str, Any], ids: set[str], errors: list[str]
) -> None:
    value = entry.get("capability")
    if value is None:
        if "capability_reason" in entry:
            errors.append(f"{name}: capability_reason without capability")
        return
    if not (
        isinstance(value, str)
        or (
            isinstance(value, list)
            and value
            and all(isinstance(item, str) for item in value)
        )
    ):
        errors.append(f"{name}: capability must be an id or a non-empty list of ids")
        return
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


def main() -> int:
    loaded = registry.load(REPO_ROOT)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    report = check(
        collect_python_api_surface(),
        metadata,
        public_modules(loaded.path("bindings.python.package")),
        catalogue(loaded.path("conformance.path")),
    )
    for error in report.errors:
        print(error)
    print(report.summary())
    return 1 if report.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
