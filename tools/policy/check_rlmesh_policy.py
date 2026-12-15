#!/usr/bin/env python3
"""Validate the canonical RLMesh project policy manifest."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import registry as registry_module
from registry import Registry, VersionFile

STABLE_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
STR_CONST_RE = re.compile(
    r'pub const (?P<name>[A-Z0-9_]+): &str =\s*"(?P<value>[^"]+)";'
)
API_METADATA = "tools/rlmesh_api_surface/src/rlmesh_api_surface/api_metadata.json"
SEAL_FIELDS = ("sealed_in", "spec_sha256")
EDITION_BASE_RE = re.compile(r"^[0-9]{4}\.[0-9]{2}$")
PRERELEASE_LITERAL_RE = re.compile(
    r"\d+\.\d+\.\d+(?:-(?:alpha|beta|rc)\.\d+|(?:a|b|rc)\d+)"
)


def _canonical_spec_sha256(spec_path: Path) -> str:
    r"""SHA-256 of a sealed spec document over its canonical bytes.

    Canonicalization: decode UTF-8 rejecting a BOM, normalize CRLF/CR to LF,
    ensure exactly one trailing ``\\n``, then sha256. It is
    whitespace/encoding-only — never semantic Markdown normalization, which
    could erase a real spec difference. ``.gitattributes``
    (`docs/editions/*.md text eol=lf`) keeps the on-disk bytes stable across
    checkouts.
    """
    raw = spec_path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raise ValueError(f"{spec_path} has a UTF-8 BOM; edition specs must be BOM-free")
    text = raw.decode("utf-8")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.rstrip("\n") + "\n"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        default=registry_module.FILE,
        help="RLMesh project policy manifest to validate",
    )
    parser.add_argument(
        "--selfcheck",
        action="store_true",
        help="run this checker's own unit tests instead of validating the manifest",
    )
    args = parser.parse_args(argv)

    if args.selfcheck:
        selfcheck()
        return 0

    repo_root = Path(__file__).resolve().parents[2]
    manifest_path = (repo_root / args.manifest).resolve()
    errors = validate_rlmesh_policy(repo_root=repo_root, manifest_path=manifest_path)
    if errors:
        for error in errors:
            print(f"rlmesh policy error: {error}", file=sys.stderr)
        return 1
    return 0


def selfcheck() -> None:
    """Unit tests for the edition rules."""
    lib = 'pub const CURRENT_WORKFLOW_EDITION: &str = "2026.10";\n' + (
        'Edition::E2026_06 => "2026.06",\nEdition::E2026_10 => "2026.10",\n'
    )
    assert _edition_arms(lib) == ["2026.06", "2026.10"]
    assert not _check_edition_source(lib, "2026.10", ["2026.06", "2026.10"])
    assert _check_edition_source(lib, "2026.06", ["2026.06", "2026.10"])
    assert _check_edition_source(lib, "2026.10", ["2026.10"])
    assert _check_edition_source(lib, "2026.10", ["2026.06", "2026.10", "2027.04"])

    previous = """[editions]
current = "2026.10"

[editions.sealed."2026.06"]
sealed_in = "0.1.0"
spec_sha256 = "checksum"
"""
    sealed = tomllib.loads(previous)["editions"]["sealed"]
    assert _known_editions(sealed, "2026.10") == ["2026.06", "2026.10"]
    dropped = {"2026.06": {**sealed["2026.06"], "dropped": "0.2 is a major break"}}
    assert _known_editions(dropped, "2026.10") == ["2026.10"]
    assert _check_dropped_editions(dropped, "2026.10") == []
    assert _check_dropped_editions({"2026.06": {"dropped": " "}}, "2026.10")
    assert _check_dropped_editions(dropped, "2026.06")

    assert not _changed_sealed_records(previous, sealed)
    assert not _changed_sealed_records(previous, dropped)
    for field, value in {"sealed_in": "0.2.0", "spec_sha256": "rewritten"}.items():
        changed = {name: dict(entry) for name, entry in sealed.items()}
        changed["2026.06"][field] = value
        assert _changed_sealed_records(previous, changed) == ["2026.06"]
    assert _changed_sealed_records(previous, {}) == ["2026.06"]
    assert not _changed_sealed_records("", {})
    workflow = """[workflow.editions."2026.06"]
status = "sealed"
sealed_in = "0.1.0"
spec_sha256 = "checksum"

[workflow.editions."2026.10"]
status = "provisional"
"""
    assert not _changed_sealed_records(workflow, sealed)
    assert _changed_sealed_records(workflow, {}) == ["2026.06"]

    assert not _check_rust_version("1.99", "1.99")
    assert not _check_rust_version({"version": "1.99.0"}, "1.99")
    assert _check_rust_version("1.100", "1.99")
    assert _check_rust_version("stable", "1.99")
    assert _check_rust_version(None, "1.99")
    assert _check_rust_version("1.99", None)
    header = VersionFile(Path("rlmesh.h"), '#define RLMESH_VERSION "{version}"')
    assert not _check_version_file(
        header, '#define RLMESH_VERSION "0.2.0-rc.1"\n', "0.2.0-rc.1"
    )
    assert _check_version_file(header, '#define RLMESH_VERSION "0.1.0"\n', "0.2.0")
    assert _check_version_file(header, "/* no macro */\n", "0.2.0")
    wheel = VersionFile(Path("pyproject.toml"), 'version = "{pep440}"')
    assert not _check_version_file(wheel, 'version = "0.2.0rc1"\n', "0.2.0-rc.1")

    print("policy self-check passed")


def validate_rlmesh_policy(*, repo_root: Path, manifest_path: Path) -> list[str]:
    errors: list[str] = []
    manifest = _read_toml(manifest_path)
    crates, default_members = registry_module.load_crates(repo_root)
    registry = Registry(repo_root, manifest, crates, default_members)

    editions = _required_table(manifest, "editions", errors)
    workspace_version = _workspace_version(repo_root / "Cargo.toml", errors)
    release_status = None
    if workspace_version is not None:
        try:
            release_status = registry_module.release_status(workspace_version)
        except ValueError:
            errors.append(
                f"workspace version {workspace_version!r} is not valid Rust SemVer"
            )
    workspace_dependencies = _workspace_dependencies(repo_root / "Cargo.toml", errors)

    for crate in registry.crates.values():
        if crate.publish and crate.name in workspace_dependencies:
            expected = f"={workspace_version}"
            actual = workspace_dependencies[crate.name]
            if actual != expected:
                errors.append(
                    f"workspace dependency {crate.name} is {actual}, expected {expected}"
                )

    errors.extend(_validate_published_crates(registry))
    errors.extend(_validate_components(registry))
    errors.extend(_validate_buf_policy(repo_root))
    errors.extend(_validate_editions(repo_root, editions, release_status))
    errors.extend(
        _validate_sealed_edition_retention(repo_root, manifest_path, editions)
    )
    errors.extend(_validate_adapters(repo_root, manifest.get("adapters", {})))
    errors.extend(_validate_python_public_modules(registry))
    errors.extend(_validate_api_surface(registry))
    errors.extend(_validate_doc_versions(registry, workspace_version))
    errors.extend(_validate_rust_version(repo_root))
    errors.extend(_validate_version_files(registry, workspace_version))

    return errors


def _validate_adapters(repo_root: Path, adapters: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for key in ("keys", "vectors"):
        if not isinstance(adapters.get(key), str):
            return [f"[adapters].{key} must be a path"]
    keys = repo_root / adapters["keys"]
    if not keys.exists():
        return [f"adapter metadata keys file missing: {keys}"]
    text = keys.read_text(encoding="utf-8")
    for const in ("ENV_METADATA_KEY", "MODEL_METADATA_KEY"):
        match = re.search(rf'{const}: &str = "(?P<value>[^"]+)"', text)
        if match is None:
            errors.append(f"{keys}: missing {const}")
        elif not match.group("value").startswith("rlmesh.adapters.v1."):
            errors.append(
                f"{keys}: {const} is {match.group('value')!r}; the adapter spec format is v1"
            )
    vectors = repo_root / adapters["vectors"]
    if not vectors.is_dir():
        errors.append(f"adapter conformance vectors missing: {vectors}")
    return errors


def _validate_python_public_modules(registry: Registry) -> list[str]:
    """Every shipped public (non-``_``) rlmesh module must define ``__all__``.

    Without ``__all__`` a module implicitly exports every non-underscore top-level
    name, so internal classes leak into IDE autocomplete/auto-import. The ``_``
    prefix hides private *modules*; ``__all__`` curates what the public ones
    expose.
    """
    errors: list[str] = []
    repo_root = registry.root
    try:
        pkg_root = registry.path("bindings.python.package")
    except KeyError:
        return ["[bindings.python].package must name the Python package directory"]
    if not pkg_root.is_dir():
        return [f"python package root missing: {pkg_root}"]
    for entry in sorted(pkg_root.iterdir()):
        name = entry.name
        if name.startswith("_"):
            continue
        if entry.is_file() and name.endswith(".py"):
            init = entry
        elif entry.is_dir() and (entry / "__init__.py").is_file():
            init = entry / "__init__.py"
        else:
            continue
        if not _defines_dunder_all(init):
            errors.append(
                f"{init.relative_to(repo_root)}: public module must define __all__ "
                "(curate the public surface; _-prefix internal modules)"
            )
    return errors


def _validate_published_crates(registry: Registry) -> list[str]:
    """The release publishes every publishable crate in dependency order."""
    publishable = {crate.name for crate in registry.crates.values() if crate.publish}
    errors: list[str] = []
    for name in sorted(publishable):
        for dep in sorted(registry.crates[name].deps - publishable):
            errors.append(f"published crate {name} depends on unpublished {dep}")
    if not errors:
        try:
            registry.published_crates()
        except ValueError as exc:
            errors.append(str(exc))
    return errors


def _task_names(repo_root: Path) -> set[str]:
    names = set(_read_toml(repo_root / "mise.toml").get("tasks", {}))
    tasks = repo_root / ".mise/tasks"
    names |= {
        path.relative_to(tasks).as_posix().replace("/", ":")
        for path in tasks.rglob("*")
        if path.is_file()
    }
    return names


def _validate_components(registry: Registry) -> list[str]:
    """Each binding, integration and check names real crates, paths and tasks."""
    errors: list[str] = []
    root = registry.root
    tasks = _task_names(root)
    tables = {"binding": "bindings", "integration": "integrations", "check": "checks"}
    for component in [*registry.components, *registry.checks]:
        prefix = f"[{tables[component.kind]}.{component.name}]"
        raw = registry.manifest[tables[component.kind]][component.name]
        if component.kind != "check":
            if component.path is None or not (root / component.path).is_dir():
                errors.append(f"{prefix}.path must be a directory in the repo")
            if component.test is None:
                errors.append(f"{prefix}.test must name the task that tests it")
        for crate in component.crates:
            if crate not in registry.crates:
                errors.append(f"{prefix}.crates names {crate}, not a workspace crate")
        for path in component.inputs:
            if not (root / path).exists():
                errors.append(f"{prefix}.inputs names {path}, which does not exist")
        if component.test is not None and component.test not in tasks:
            errors.append(f"{prefix}.test names {component.test}, not a mise task")
        for key in ("surface", "package"):
            if key in raw and not (root / raw[key]).exists():
                errors.append(f"{prefix}.{key} does not exist: {raw[key]}")
        binding = raw.get("binding")
        if binding is not None and binding not in registry.manifest.get("bindings", {}):
            errors.append(f"{prefix}.binding names {binding}, not a [bindings] entry")
    for name, fence in registry.manifest.get("fenced", {}).items():
        for crate in fence.get("crates", ()):
            if crate not in registry.crates:
                errors.append(
                    f"[fenced.{name}].crates names {crate}, not a workspace crate"
                )
    for key in ("all", "ci_all"):
        for path in registry.manifest.get("affected", {}).get(key, ()):
            if not (root / path).exists():
                errors.append(f"[affected].{key} names {path}, which does not exist")
    return errors


def _defines_dunder_all(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
            return True
    return False


EDITION_ARM_RE = re.compile(r'Edition::E\d{4}_\d{2} => "(?P<name>[0-9]{4}\.[0-9]{2})"')


def _edition_arms(lib_text: str) -> list[str]:
    """The editions the ``Edition`` enum names arms for, in source order."""
    return sorted(set(EDITION_ARM_RE.findall(lib_text)))


def _check_edition_source(lib_text: str, current: str, known: list[str]) -> list[str]:
    """The build knows exactly the manifest's editions and runs at its current one."""
    errors: list[str] = []
    constants = {
        match.group("name"): match.group("value")
        for match in STR_CONST_RE.finditer(lib_text)
    }
    if constants.get("CURRENT_WORKFLOW_EDITION") != current:
        errors.append(
            f"CURRENT_WORKFLOW_EDITION is {constants.get('CURRENT_WORKFLOW_EDITION')!r}, "
            f"[editions].current is {current!r}"
        )
    arms = _edition_arms(lib_text)
    if arms != sorted(known):
        errors.append(
            f"the Edition enum knows {arms}, but the current edition and the "
            f"undropped sealed ones are {sorted(known)}"
        )
    return errors


def _validate_buf_policy(repo_root: Path) -> list[str]:
    errors: list[str] = []
    buf_config = repo_root / "buf.yaml"
    if not buf_config.exists():
        errors.append("buf.yaml is required for proto lint and breaking-change policy")
    else:
        buf_lines = buf_config.read_text(encoding="utf-8").splitlines()
        if not any(line.split("#", 1)[0].strip() == "breaking:" for line in buf_lines):
            errors.append(
                "buf.yaml must include an active (uncommented) breaking-change policy"
            )

    return errors


def _known_editions(sealed: dict[str, Any], current: str) -> list[str]:
    """The editions a build knows: the current one and every sealed one not dropped."""
    kept = {
        name
        for name, entry in sealed.items()
        if not (isinstance(entry, dict) and "dropped" in entry)
    }
    return sorted(kept | {current})


def _validate_editions(
    repo_root: Path, editions: dict[str, Any], release_status: str | None
) -> list[str]:
    errors: list[str] = []
    sealed = editions.get("sealed", {})
    if not isinstance(sealed, dict):
        return ["[editions.sealed] must be a table of sealed editions"]
    current = editions.get("current")
    if not isinstance(current, str) or not EDITION_BASE_RE.match(current):
        errors.append("[editions].current must be `YYYY.MM` (zero-padded)")
        current = ""
    known = _known_editions(sealed, current)
    if current and max(known) != current:
        errors.append(
            f"[editions].current is {current!r}, but {max(known)!r} is newer; the "
            "current edition is the newest one a build knows"
        )
    if current and current not in sealed and release_status == "stable":
        errors.append(
            f"edition {current!r}: stable releases must not ship provisional "
            "editions; seal the edition first"
        )
    for edition in [current] if current and current not in sealed else []:
        if not (
            repo_root / registry_module.EDITION_SPEC.format(edition=edition)
        ).exists():
            errors.append(
                f"edition {edition!r}: {registry_module.EDITION_SPEC.format(edition=edition)} does not exist"
            )

    source = editions.get("source")
    if not isinstance(source, str) or not (repo_root / source).is_file():
        return [
            *errors,
            "[editions].source must name the file that defines the editions",
        ]
    lib = repo_root / source
    errors.extend(
        f"{lib.relative_to(repo_root)}: {error}"
        for error in _check_edition_source(
            lib.read_text(encoding="utf-8"), current, known
        )
    )

    for edition, entry in sealed.items():
        prefix = f'[editions.sealed."{edition}"]'
        if not isinstance(entry, dict):
            errors.append(f"{prefix} must be a table")
            continue
        if not EDITION_BASE_RE.match(edition):
            errors.append(f"{prefix}: an edition is named `YYYY.MM` (zero-padded)")
        sealed_in = entry.get("sealed_in")
        if not isinstance(sealed_in, str) or not STABLE_VERSION_RE.match(sealed_in):
            errors.append(
                f"{prefix}.sealed_in must be the stable (non-prerelease) version "
                "that sealed the edition"
            )
        spec = registry_module.EDITION_SPEC.format(edition=edition)
        spec_path = repo_root / spec
        if not spec_path.exists():
            errors.append(f"{prefix}: {spec} does not exist")
            continue
        try:
            actual = _canonical_spec_sha256(spec_path)
        except ValueError as exc:
            errors.append(f"{prefix}: {exc}")
            continue
        spec_sha256 = entry.get("spec_sha256")
        if not isinstance(spec_sha256, str):
            errors.append(f"{prefix}.spec_sha256 is required for sealed editions")
        elif actual != spec_sha256:
            errors.append(
                f"{prefix}: sealed spec {spec} canonical sha256 is {actual}, "
                f"the registry declares {spec_sha256}"
            )

    errors.extend(_check_dropped_editions(sealed, current))
    return errors


def _sealed_records(manifest_text: str) -> dict[str, dict[str, Any]]:
    """Each sealed edition's ``sealed_in`` and ``spec_sha256`` in a registry's text."""
    manifest = tomllib.loads(manifest_text)
    sealed = manifest.get("editions", {}).get("sealed")
    if sealed is None:
        sealed = {
            name: entry
            for name, entry in manifest.get("workflow", {}).get("editions", {}).items()
            if isinstance(entry, dict) and entry.get("status") == "sealed"
        }
    return {
        name: {field: entry.get(field) for field in SEAL_FIELDS}
        for name, entry in sealed.items()
        if isinstance(entry, dict)
    }


def _changed_sealed_records(
    previous_manifest_text: str, sealed: dict[str, Any]
) -> list[str]:
    """Find released seal records deleted, or changed alongside a spec or its checksum."""
    return sorted(
        edition
        for edition, record in _sealed_records(previous_manifest_text).items()
        if not isinstance(sealed.get(edition), dict)
        or any(sealed[edition].get(field) != record[field] for field in SEAL_FIELDS)
    )


def _check_dropped_editions(sealed: dict[str, Any], current: str) -> list[str]:
    """``dropped`` on a seal record is the one way a build stops knowing a sealed edition.

    A deliberate major break may drop a sealed edition, but only with its reason;
    the edition keeps its sealed record (and checked spec hash).
    """
    errors: list[str] = []
    for edition, entry in sealed.items():
        if not isinstance(entry, dict) or "dropped" not in entry:
            continue
        prefix = f'[editions.sealed."{edition}"].dropped'
        reason = entry["dropped"]
        if not isinstance(reason, str) or not reason.strip():
            errors.append(f"{prefix} must give the reason the edition is dropped")
        if edition == current:
            errors.append(f"{prefix}: the current edition cannot be dropped")
    return errors


def _validate_sealed_edition_retention(
    repo_root: Path, manifest_path: Path, editions: dict[str, Any]
) -> list[str]:
    """Keep every sealed record the last release tag had, unchanged.

    A build knows every sealed edition that is not dropped, so a sealed edition
    stays known as long as its record does. Comparing against the tag catches a
    deleted ``[editions.sealed."…"]`` table and a spec rewritten together with its
    checksum. Skipped when there is no tag yet (or no git).
    """
    tag = _last_release_tag(repo_root)
    if tag is None:
        return []
    try:
        tracked = manifest_path.relative_to(repo_root).as_posix()
    except ValueError:
        return []
    previous = _registry_at(repo_root, tag, tracked)
    sealed = editions.get("sealed", {})
    if previous is None or not isinstance(sealed, dict):
        return []
    return [
        f"sealed edition {edition!r} record differs from {tag}; "
        "sealed_in and spec_sha256 must remain unchanged, even when dropped"
        for edition in _changed_sealed_records(previous, sealed)
    ]


def _registry_at(repo_root: Path, tag: str, tracked: str) -> str | None:
    """The registry's text at a tag, under whichever name it had there."""
    names = _git_output(
        repo_root, ["log", "--follow", "--format=", "--name-only", "--", tracked]
    )
    for name in dict.fromkeys([tracked, *(names or "").split()]):
        text = _git_output(repo_root, ["show", f"{tag}:{name}"])
        if text is not None:
            return text
    return None


def _int_expr(expr: str) -> int | None:
    """Value of a Rust integer expression made of literals, ``*`` and ``+``."""

    def value(node: ast.expr) -> int | None:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult | ast.Add):
            left, right = value(node.left), value(node.right)
            if left is None or right is None:
                return None
            return left * right if isinstance(node.op, ast.Mult) else left + right
        return None

    try:
        return value(ast.parse(expr.strip(), mode="eval").body)
    except SyntaxError:
        return None


def _git_output(repo_root: Path, args: list[str]) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


def _last_release_tag(repo_root: Path) -> str | None:
    tag = _git_output(repo_root, ["describe", "--tags", "--abbrev=0", "--match", "v*"])
    return (tag.strip() or None) if tag is not None else None


def _validate_api_surface(registry: Registry) -> list[str]:
    errors: list[str] = []
    metadata_path = API_METADATA
    if not (registry.root / metadata_path).exists():
        errors.append(f"{metadata_path} does not exist")
    else:
        metadata = _read_json(registry.root / metadata_path)
        if "release_maturity" in metadata:
            errors.append(
                f"{metadata_path}: release_maturity comes from the workspace version"
            )
        if (
            metadata.get("package", {}).get("name")
            and metadata["package"]["name"] != "rlmesh"
        ):
            errors.append(f"{metadata_path}: package.name must be rlmesh")

    api = registry.manifest.get("api", {})
    for language, source_keys in NATIVE_API_SURFACES.items():
        table = api.get(language)
        prefix = f"[api.{language}]"
        if not isinstance(table, dict):
            errors.append(f"{prefix} must be a table")
            continue
        if table.get("stability") not in {"Preview", "Experimental"}:
            errors.append(f"{prefix}.stability must be Preview or Experimental")
        for key in ("summary", *source_keys):
            if not isinstance(table.get(key), str) or not table[key]:
                errors.append(f"{prefix}.{key} must be a non-empty string")
        header = table.get("header")
        if isinstance(header, str) and not (registry.root / header).exists():
            errors.append(f"{prefix}.header does not exist: {header}")
        if language != "rust" and not registry.manifest.get("bindings", {}).get(
            language, {}
        ).get("crates"):
            errors.append(
                f"[bindings.{language}].crates names the package {prefix} documents"
            )
    return errors


NATIVE_API_SURFACES = {
    "rust": ("crate",),
    "c": ("header", "standard"),
    "cpp": ("header", "standard", "namespace"),
}


def _workspace_version(path: Path, errors: list[str]) -> str | None:
    data = _read_toml(path)
    workspace = data.get("workspace")
    if not isinstance(workspace, dict):
        errors.append("root Cargo.toml is missing [workspace]")
        return None
    package = workspace.get("package")
    if not isinstance(package, dict):
        errors.append("root Cargo.toml is missing [workspace.package]")
        return None
    version = package.get("version")
    if not isinstance(version, str):
        errors.append("root Cargo.toml is missing [workspace.package].version")
        return None
    return version


def _workspace_dependencies(path: Path, errors: list[str]) -> dict[str, str]:
    data = _read_toml(path)
    workspace = data.get("workspace")
    if not isinstance(workspace, dict):
        return {}
    raw_dependencies = workspace.get("dependencies")
    if not isinstance(raw_dependencies, dict):
        errors.append("root Cargo.toml is missing [workspace.dependencies]")
        return {}

    dependencies: dict[str, str] = {}
    for name, raw in raw_dependencies.items():
        if (
            isinstance(raw, dict)
            and "path" in raw
            and isinstance(raw.get("version"), str)
        ):
            dependencies[name] = raw["version"]
    return dependencies


def _pep440(version: str) -> str:
    """PEP 440 spelling of a Rust SemVer version (mirrors bump_version.pep440)."""
    for tag, short in (("-alpha.", "a"), ("-beta.", "b"), ("-rc.", "rc")):
        if tag in version:
            base, suffix = version.split(tag, 1)
            return f"{base}{short}{suffix}"
    return version


def _validate_doc_versions(
    registry: Registry, workspace_version: str | None
) -> list[str]:
    """Every prerelease version literal in prose must equal the current release.

    ``bump_version.py`` rewrites these on a bump; this guard makes its "fails
    loudly if any version-bearing spot was missed" promise real — a stale ``rc.N``
    left in the docs is caught here, not shipped. Stable ``X.Y.Z`` literals are
    allowed (forward/historical references).
    """
    if workspace_version is None:
        return []
    allowed = {workspace_version, _pep440(workspace_version)}
    errors: list[str] = []
    repo_root = registry.root
    for path in registry.prose_files():
        stale = sorted(
            {
                match.group(0)
                for match in PRERELEASE_LITERAL_RE.finditer(
                    path.read_text(encoding="utf-8")
                )
                if match.group(0) not in allowed
            }
        )
        for literal in stale:
            errors.append(
                f"{path.relative_to(repo_root)}: stale version literal {literal!r}; "
                f"expected {workspace_version!r} — run `mise run bump`, or use "
                "release-neutral phrasing"
            )
    return errors


def _validate_rust_version(repo_root: Path) -> list[str]:
    mise_rust = _read_toml(repo_root / "mise.toml").get("tools", {}).get("rust")
    package = (
        _read_toml(repo_root / "Cargo.toml").get("workspace", {}).get("package", {})
    )
    return _check_rust_version(mise_rust, package.get("rust-version"))


def _validate_version_files(
    registry: Registry, workspace_version: str | None
) -> list[str]:
    """Every file a binding or integration lists as carrying the version has it."""
    if workspace_version is None:
        return []
    errors: list[str] = []
    for entry in registry.version_files():
        errors.extend(
            _check_version_file(
                entry,
                (registry.root / entry.path).read_text(encoding="utf-8"),
                workspace_version,
            )
            if (registry.root / entry.path).is_file()
            else [f"{entry.path}: listed in version_files but missing"]
        )
    return errors


def _check_version_file(
    entry: VersionFile, text: str, workspace_version: str
) -> list[str]:
    expected = entry.render(workspace_version)
    if expected in text:
        return []
    return [
        f"{entry.path} does not contain {expected!r}; the workspace version is "
        f"{workspace_version!r} and tools/release/bump_version.py keeps them equal"
    ]


def _check_rust_version(mise_rust: Any, rust_version: Any) -> list[str]:
    """``[workspace.package].rust-version`` must equal the mise rust toolchain.

    Rust has no compatibility promise yet, so the MSRV is not a separate floor:
    it moves with the toolchain CI builds on. Compared at major.minor.
    """
    toolchain = mise_rust.get("version") if isinstance(mise_rust, dict) else mise_rust
    if not isinstance(toolchain, str) or not re.match(r"^\d+\.\d+", toolchain):
        return [f"mise.toml [tools].rust must pin a numeric version, got {toolchain!r}"]
    if not isinstance(rust_version, str):
        return ["root Cargo.toml is missing [workspace.package].rust-version"]
    if toolchain.split(".")[:2] != rust_version.split(".")[:2]:
        return [
            f"Cargo.toml rust-version is {rust_version!r} but mise.toml pins rust "
            f"{toolchain!r}; keep them in lockstep"
        ]
    return []


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _required_table(
    data: dict[str, Any], key: str, errors: list[str]
) -> dict[str, Any]:
    table = data.get(key)
    if not isinstance(table, dict):
        errors.append(f"missing [{key}] table")
        return {}
    return table


if __name__ == "__main__":
    raise SystemExit(main())
