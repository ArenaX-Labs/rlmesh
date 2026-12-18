#!/usr/bin/env python3
"""The repo's one inventory: `registry.toml` joined with the Cargo workspace.

`registry.toml` names each language binding and host integration
(`[bindings.*]`, `[integrations.*]`), the CI checks tied to crates
(`[checks.*]`), the test suites tied to paths outside them (`[suites.*]`), the
crates `test:mutants` mutates (`[mutants.*]`) and the files that carry the
release version. `Cargo.toml`'s
`[workspace]` names the crates, where they live, which ones publish and the
release version. Every script and task takes crate names and paths from here.

usage: registry.py get KEY [--flag FLAG] [--sep SEP]
       registry.py crate-dirs
       registry.py publish-order [--flag FLAG]

`get` prints the value at a dotted key (`checks.sansio.crates`), a list joined
by SEP (default a space) or with FLAG before each item (`--flag=-p`).
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import tomllib

ROOT = Path(__file__).resolve().parents[1]
FILE = "registry.toml"
EDITION_SPEC = "docs/editions/{edition}.md"
DEPENDENCY_TABLES = ("dependencies", "build-dependencies")
DEV_DEPENDENCY_TABLE = "dev-dependencies"
PYTHON = "python"
SEMVER = re.compile(r"^(\d+)\.(\d+)\.\d+(?:-(alpha|beta|rc)\.\d+)?$")


@dataclass(frozen=True)
class Crate:
    """One Cargo workspace member."""

    name: str
    dir: PurePosixPath
    version: str
    publish: bool
    deps: frozenset[str]
    dev_deps: frozenset[str]

    @property
    def manifest(self) -> PurePosixPath:
        return self.dir / "Cargo.toml"


@dataclass(frozen=True)
class VersionFile:
    """A file holding the release version, and the text around it.

    `text` is literal apart from `{version}` (SemVer) or `{pep440}`.
    """

    path: PurePosixPath
    text: str

    def render(self, version: str) -> str:
        return self.text.replace("{version}", version).replace(
            "{pep440}", pep440(version)
        )


@dataclass(frozen=True)
class Component:
    """A language binding, a host integration, a CI check or a test suite."""

    name: str
    kind: str
    path: PurePosixPath | None = None
    crates: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    test: str | None = None
    affected: bool = False
    version_files: tuple[VersionFile, ...] = ()

    def touched_by(self, changed: str) -> bool:
        prefixes = [*self.inputs, *([self.path.as_posix()] if self.path else [])]
        return any(under(changed, prefix) for prefix in prefixes)


@dataclass(frozen=True)
class MutantsCrate:
    """A crate `test:mutants` mutates, with its nextest arguments, excluded tests and file scope."""

    name: str
    args: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    files: tuple[str, ...] = ()


@dataclass(frozen=True)
class Registry:
    root: Path
    manifest: dict[str, Any]
    crates: dict[str, Crate]
    default_members: frozenset[str] = field(default_factory=frozenset)

    @property
    def version(self) -> str:
        """The release version: `[workspace.package].version` in SemVer."""
        return workspace_version(self.root)

    def python_package(self) -> tuple[str, str]:
        """The PyPI name and version, from the Python binding's `pyproject.toml`."""
        path = self.component(PYTHON).path
        assert path is not None
        project = tomllib.loads(
            (self.root / path / "pyproject.toml").read_text(encoding="utf-8")
        )["project"]
        return project["name"], project["version"]

    @property
    def bindings(self) -> list[Component]:
        return self._components("bindings", "binding")

    @property
    def integrations(self) -> list[Component]:
        return self._components("integrations", "integration")

    @property
    def checks(self) -> list[Component]:
        return self._components("checks", "check")

    @property
    def suites(self) -> list[Component]:
        """Test suites tied to paths no crate or binding owns."""
        return self._components("suites", "suite")

    @property
    def components(self) -> list[Component]:
        """Bindings and integrations: what has a directory, tests and a version."""
        return [*self.bindings, *self.integrations]

    def component(self, name: str) -> Component:
        for component in [*self.components, *self.checks, *self.suites]:
            if component.name == name:
                return component
        raise KeyError(name)

    def _components(self, table: str, kind: str) -> list[Component]:
        return [
            Component(
                name=name,
                kind=kind,
                path=PurePosixPath(raw["path"]) if "path" in raw else None,
                crates=tuple(raw.get("crates", ())),
                inputs=tuple(raw.get("inputs", ())),
                test=raw.get("test"),
                affected=bool(raw.get("affected", False)),
                version_files=tuple(_version_files(raw)),
            )
            for name, raw in self.manifest.get(table, {}).items()
        ]

    @property
    def mutants(self) -> dict[str, MutantsCrate]:
        """`[mutants.*]`: the crates `test:mutants` may mutate.

        Raises ValueError for a crate that is not a workspace member.
        """
        table = self.manifest.get("mutants", {})
        unknown = sorted(set(table) - set(self.crates))
        if unknown:
            raise ValueError(
                f"[mutants] names {', '.join(unknown)}, not a workspace crate"
            )
        return {
            name: MutantsCrate(
                name=name,
                args=tuple(raw.get("args", ())),
                exclude=tuple(raw.get("exclude", ())),
                files=tuple(raw.get("files", ())),
            )
            for name, raw in table.items()
        }

    def workspace_inputs(self, *, ci: bool = False) -> tuple[str, ...]:
        """Paths whose change affects everything (with `ci`, every CI check too)."""
        affected = self.manifest.get("affected", {})
        return tuple(affected.get("all", ())) + (
            tuple(affected.get("ci_all", ())) if ci else ()
        )

    def owner(self, path: str) -> str | None:
        """The crate whose directory most specifically contains path."""
        best: Crate | None = None
        for crate in self.crates.values():
            if under(path, crate.dir.as_posix()) and (
                best is None or len(crate.dir.parts) > len(best.dir.parts)
            ):
                best = crate
        return None if best is None else best.name

    def is_test_path(self, path: str) -> bool:
        """A Rust file compiled only into its crate's own tests, so no dependent sees it.

        That is a `.rs` file in the crate's `tests/`, in a `tests/` directory
        under `src/`, or named `tests.rs`. Other files under `tests/` are
        fixtures that other crates and bindings may read, so they count as source.
        """
        owner = self.owner(path)
        if owner is None or not path.endswith(".rs"):
            return False
        parts = PurePosixPath(path).relative_to(self.crates[owner].dir).parts
        if parts[0] == "tests":
            return True
        return parts[0] == "src" and ("tests" in parts[1:-1] or parts[-1] == "tests.rs")

    def dependents(self, names: set[str]) -> set[str]:
        """names plus every workspace crate that depends on one, dev-dependencies included."""
        return set(self.dependents_by(names))

    def dependents_by(self, names: set[str]) -> dict[str, str | None]:
        """`dependents(names)`, each mapped to the selected crate it depends on (None for names)."""
        reached: dict[str, str | None] = dict.fromkeys(sorted(names))
        queue = deque(sorted(names))
        while queue:
            current = queue.popleft()
            for crate in sorted(self.crates.values(), key=lambda crate: crate.name):
                if crate.name not in reached and current in (
                    crate.deps | crate.dev_deps
                ):
                    reached[crate.name] = current
                    queue.append(crate.name)
        return reached

    def published_crates(self) -> list[str]:
        """The crates Cargo may publish, in dependency order."""
        published = {crate.name for crate in self.crates.values() if crate.publish}
        order: list[str] = []
        remaining = set(published)
        while remaining:
            ready = sorted(
                name
                for name in remaining
                if not (self.crates[name].deps & remaining) - {name}
            )
            if not ready:
                raise ValueError(
                    f"published crates depend on each other in a cycle: {sorted(remaining)}"
                )
            order += ready
            remaining -= set(ready)
        return order

    def release_label(self, name: str) -> str:
        """The release label of a measured binding or integration.

        `label` in its `[bindings.*]` or `[integrations.*]` table, else the lowercased
        `stability` of its `[api.*]` table, else `unreleased`.
        """
        for table in ("bindings", "integrations"):
            raw = self.manifest.get(table, {}).get(name)
            if raw is not None and "label" in raw:
                return _label(raw["label"], f"[{table}.{name}].label")
        api = self.manifest.get("api", {}).get(name)
        if api is not None and "stability" in api:
            return _label(api["stability"].lower(), f"[api.{name}].stability")
        return "unreleased"

    def version_files(self) -> list[VersionFile]:
        """Every file outside the Cargo manifests that carries the release version."""
        return [
            entry for component in self.components for entry in component.version_files
        ]

    def prose_files(self) -> list[Path]:
        """Prose whose version literals track the release.

        The docs (apart from the edition specs, which name the version they were
        sealed in), every README of a crate, binding, integration or example, and
        the top-level README.
        """
        files = [self.root / "README.md"]
        files += [self.root / crate.dir / "README.md" for crate in self.crates.values()]
        files += [
            self.root / component.path / "README.md"
            for component in self.components
            if component.path is not None
        ]
        files += sorted((self.root / "examples").rglob("README.md"))
        files += [
            md
            for md in sorted((self.root / "docs").rglob("*.md"))
            if not md.relative_to(self.root).as_posix().startswith("docs/editions/")
        ]
        return sorted({path for path in files if path.is_file()})

    def get(self, key: str) -> Any:
        value: Any = self.manifest
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                raise KeyError(key)
            value = value[part]
        return value

    def path(self, key: str) -> Path:
        """The repo path stored at a dotted key."""
        return self.root / self.get(key)


def header_dirs(root: Path = ROOT) -> tuple[Path, Path]:
    """The include directories of the C header and of the C++ wrapper over it."""
    surfaces = load(root).manifest["api"]
    return (root / surfaces["c"]["header"]).parent, (
        root / surfaces["cpp"]["header"]
    ).parent


def workspace_version(root: Path = ROOT) -> str:
    workspace = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    return str(workspace["workspace"]["package"]["version"])


def release_status(version: str) -> str:
    """`alpha`, `beta` or `rc` for a pre-release, else `stable`."""
    match = SEMVER.match(version)
    if match is None:
        raise ValueError(f"not a SemVer version: {version!r}")
    return match.group(3) or "stable"


def package_family(version: str) -> str:
    """`0.<minor>` before 1.0, then the major."""
    match = SEMVER.match(version)
    if match is None:
        raise ValueError(f"not a SemVer version: {version!r}")
    major, minor = match.group(1), match.group(2)
    return f"0.{minor}" if major == "0" else major


def pep440(version: str) -> str:
    for tag, short in (("-alpha.", "a"), ("-beta.", "b"), ("-rc.", "rc")):
        if tag in version:
            base, suffix = version.split(tag, 1)
            return f"{base}{short}{suffix}"
    return version


RELEASE_LABELS = ("stable", "preview", "experimental", "unreleased")


def _label(value: str, where: str) -> str:
    if value not in RELEASE_LABELS:
        raise ValueError(
            f"{where} is {value!r}; a release label is one of {', '.join(RELEASE_LABELS)}"
        )
    return value


def under(path: str, prefix: str) -> bool:
    prefix = prefix.rstrip("/")
    return path == prefix or path.startswith(prefix + "/")


def _version_files(table: dict[str, Any]) -> list[VersionFile]:
    return [
        VersionFile(PurePosixPath(entry["file"]), entry["text"])
        for entry in table.get("version_files", ())
    ]


def _dependency_names(tables: list[dict[str, Any]]) -> set[str]:
    return {
        spec.get("package", name) if isinstance(spec, dict) else name
        for table in tables
        for name, spec in table.items()
    }


def load_crates(root: Path) -> tuple[dict[str, Crate], frozenset[str]]:
    """The Cargo workspace's members and its default members, read from the manifests."""
    workspace = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))[
        "workspace"
    ]
    package_defaults = workspace.get("package", {})

    def inherited(package: dict[str, Any], key: str, default: Any) -> Any:
        value = package.get(key, default)
        if isinstance(value, dict) and value.get("workspace") is True:
            return package_defaults.get(key, default)
        return value

    raw: dict[str, tuple[PurePosixPath, dict[str, Any]]] = {}
    for pattern in workspace["members"]:
        for manifest in sorted(root.glob(f"{pattern}/Cargo.toml")):
            cargo = tomllib.loads(manifest.read_text(encoding="utf-8"))
            directory = PurePosixPath(manifest.parent.relative_to(root).as_posix())
            raw[cargo["package"]["name"]] = (directory, cargo)

    crates: dict[str, Crate] = {}
    for name, (directory, cargo) in raw.items():
        targets = list(cargo.get("target", {}).values())
        deps = _dependency_names(
            [
                source.get(kind, {})
                for source in [cargo, *targets]
                for kind in DEPENDENCY_TABLES
            ]
        )
        dev_deps = _dependency_names(
            [source.get(DEV_DEPENDENCY_TABLE, {}) for source in [cargo, *targets]]
        )
        package = cargo["package"]
        crates[name] = Crate(
            name=name,
            dir=directory,
            version=str(inherited(package, "version", "")),
            publish=inherited(package, "publish", True) is not False,
            deps=frozenset(deps & raw.keys()) - {name},
            dev_deps=frozenset(dev_deps & raw.keys()) - {name},
        )
    by_dir = {crate.dir.as_posix(): crate.name for crate in crates.values()}
    default_members = frozenset(
        by_dir[path] for path in workspace.get("default-members", ()) if path in by_dir
    )
    return crates, default_members


def load(root: Path = ROOT) -> Registry:
    manifest = tomllib.loads((root / FILE).read_text(encoding="utf-8"))
    crates, default_members = load_crates(root)
    return Registry(root, manifest, crates, default_members)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("get", help="print the value at a dotted key")
    get.add_argument("key")
    get.add_argument("--flag", help="print FLAG before each item of a list")
    get.add_argument("--sep", default=" ", help="separator between list items")
    commands.add_parser("crate-dirs", help="print every workspace crate's directory")
    order = commands.add_parser(
        "publish-order", help="print the published crates in dependency order"
    )
    order.add_argument("--flag", help="print FLAG before each crate")
    args = parser.parse_args(argv)

    registry = load()
    if args.command == "crate-dirs":
        value: Any = sorted(crate.dir.as_posix() for crate in registry.crates.values())
    elif args.command == "publish-order":
        value = registry.published_crates()
    else:
        try:
            value = registry.get(args.key)
        except KeyError:
            print(f"{FILE} has no {args.key}", file=sys.stderr)
            return 1
    if not isinstance(value, list):
        print(value)
        return 0
    items = [str(item) for item in value]
    flag = getattr(args, "flag", None)
    if flag:
        items = [part for item in items for part in (flag, item)]
    print((" " if flag else getattr(args, "sep", " ")).join(items))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
