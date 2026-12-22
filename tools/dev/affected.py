"""Run only the tests a change can affect: the fast local loop for `test:affected`.

usage: affected.py [--base REF] [--dry-run] [--ci]

Changed files are everything that differs from the merge base with the base,
including uncommitted and untracked files. The base is the first of --base,
RLMESH_AFFECTED_BASE (a thread's starting commit), the branch's upstream when
the branch is not the default branch, and origin/main.

A changed file under a workspace crate selects that crate and every workspace
crate that depends on it, unless it is test code only that crate compiles
(`Registry.is_test_path`); Rust tests for the selection run under nextest. A
binding or integration of `registry.toml` is affected when a file under its
path or inputs changes or the selection reaches one of its crates. Python runs
the changed test files, or the directory of a changed `conftest.py`, when
nothing else in Python changed, and the whole `test:python` otherwise. A
`[suites.*]` entry is affected when a file under its inputs changes or the
selection reaches one of its crates; a Python test file under a suite's inputs
runs only there. Affected
suites marked `affected` run; the other affected bindings and suites are named
with the task that tests them. Workspace-wide inputs select everything. With
--ci, the plan also covers the `[checks]` CI runs only when affected.

This is a local shortcut, not a gate: doctests, the installed-wheel system
tests and wheel builds are left to `test:ci`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import registry
from registry import Registry

ROOT = Path(__file__).resolve().parents[2]
PYTHON = "python"
BASE_ENV = "RLMESH_AFFECTED_BASE"
DEFAULT_BASE = "origin/main"
SOURCE = "source change"
TEST_ONLY = "test-only change"


@dataclass(frozen=True)
class Plan:
    """What a change affects.

    `rust` maps each selected crate to why it was selected (None for all).
    `pytest` is the Python test files and directories to run, None for the whole
    `test:python`, empty for none.
    """

    rust: dict[str, str] | None
    components: tuple[str, ...] = ()
    checks: tuple[str, ...] = ()
    pytest: tuple[str, ...] | None = ()
    suites: tuple[str, ...] = ()
    trigger: str | None = None

    @property
    def python(self) -> bool:
        return self.pytest != ()

    def describe(self, inventory: Registry) -> str:
        if self.rust is None:
            lines = [f"rust: all ({self.trigger} is a workspace-wide input)"]
        else:
            lines = [f"rust: {len(self.rust) or 'none'}"]
            lines += [f"  {name}: {self.rust[name]}" for name in sorted(self.rust)]
        python = inventory.component(PYTHON)
        if self.pytest is None:
            lines.append(f"{PYTHON}: all (mise run {python.test})")
        elif self.pytest:
            lines.append(f"{PYTHON}: {' '.join(self.pytest)}")
        else:
            lines.append(f"{PYTHON}: no")
        named = [
            component
            for component in [*inventory.components, *inventory.suites]
            if component.name in (*self.components, *self.suites)
            and component.name != PYTHON
        ]
        for component in named:
            ran = "" if component.affected else "not run here: "
            lines.append(f"{component.name}: yes ({ran}mise run {component.test})")
        lines += [f"{name}: yes" for name in self.checks]
        return "\n".join(lines)


def plan(changed: list[str], inventory: Registry, *, ci: bool = False) -> Plan:
    checks = inventory.checks if ci else []

    def touched(entries: tuple[str, ...]) -> str | None:
        return next(
            (
                path
                for path in changed
                for entry in entries
                if registry.under(path, entry)
            ),
            None,
        )

    trigger = touched(inventory.workspace_inputs())
    if trigger is not None:
        return Plan(
            rust=None,
            components=tuple(component.name for component in inventory.components),
            checks=tuple(check.name for check in checks),
            pytest=None,
            suites=tuple(suite.name for suite in inventory.suites),
            trigger=trigger,
        )

    owners = {path: inventory.owner(path) for path in changed}
    tested = {
        owner
        for path, owner in owners.items()
        if owner is not None and inventory.is_test_path(path)
    }
    sources = {
        owner
        for path, owner in owners.items()
        if owner is not None and not inventory.is_test_path(path)
    }
    rust = {
        name: SOURCE if parent is None else f"dependent of {parent}"
        for name, parent in inventory.dependents_by(sources).items()
    }
    for name in tested:
        rust.setdefault(name, TEST_ONLY)

    def affected(component: registry.Component) -> bool:
        return bool(rust.keys() & set(component.crates)) or any(
            component.touched_by(path) for path in changed
        )

    ci_wide = touched(inventory.workspace_inputs(ci=ci)) is not None
    components = tuple(
        component.name
        for component in inventory.components
        if ci_wide or affected(component)
    )
    pytest: tuple[str, ...] | None = ()
    if ci_wide:
        pytest = None
    elif PYTHON in components:
        pytest = python_tests(changed, inventory, rust)
    return Plan(
        rust=rust,
        components=components,
        checks=tuple(check.name for check in checks if ci_wide or affected(check)),
        pytest=pytest,
        suites=tuple(suite.name for suite in inventory.suites if affected(suite)),
    )


def python_tests(
    changed: list[str], inventory: Registry, rust: dict[str, str]
) -> tuple[str, ...] | None:
    """The Python test files and directories a change needs, or None for the whole suite."""
    python = inventory.component(PYTHON)
    if rust.keys() & set(python.crates):
        return None
    tests = PurePosixPath(inventory.get(f"bindings.{PYTHON}.tests"))
    targets: set[PurePosixPath] = set()
    for path in changed:
        if not python.touched_by(path):
            continue
        file = PurePosixPath(path)
        if not file.is_relative_to(tests):
            return None
        if any(suite.touched_by(path) for suite in inventory.suites):
            continue
        if file.name == "conftest.py" and file.parent != tests:
            targets.add(file.parent)
        elif file.suffix == ".py" and (
            file.name.startswith("test_") or file.stem.endswith("_test")
        ):
            targets.add(file)
        else:
            return None
    return tuple(
        target.as_posix()
        for target in sorted(targets)
        if not any(other in target.parents for other in targets)
    )


def resolve_base(
    cli: str | None,
    env: str | None,
    branch: str | None,
    upstream: str | None,
    default: str,
) -> tuple[str, str]:
    """The ref to diff against and the rule that chose it; the first rule that applies wins."""
    if cli:
        return cli, "--base"
    if env:
        return env, BASE_ENV
    if upstream and branch and branch != default.split("/", 1)[-1]:
        return upstream, f"upstream of {branch}"
    return default, "default branch"


def write_github_output(
    selection: Plan, changed: list[str], inventory: Registry, path: Path
) -> None:
    """Append `name=true|false` lines to a GitHub Actions output file.

    A CI check is true when the plan has it, a binding or integration when a
    file under its own path or inputs changed.
    """
    selected = {
        check.name: check.name in selection.checks for check in inventory.checks
    }
    for component in inventory.components:
        selected[component.name] = any(map(component.touched_by, changed))
    with path.open("a") as output:
        for name, value in selected.items():
            output.write(f"{name}={str(value).lower()}\n")


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout


def git_or_none(*args: str) -> str | None:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def base_from_git(cli: str | None) -> tuple[str, str]:
    branch = git_or_none("symbolic-ref", "--short", "-q", "HEAD")
    upstream = git_or_none(
        "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}"
    )
    default = (
        git_or_none("symbolic-ref", "--short", "-q", "refs/remotes/origin/HEAD")
        or DEFAULT_BASE
    )
    return resolve_base(cli, os.environ.get(BASE_ENV), branch, upstream, default)


def merge_base(base: str) -> str:
    return git("merge-base", "HEAD", base).strip()


def changed_files(base: str) -> list[str]:
    tracked = git("diff", "--name-only", merge_base(base)).splitlines()
    untracked = git("ls-files", "--others", "--exclude-standard").splitlines()
    return sorted(set(tracked) | set(untracked))


def run(command: list[str], env: dict[str, str] | None = None) -> int:
    print(f"$ {' '.join(command)}", flush=True)
    return subprocess.run(command, cwd=ROOT, env=env).returncode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", help=f"diff against REF (default: see {BASE_ENV})")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--ci", action="store_true", help="also plan the CI checks")
    parser.add_argument("--github-output", type=Path)
    args = parser.parse_args()

    base, rule = base_from_git(args.base)
    changed = changed_files(base)
    inventory = registry.load(ROOT)
    selection = plan(changed, inventory, ci=args.ci)
    print(f"base: {base} ({rule})")
    print(f"{len(changed)} changed file(s)\n{selection.describe(inventory)}")
    if args.github_output is not None:
        write_github_output(selection, changed, inventory, args.github_output)
    if args.dry_run:
        return

    suites = [
        inventory.component(name)
        for name in selection.suites
        if inventory.component(name).affected
    ]
    extension = set(inventory.component(PYTHON).crates)
    embeds = selection.rust is None or bool(extension.intersection(selection.rust))
    if (embeds or selection.python or suites) and run(["uv", "sync", "--group", "dev"]):
        sys.exit(1)
    env = dict(os.environ, PYTHONPATH=sysconfig.get_path("purelib"))
    status = 0
    if selection.rust is None:
        status |= run(["cargo", "nextest", "run", "--workspace", "--all-targets"], env)
    elif selection.rust:
        packages = [
            arg
            for name in sorted(selection.rust)
            for arg in ("-p", f"{name}@{inventory.crates[name].version}")
        ]
        status |= run(["cargo", "nextest", "run", "--all-targets", *packages], env)
    if selection.python:
        status |= run(["python/tools/rebuild_ext_if_stale.sh"])
    if selection.pytest is None:
        status |= run(
            ["mise", "run", inventory.component(PYTHON).test or "test:python"]
        )
    elif selection.pytest:
        existing = [target for target in selection.pytest if (ROOT / target).exists()]
        if existing:
            status |= run(["uv", "run", "pytest", *existing, "-q"])
    for suite in suites:
        status |= run(["mise", "run", suite.test or suite.name])
    sys.exit(1 if status else 0)


if __name__ == "__main__":
    main()
