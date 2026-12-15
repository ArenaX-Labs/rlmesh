"""Run only the tests a change can affect: the fast local loop for `test:affected`.

usage: affected.py [--base REF] [--dry-run] [--ci]

Changed files are everything that differs from the merge base with REF
(default origin/main), including uncommitted and untracked files. A changed
file under a workspace crate selects that crate and every workspace crate that
depends on it; Rust tests for the selection run under nextest. A binding or
integration of `rlmesh.toml` is affected when a file under its path or inputs
changes or the selection reaches one of its crates. The Python tests run when
Python is affected; the other affected bindings are named with the task that
tests them. Workspace-wide inputs select everything. With --ci, the plan also
covers the `[checks]` CI runs only when affected.

This is a local shortcut, not a gate: doctests, the system harness, and wheel
builds are left to `test:ci` (or `ci:remote`).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import registry
from registry import Registry

ROOT = Path(__file__).resolve().parents[2]
PYTHON = "python"


@dataclass(frozen=True)
class Plan:
    """What a change affects: crates (None for all), bindings, integrations, checks."""

    rust: list[str] | None
    components: tuple[str, ...] = ()
    checks: tuple[str, ...] = ()

    @property
    def python(self) -> bool:
        return PYTHON in self.components

    def describe(self, inventory: Registry) -> str:
        rust = "all" if self.rust is None else (" ".join(self.rust) or "none")
        lines = [f"rust: {rust}"]
        for component in inventory.components:
            if component.name not in self.components:
                continue
            ran = (
                ""
                if component.affected
                else f" (not run here: mise run {component.test})"
            )
            lines.append(f"{component.name}: yes{ran}")
        if PYTHON not in self.components:
            lines.append(f"{PYTHON}: no")
        lines += [f"{name}: yes" for name in self.checks]
        return "\n".join(lines)


def plan(changed: list[str], inventory: Registry, *, ci: bool = False) -> Plan:
    checks = inventory.checks if ci else []

    def touches(entries: tuple[str, ...]) -> bool:
        return any(registry.under(path, entry) for path in changed for entry in entries)

    if touches(inventory.workspace_inputs()):
        return Plan(
            rust=None,
            components=tuple(component.name for component in inventory.components),
            checks=tuple(check.name for check in checks),
        )

    owners = {inventory.owner(path) for path in changed}
    selected = inventory.dependents({name for name in owners if name is not None})

    def affected(component: registry.Component) -> bool:
        return bool(selected.intersection(component.crates)) or any(
            component.touched_by(path) for path in changed
        )

    ci_wide = touches(inventory.workspace_inputs(ci=ci))
    return Plan(
        rust=sorted(selected),
        components=tuple(
            component.name
            for component in inventory.components
            if ci_wide or affected(component)
        ),
        checks=tuple(check.name for check in checks if ci_wide or affected(check)),
    )


def write_github_output(selection: Plan, inventory: Registry, path: Path) -> None:
    """Append `name=true|false` for each check, binding and integration to a GitHub Actions output file."""
    with path.open("a") as output:
        for check in inventory.checks:
            output.write(
                f"{check.name}={str(check.name in selection.checks).lower()}\n"
            )
        for component in inventory.components:
            affected = component.name in selection.components
            output.write(f"{component.name}={str(affected).lower()}\n")


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout


def changed_files(base: str) -> list[str]:
    merge_base = git("merge-base", "HEAD", base).strip()
    tracked = git("diff", "--name-only", merge_base).splitlines()
    untracked = git("ls-files", "--others", "--exclude-standard").splitlines()
    return sorted(set(tracked) | set(untracked))


def run(command: list[str], env: dict[str, str] | None = None) -> int:
    print(f"$ {' '.join(command)}", flush=True)
    return subprocess.run(command, cwd=ROOT, env=env).returncode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", default="origin/main")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--ci", action="store_true", help="also plan the CI checks")
    parser.add_argument("--github-output", type=Path)
    args = parser.parse_args()

    changed = changed_files(args.base)
    inventory = registry.load(ROOT)
    selection = plan(changed, inventory, ci=args.ci)
    print(
        f"{len(changed)} changed file(s) since {args.base}\n{selection.describe(inventory)}"
    )
    if args.github_output is not None:
        write_github_output(selection, inventory, args.github_output)
    if args.dry_run:
        return

    extension = set(inventory.component(PYTHON).crates)
    embeds = selection.rust is None or bool(extension.intersection(selection.rust))
    if (embeds or selection.python) and run(
        [sys.executable, str(ROOT / "tools/dev/python_synced.py"), "--sync"]
    ):
        sys.exit(1)
    env = dict(os.environ, PYTHONPATH=sysconfig.get_path("purelib"))
    status = 0
    if selection.rust is None:
        status |= run(["cargo", "nextest", "run", "--workspace", "--all-targets"], env)
    elif selection.rust:
        packages = [
            arg
            for name in selection.rust
            for arg in ("-p", f"{name}@{inventory.crates[name].version}")
        ]
        status |= run(["cargo", "nextest", "run", "--all-targets", *packages], env)
    if selection.python:
        status |= run(["python/tools/rebuild_ext_if_stale.sh"])
        status |= run(
            ["mise", "run", inventory.component(PYTHON).test or "test:python"]
        )
    sys.exit(1 if status else 0)


if __name__ == "__main__":
    main()
