"""Mutate the code a change touched and fail when no test notices: `test:mutants`.

usage: mutants.py [--base REF] [--dry-run] [--file PATH]... [-j N]

The base is `test:affected`'s (affected.py). Each `[mutants.*]` crate of
`registry.toml` that owns a changed Rust source file, test code aside, runs
`cargo mutants --in-diff` over the diff from the merge base to the working
tree, untracked files included, with that crate's nextest arguments. --file
mutates whole files instead of a diff. The options common to every crate are
in `.cargo/mutants.toml`; results land in `target/mutants/changed/<crate>`.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import sysconfig
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import affected
import registry
from registry import MutantsCrate, Registry

ROOT = affected.ROOT
OUTPUT = PurePosixPath("target/mutants/changed")
OUTCOMES = ("caught", "missed", "timeout", "unviable")
SURVIVED = ("missed", "timeout")
REPORTED_EXITS = {0, 2, 3}
BASELINE_FAILED = 4
UNAVAILABLE = (
    "cargo mutants is not available: run `mise install` "
    "(cargo-mutants ships no macOS arm64 build; there, `cargo install --locked cargo-mutants`)"
)


@dataclass(frozen=True)
class Result:
    """One crate's run: cargo-mutants' exit status and the mutant names per outcome."""

    crate: str
    status: int
    outcomes: dict[str, list[str]]


def touched_crates(changed: Iterable[str], inventory: Registry) -> list[str]:
    """The `[mutants]` crates owning a changed Rust file that is not test code."""
    mutable = inventory.mutants
    owners = {
        inventory.owner(path)
        for path in changed
        if path.endswith(".rs") and not inventory.is_test_path(path)
    }
    return sorted(name for name in owners if name in mutable)


def file_crates(files: Sequence[str], inventory: Registry) -> dict[str, list[str]]:
    """Each `[mutants]` crate and the given files it owns.

    Raises ValueError for a file no `[mutants]` crate owns.
    """
    mutable = inventory.mutants
    selected: dict[str, list[str]] = {}
    for path in files:
        owner = inventory.owner(path)
        if owner not in mutable:
            raise ValueError(
                f"{path} is in no crate that [mutants] in registry.toml names"
            )
        selected.setdefault(owner, []).append(path)
    return dict(sorted(selected.items()))


def nextest_args(crate: MutantsCrate) -> list[str]:
    excluded = ["-E", f"not ({' | '.join(crate.exclude)})"] if crate.exclude else []
    return [*crate.args, *excluded]


def command(
    crate: MutantsCrate,
    *,
    diff: PurePosixPath | None = None,
    files: Sequence[str] = (),
    jobs: int = 2,
    list_only: bool = False,
) -> list[str]:
    """The cargo-mutants invocation for one crate, or its `--list` when list_only."""
    selection = ["cargo", "mutants", "-p", crate.name]
    if diff is not None:
        selection += ["--in-diff", diff.as_posix()]
    for path in files:
        selection += ["-f", path]
    if list_only:
        return [*selection, "--list"]
    output = OUTPUT / crate.name
    return [
        *selection,
        *("-j", str(jobs), "-o", output.as_posix()),
        "--",
        *nextest_args(crate),
    ]


def survivor(name: str, outcome: str) -> str:
    """`file:line: what` for a mutant cargo-mutants names `file:line:column: what`."""
    location, _, what = name.partition(": ")
    file, line = location.split(":")[:2]
    suffix = " (timeout)" if outcome == "timeout" else ""
    return f"{file}:{line}: {what}{suffix}"


def report(result: Result) -> list[str]:
    counts = ", ".join(
        f"{len(result.outcomes.get(outcome, []))} {outcome}" for outcome in OUTCOMES
    )
    lines = [f"{result.crate}: {counts}"]
    if result.status == BASELINE_FAILED:
        lines.append(
            f"{result.crate}: its tests fail with no mutation applied; fix them, or "
            f"exclude them under [mutants.{result.crate}] in registry.toml"
        )
    elif result.status not in REPORTED_EXITS:
        lines.append(
            f"{result.crate}: cargo mutants exited {result.status}; see "
            f"{OUTPUT / result.crate}/mutants.out/debug.log"
        )
    lines += [
        f"  {survivor(name, outcome)}"
        for outcome in SURVIVED
        for name in result.outcomes.get(outcome, [])
    ]
    return lines


def exit_code(results: Iterable[Result]) -> int:
    """1 when a mutant survived or timed out, or cargo-mutants failed, else 0."""
    for result in results:
        if result.status not in REPORTED_EXITS:
            return 1
        if any(result.outcomes.get(outcome) for outcome in SURVIVED):
            return 1
    return 0


def tool_available() -> bool:
    try:
        probe = subprocess.run(
            ["cargo", "mutants", "--version"], cwd=ROOT, capture_output=True
        )
    except FileNotFoundError:
        return False
    return probe.returncode == 0


def write_diff(base: str, dirs: Sequence[str], path: Path) -> None:
    """The diff from base to the working tree under dirs, untracked Rust files included."""
    options = [
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "--no-renames",
        "--src-prefix=a/",
        "--dst-prefix=b/",
    ]
    text = affected.git("diff", *options, base, "--", *dirs)
    untracked = affected.git("ls-files", "--others", "--exclude-standard", "--", *dirs)
    for file in untracked.splitlines():
        if file.endswith(".rs"):
            text += subprocess.run(
                ["git", "diff", *options, "--no-index", "--", "/dev/null", file],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            ).stdout
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def list_mutants(argv: list[str]) -> list[str]:
    listing = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True)
    if listing.returncode != 0:
        sys.stderr.write(listing.stderr)
        raise SystemExit(f"$ {shlex.join(argv)} failed")
    return [line for line in listing.stdout.splitlines() if line.strip()]


def read_outcomes(crate: str) -> dict[str, list[str]]:
    directory = ROOT / OUTPUT / crate / "mutants.out"
    outcomes = {}
    for outcome in OUTCOMES:
        file = directory / f"{outcome}.txt"
        text = file.read_text(encoding="utf-8") if file.is_file() else ""
        outcomes[outcome] = [line for line in text.splitlines() if line.strip()]
    return outcomes


def repo_path(path: str) -> str:
    """path relative to the repo root; ValueError when it is not a file in the repo."""
    resolved = Path(path).resolve()
    if not resolved.is_file() or not resolved.is_relative_to(ROOT):
        raise ValueError(f"{path} is not a file in the repo")
    return resolved.relative_to(ROOT).as_posix()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", help="diff against REF (default: as test:affected)")
    parser.add_argument(
        "--dry-run",
        "--list",
        dest="dry_run",
        action="store_true",
        help="print the base, the crates and the mutants; run nothing",
    )
    parser.add_argument(
        "--file",
        action="append",
        default=[],
        metavar="PATH",
        help="mutate this whole file instead of a diff (repeatable)",
    )
    parser.add_argument("-j", "--jobs", type=int, default=2)
    args = parser.parse_args(argv)

    if not tool_available():
        print(UNAVAILABLE, file=sys.stderr)
        return 1
    inventory = registry.load(ROOT)
    mutable = inventory.mutants
    started = time.monotonic()

    diff: PurePosixPath | None = None
    if args.file:
        try:
            selected = file_crates([repo_path(path) for path in args.file], inventory)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 1
    else:
        base, rule = affected.base_from_git(args.base)
        print(f"base: {base} ({rule})")
        crates = touched_crates(affected.changed_files(base), inventory)
        if not crates:
            print(
                "no mutable code changed: the diff touches no Rust source of a "
                "[mutants] crate in registry.toml (test code makes no mutants)"
            )
            return 0
        diff = OUTPUT / "diff.patch"
        dirs = [inventory.crates[name].dir.as_posix() for name in crates]
        write_diff(affected.merge_base(base), dirs, ROOT / diff)
        selected = {name: [] for name in crates}

    planned: dict[str, list[str]] = {}
    for name, files in selected.items():
        crate = mutable[name]
        mutants = list_mutants(command(crate, diff=diff, files=files, list_only=True))
        print(f"{name}: {len(mutants)} mutant(s)")
        if args.dry_run:
            print(
                f"  $ {shlex.join(command(crate, diff=diff, files=files, jobs=args.jobs))}"
            )
            print("\n".join(f"  {mutant}" for mutant in mutants))
        if mutants:
            planned[name] = files
    print(f"listed in {time.monotonic() - started:.1f} s")
    if not planned:
        print(
            "no mutants: the changed lines hold no code cargo-mutants mutates "
            "(tests, comments, signatures and declarations make none)"
        )
        return 0
    if args.dry_run:
        return 0

    env = dict(
        os.environ,
        PYTHONPATH=sysconfig.get_path("purelib"),
        CARGO_PROFILE_DEV_DEBUG="0",
        CARGO_PROFILE_TEST_DEBUG="0",
    )
    results = []
    for name, files in planned.items():
        argv = command(mutable[name], diff=diff, files=files, jobs=args.jobs)
        print(f"$ {shlex.join(argv)}", flush=True)
        status = subprocess.run(argv, cwd=ROOT, env=env).returncode
        outcomes = read_outcomes(name) if status in REPORTED_EXITS else {}
        results.append(Result(name, status, outcomes))

    print()
    for result in results:
        print("\n".join(report(result)))
    print(f"took {time.monotonic() - started:.0f} s")
    return exit_code(results)


if __name__ == "__main__":
    raise SystemExit(main())
