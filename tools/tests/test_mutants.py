from __future__ import annotations

from pathlib import Path, PurePosixPath

import pytest

from tools.dev.mutants import (
    Result,
    command,
    exit_code,
    file_crates,
    report,
    survivor,
    touched_crates,
)
from tools.registry import Crate, MutantsCrate, Registry


def crate(name: str, directory: str) -> Crate:
    return Crate(
        name=name,
        dir=PurePosixPath(directory),
        version="0.0.0",
        publish=True,
        deps=frozenset(),
        dev_deps=frozenset(),
    )


INVENTORY = Registry(
    root=Path("/repo"),
    manifest={
        "mutants": {
            "rlmesh-spaces": {},
            "rlmesh-session": {
                "args": ["--lib"],
                "exclude": ["test(slow_link)"],
            },
            "rlmesh": {"exclude": ["binary(parity)", "test(red_on_purpose)"]},
        },
    },
    crates={
        c.name: c
        for c in (
            crate("rlmesh-spaces", "crates/rlmesh-spaces"),
            crate("rlmesh-session", "crates/rlmesh-session"),
            crate("rlmesh", "crates/rlmesh"),
            crate("rlmesh-python", "python/native"),
        )
    },
)
DIFF = PurePosixPath("target/mutants/changed/diff.patch")


def test_source_changes_select_their_mutable_crates_only() -> None:
    changed = [
        "crates/rlmesh-spaces/src/dtype.rs",
        "crates/rlmesh-session/src/host.rs",
        "python/native/src/lib.rs",
        "docs/testing.md",
    ]
    assert touched_crates(changed, INVENTORY) == ["rlmesh-session", "rlmesh-spaces"]


@pytest.mark.parametrize(
    "changed",
    [
        ["crates/rlmesh-spaces/tests/roundtrip.rs"],
        ["crates/rlmesh-spaces/src/dtype/tests.rs"],
        ["crates/rlmesh-spaces/README.md", "mise.toml", "mise.lock"],
        [],
    ],
)
def test_test_only_or_non_rust_diff_selects_no_crate(changed: list[str]) -> None:
    assert touched_crates(changed, INVENTORY) == []


def test_files_group_by_their_crate() -> None:
    assert file_crates(
        [
            "crates/rlmesh-spaces/src/dtype.rs",
            "crates/rlmesh/src/lib.rs",
            "crates/rlmesh-spaces/src/meta.rs",
        ],
        INVENTORY,
    ) == {
        "rlmesh": ["crates/rlmesh/src/lib.rs"],
        "rlmesh-spaces": [
            "crates/rlmesh-spaces/src/dtype.rs",
            "crates/rlmesh-spaces/src/meta.rs",
        ],
    }


@pytest.mark.parametrize("path", ["python/native/src/lib.rs", "docs/testing.md"])
def test_a_file_outside_the_mutable_crates_is_refused(path: str) -> None:
    with pytest.raises(ValueError, match="in no crate"):
        file_crates([path], INVENTORY)


def test_a_crate_runs_its_diff_with_its_registry_arguments() -> None:
    session = INVENTORY.mutants["rlmesh-session"]
    assert command(session, diff=DIFF, jobs=3) == [
        "cargo",
        "mutants",
        "-p",
        "rlmesh-session",
        "--in-diff",
        DIFF.as_posix(),
        "-j",
        "3",
        "-o",
        "target/mutants/changed/rlmesh-session",
        "--",
        "--lib",
        "-E",
        "not (test(slow_link))",
    ]


def test_excluded_tests_join_into_one_filter() -> None:
    argv = command(INVENTORY.mutants["rlmesh"], diff=DIFF)
    assert argv[argv.index("--") + 1 :] == [
        "-E",
        "not (binary(parity) | test(red_on_purpose))",
    ]


def test_a_crate_without_arguments_passes_none() -> None:
    argv = command(INVENTORY.mutants["rlmesh-spaces"], diff=DIFF)
    assert argv[-1] == "--"


def test_listing_and_whole_files_select_without_running() -> None:
    files = ["crates/rlmesh-spaces/src/dtype.rs"]
    assert command(MutantsCrate("rlmesh-spaces"), files=files, list_only=True) == [
        "cargo",
        "mutants",
        "-p",
        "rlmesh-spaces",
        "-f",
        files[0],
        "--list",
    ]


def test_a_scoped_crate_mutates_only_its_files_unless_files_are_given() -> None:
    scoped = MutantsCrate(
        "rlmesh-python", files=("python/native/src/session/array.rs",)
    )
    argv = command(scoped, diff=DIFF, list_only=True)
    assert argv[argv.index("-f") :] == [
        "-f",
        "python/native/src/session/array.rs",
        "--list",
    ]
    given = ["python/native/src/spaces/tensor.rs"]
    argv = command(scoped, files=given, list_only=True)
    assert argv[argv.index("-f") :] == ["-f", given[0], "--list"]


def test_survivors_print_as_file_line_and_mutation() -> None:
    name = "crates/rlmesh-spaces/src/dtype.rs:42:9: replace DType::size -> usize with 0"
    assert (
        survivor(name, "missed")
        == "crates/rlmesh-spaces/src/dtype.rs:42: replace DType::size -> usize with 0"
    )
    assert survivor(name, "timeout").endswith("with 0 (timeout)")


def outcome(
    status: int = 0, *, missed: int = 0, timeout: int = 0, caught: int = 3
) -> Result:
    name = "crates/a/src/lib.rs:1:1: replace f with ()"
    return Result(
        "a",
        status,
        {
            "caught": [name] * caught,
            "missed": [name] * missed,
            "timeout": [name] * timeout,
            "unviable": [],
        },
    )


@pytest.mark.parametrize(
    ("results", "expected"),
    [
        ([outcome()], 0),
        ([], 0),
        ([outcome(), outcome(2, missed=1)], 1),
        ([outcome(3, timeout=1)], 1),
        ([Result("a", 4, {})], 1),
        ([Result("a", 70, {})], 1),
    ],
)
def test_a_surviving_or_timed_out_mutant_or_a_failed_run_fails(
    results: list[Result], expected: int
) -> None:
    assert exit_code(results) == expected


def test_report_counts_outcomes_and_lists_survivors() -> None:
    lines = report(outcome(2, missed=1))
    assert lines[0] == "a: 3 caught, 1 missed, 0 timeout, 0 unviable"
    assert lines[1:] == ["  crates/a/src/lib.rs:1: replace f with ()"]


def test_report_names_a_red_baseline() -> None:
    assert "fail with no mutation" in report(Result("a", 4, {}))[1]
