from __future__ import annotations

from pathlib import Path, PurePosixPath

from scripts.dev.affected import (
    Plan,
    Workspace,
    plan,
    write_github_output,
)

WORKSPACE = Workspace(
    dirs={
        "rlmesh-spaces": PurePosixPath("crates/rlmesh-spaces"),
        "rlmesh-runtime": PurePosixPath("crates/rlmesh-runtime"),
        "rlmesh-session": PurePosixPath("crates/rlmesh-session"),
        "rlmesh-viewer": PurePosixPath("crates/rlmesh-viewer"),
        "rlmesh-python": PurePosixPath("python/rlmesh/rust"),
        "rlmesh": PurePosixPath("crates/rlmesh"),
        "rlmesh-capi": PurePosixPath("crates/rlmesh-capi"),
    },
    dependents={
        "rlmesh-spaces": {"rlmesh-runtime"},
        "rlmesh-runtime": {"rlmesh-session", "rlmesh"},
        "rlmesh": {"rlmesh-capi"},
        "rlmesh-capi": set(),
        "rlmesh-session": {"rlmesh-python"},
        "rlmesh-viewer": set(),
        "rlmesh-python": set(),
    },
)


def test_leaf_crate_change_selects_only_that_crate() -> None:
    assert plan(["crates/rlmesh-viewer/src/lib.rs"], WORKSPACE) == Plan(
        rust=["rlmesh-viewer"], python=False
    )


def test_change_reaches_every_dependent_and_the_extension() -> None:
    assert plan(["crates/rlmesh-spaces/src/box.rs"], WORKSPACE) == Plan(
        rust=[
            "rlmesh",
            "rlmesh-capi",
            "rlmesh-python",
            "rlmesh-runtime",
            "rlmesh-session",
            "rlmesh-spaces",
        ],
        python=True,
    )


def test_python_only_change_skips_rust() -> None:
    assert plan(["python/rlmesh/src/rlmesh/env.py"], WORKSPACE) == Plan(
        rust=[], python=True
    )


def test_workspace_inputs_select_everything() -> None:
    assert plan(["Cargo.lock"], WORKSPACE) == Plan(rust=None, python=True)
    assert plan(["Cargo.lock"], WORKSPACE, ci=True) == Plan(
        rust=None, python=True, windows=True
    )


def test_docs_only_change_selects_nothing() -> None:
    assert plan(["docs/testing.md", "README.md"], WORKSPACE) == Plan(
        rust=[], python=False
    )


def test_ci_output_uses_broad_selection_and_appends(tmp_path: Path) -> None:
    output = tmp_path / "github-output"
    output.write_text("existing=value\n")
    write_github_output(plan(["crates/rlmesh/src/env.rs"], WORKSPACE, ci=True), output)
    write_github_output(plan(["crates/rlmesh-viewer/src/lib.rs"], WORKSPACE), output)
    assert output.read_text() == ("existing=value\nwindows=false\nwindows=false\n")


def test_windows_wheel_check_follows_the_extension_in_ci_only() -> None:
    assert plan(["crates/rlmesh-spaces/src/box.rs"], WORKSPACE, ci=True).windows
    assert not plan(["crates/rlmesh-spaces/src/box.rs"], WORKSPACE).windows
    assert not plan(["crates/rlmesh-viewer/src/lib.rs"], WORKSPACE, ci=True).windows
    assert not plan(["python/rlmesh/src/rlmesh/env.py"], WORKSPACE, ci=True).windows
    assert not plan(["docs/testing.md"], WORKSPACE, ci=True).windows
    for path in (
        ".mise/tasks/check/windows",
        "scripts/xwin-env.sh",
        ".github/workflows/ci.yml",
        "python/rlmesh/pyproject.toml",
    ):
        assert plan([path], WORKSPACE, ci=True).windows, path
