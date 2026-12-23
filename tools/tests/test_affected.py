from __future__ import annotations

from pathlib import Path, PurePosixPath

import pytest

from tools.dev.affected import (
    SOURCE,
    TEST_ONLY,
    Plan,
    plan,
    resolve_base,
    write_github_output,
)
from tools.registry import Crate, Registry


def crate(name: str, directory: str, *deps: str) -> Crate:
    return Crate(
        name=name,
        dir=PurePosixPath(directory),
        version="0.0.0",
        publish=True,
        deps=frozenset(deps),
        dev_deps=frozenset(),
    )


INVENTORY = Registry(
    root=Path("/repo"),
    manifest={
        "bindings": {
            "python": {
                "path": "python",
                "crates": ["rlmesh-python"],
                "inputs": ["pyproject.toml", "uv.lock"],
                "tests": "python/tests",
                "test": "test:python",
                "affected": True,
            },
            "cpp": {"path": "cpp", "crates": ["rlmesh-capi"], "test": "test:cpp"},
        },
        "integrations": {
            "esp32": {
                "path": "integrations/esp32",
                "crates": ["rlmesh-device"],
                "inputs": [".mise/tasks/test/esp32"],
                "test": "test:esp32:host",
            },
        },
        "checks": {
            "sansio": {"crates": ["rlmesh-protocol", "rlmesh-device"]},
            "windows": {
                "crates": ["rlmesh-python"],
                "inputs": [
                    ".mise/tasks/check/windows",
                    "tools/dev/xwin-env.sh",
                    "python/pyproject.toml",
                ],
            },
        },
        "suites": {
            "tools": {
                "inputs": ["tools/dev", "tools/registry.py"],
                "test": "test:tools",
                "affected": True,
            },
            "python-api-surface": {
                "inputs": ["python/tests/api_surface"],
                "test": "test:python:api-surface",
                "affected": True,
            },
            "python-examples": {
                "inputs": ["examples/python", "python/tests/examples"],
                "test": "test:python:examples",
                "affected": True,
            },
            "sandbox-docker": {
                "inputs": [".mise/tasks/test/sandbox/docker", "python/tests/docker"],
                "test": "test:sandbox:docker",
            },
        },
        "affected": {
            "all": ["Cargo.toml", "Cargo.lock"],
            "ci_all": [".github/workflows/ci.yml", ".github/actions/setup"],
        },
    },
    crates={
        c.name: c
        for c in (
            crate("rlmesh-spaces", "crates/rlmesh-spaces"),
            crate("rlmesh-protocol", "crates/rlmesh-protocol"),
            crate("rlmesh-runtime", "crates/rlmesh-runtime", "rlmesh-spaces"),
            crate("rlmesh-session", "crates/rlmesh-session", "rlmesh-runtime"),
            crate("rlmesh-viewer", "crates/rlmesh-viewer"),
            crate("rlmesh-device", "crates/rlmesh-device", "rlmesh-protocol"),
            crate("rlmesh-python", "python/native", "rlmesh-session"),
            crate("rlmesh", "crates/rlmesh", "rlmesh-runtime"),
            crate("rlmesh-capi", "crates/rlmesh-capi", "rlmesh"),
        )
    },
)
EVERYTHING = ("python", "cpp", "esp32")
SUITES = ("tools", "python-api-surface", "python-examples", "sandbox-docker")
SPACES_REACH = {
    "rlmesh-spaces": SOURCE,
    "rlmesh-runtime": "dependent of rlmesh-spaces",
    "rlmesh": "dependent of rlmesh-runtime",
    "rlmesh-session": "dependent of rlmesh-runtime",
    "rlmesh-capi": "dependent of rlmesh",
    "rlmesh-python": "dependent of rlmesh-session",
}


def test_leaf_crate_change_selects_only_that_crate() -> None:
    assert plan(["crates/rlmesh-viewer/src/lib.rs"], INVENTORY) == Plan(
        rust={"rlmesh-viewer": SOURCE}
    )


def test_change_reaches_every_dependent_and_its_bindings() -> None:
    assert plan(["crates/rlmesh-spaces/src/box.rs"], INVENTORY) == Plan(
        rust=SPACES_REACH, components=("python", "cpp"), pytest=None
    )


@pytest.mark.parametrize(
    "path",
    [
        "crates/rlmesh-protocol/tests/bind.rs",
        "crates/rlmesh-protocol/tests/support/mod.rs",
        "crates/rlmesh-protocol/src/wire/tests.rs",
        "crates/rlmesh-protocol/src/wire/tests/encode.rs",
        "crates/rlmesh-protocol/src/tests.rs",
    ],
)
def test_test_only_change_selects_only_its_crate(path: str) -> None:
    assert plan([path], INVENTORY) == Plan(rust={"rlmesh-protocol": TEST_ONLY})
    assert plan([path], INVENTORY, ci=True) == Plan(
        rust={"rlmesh-protocol": TEST_ONLY}, checks=("sansio",)
    )


@pytest.mark.parametrize(
    "path",
    [
        "crates/rlmesh-protocol/src/testing.rs",
        "crates/rlmesh-protocol/src/testing/peers.rs",
        "crates/rlmesh-protocol/tests/fixtures/robots/ur10e.json",
        "crates/rlmesh-protocol/build.rs",
    ],
)
def test_helpers_and_test_fixtures_count_as_source(path: str) -> None:
    assert plan([path], INVENTORY) == Plan(
        rust={
            "rlmesh-protocol": SOURCE,
            "rlmesh-device": "dependent of rlmesh-protocol",
        },
        components=("esp32",),
    )


def test_source_change_outranks_test_only_change_in_reasons() -> None:
    assert plan(
        ["crates/rlmesh-spaces/tests/box.rs", "crates/rlmesh-spaces/src/box.rs"],
        INVENTORY,
    ) == Plan(rust=SPACES_REACH, components=("python", "cpp"), pytest=None)
    assert plan(
        ["crates/rlmesh-spaces/src/box.rs", "crates/rlmesh/tests/run.rs"], INVENTORY
    ) == Plan(rust=SPACES_REACH, components=("python", "cpp"), pytest=None)
    assert plan(
        ["crates/rlmesh-viewer/src/lib.rs", "crates/rlmesh-capi/src/value/tests.rs"],
        INVENTORY,
    ) == Plan(
        rust={"rlmesh-viewer": SOURCE, "rlmesh-capi": TEST_ONLY},
        components=("cpp",),
    )


def test_binding_only_change_skips_rust() -> None:
    assert plan(["python/src/rlmesh/env.py"], INVENTORY) == Plan(
        rust={}, components=("python",), pytest=None
    )
    assert plan(["cpp/include/rlmesh.hpp"], INVENTORY) == Plan(
        rust={}, components=("cpp",)
    )
    assert plan([".mise/tasks/test/esp32/host"], INVENTORY) == Plan(
        rust={}, components=("esp32",)
    )


def test_glue_crate_change_runs_the_whole_python_suite() -> None:
    selection = plan(["python/native/src/lib.rs"], INVENTORY)
    assert selection == Plan(
        rust={"rlmesh-python": SOURCE}, components=("python",), pytest=None
    )
    assert selection.python
    assert plan(["python/native/src/tests.rs"], INVENTORY) == Plan(
        rust={"rlmesh-python": TEST_ONLY}, components=("python",), pytest=None
    )


def test_python_test_files_run_alone() -> None:
    assert plan(
        ["python/tests/unit/test_env.py", "python/tests/test_no_import.py"], INVENTORY
    ) == Plan(
        rust={},
        components=("python",),
        pytest=("python/tests/test_no_import.py", "python/tests/unit/test_env.py"),
    )


def test_conftest_runs_its_directory() -> None:
    assert plan(
        [
            "python/tests/integration/conftest.py",
            "python/tests/integration/v2/test_session.py",
            "python/tests/unit/test_env.py",
        ],
        INVENTORY,
    ) == Plan(
        rust={},
        components=("python",),
        pytest=("python/tests/integration", "python/tests/unit/test_env.py"),
    )


@pytest.mark.parametrize(
    "extra",
    [
        "python/tests/conftest.py",
        "python/tests/integration/robots.py",
        "python/tests/integration/golden/lockstep/served_model.json",
        "python/src/rlmesh/env.py",
        "python/pyproject.toml",
        "uv.lock",
    ],
)
def test_other_python_changes_run_the_whole_suite(extra: str) -> None:
    selection = plan(["python/tests/unit/test_env.py", extra], INVENTORY)
    assert selection.pytest is None
    assert selection.rust == {}


def test_rust_reaching_the_extension_runs_the_whole_python_suite() -> None:
    assert plan(
        ["crates/rlmesh-session/src/lib.rs", "python/tests/unit/test_env.py"],
        INVENTORY,
    ) == Plan(
        rust={
            "rlmesh-session": SOURCE,
            "rlmesh-python": "dependent of rlmesh-session",
        },
        components=("python",),
        pytest=None,
    )


def test_python_suites_with_their_own_task_leave_test_python_alone() -> None:
    assert plan(["python/tests/api_surface/test_api_surface.py"], INVENTORY) == Plan(
        rust={}, components=("python",), suites=("python-api-surface",)
    )
    assert plan(
        ["python/tests/docker/conftest.py", "python/tests/unit/test_env.py"],
        INVENTORY,
    ) == Plan(
        rust={},
        components=("python",),
        pytest=("python/tests/unit/test_env.py",),
        suites=("sandbox-docker",),
    )


def test_paths_outside_crates_and_bindings_select_their_suite() -> None:
    assert plan(["tools/dev/affected.py", "tools/registry.py"], INVENTORY) == Plan(
        rust={}, suites=("tools",)
    )
    assert plan(["examples/python/quickstart/env.py"], INVENTORY) == Plan(
        rust={}, suites=("python-examples",)
    )
    assert plan([".mise/tasks/test/sandbox/docker"], INVENTORY) == Plan(
        rust={}, suites=("sandbox-docker",)
    )


def test_workspace_inputs_select_everything() -> None:
    assert plan(["Cargo.lock", "crates/rlmesh-viewer/src/lib.rs"], INVENTORY) == Plan(
        rust=None,
        components=EVERYTHING,
        pytest=None,
        suites=SUITES,
        trigger="Cargo.lock",
    )
    assert plan(["Cargo.lock"], INVENTORY, ci=True) == Plan(
        rust=None,
        components=EVERYTHING,
        checks=("sansio", "windows"),
        pytest=None,
        suites=SUITES,
        trigger="Cargo.lock",
    )


def test_docs_only_change_selects_nothing() -> None:
    assert plan(["docs/testing.md", "README.md"], INVENTORY) == Plan(rust={})


def test_describe_shows_reasons_python_and_named_tasks() -> None:
    selection = plan(
        [
            "crates/rlmesh-protocol/src/wire.rs",
            "crates/rlmesh-viewer/tests/render.rs",
            "python/tests/unit/test_env.py",
            "tools/dev/affected.py",
            "python/tests/docker/test_sandbox.py",
        ],
        INVENTORY,
    )
    assert selection.describe(INVENTORY) == "\n".join(
        [
            "rust: 3",
            "  rlmesh-device: dependent of rlmesh-protocol",
            "  rlmesh-protocol: source change",
            "  rlmesh-viewer: test-only change",
            "python: python/tests/unit/test_env.py",
            "esp32: yes (not run here: mise run test:esp32:host)",
            "tools: yes (mise run test:tools)",
            "sandbox-docker: yes (not run here: mise run test:sandbox:docker)",
        ]
    )
    assert plan(["Cargo.toml"], INVENTORY).describe(INVENTORY).splitlines()[:2] == [
        "rust: all (Cargo.toml is a workspace-wide input)",
        "python: all (mise run test:python)",
    ]
    assert (
        plan(["README.md"], INVENTORY).describe(INVENTORY) == "rust: none\npython: no"
    )


def test_base_is_the_first_rule_that_applies() -> None:
    def base(
        cli: str | None = None,
        env: str | None = None,
        branch: str | None = "feature",
        upstream: str | None = "origin/feature",
    ) -> tuple[str, str]:
        return resolve_base(cli, env, branch, upstream, "origin/main")

    assert base(cli="HEAD~2", env="abc123") == ("HEAD~2", "--base")
    assert base(env="abc123") == ("abc123", "RLMESH_AFFECTED_BASE")
    assert base(env="") == ("origin/feature", "upstream of feature")
    assert base(upstream=None) == ("origin/main", "default branch")
    assert base(branch="main", upstream="origin/main") == (
        "origin/main",
        "default branch",
    )
    assert base(branch=None) == ("origin/main", "default branch")


def ci_output(changed: list[str], path: Path) -> list[str]:
    write_github_output(plan(changed, INVENTORY, ci=True), changed, INVENTORY, path)
    return path.read_text().splitlines()


def test_ci_output_names_every_check_and_appends(tmp_path: Path) -> None:
    output = tmp_path / "github-output"
    output.write_text("existing=value\n")
    assert ci_output(["crates/rlmesh-protocol/src/wire.rs"], output)[:3] == [
        "existing=value",
        "sansio=true",
        "windows=false",
    ]


def test_ci_output_names_a_binding_only_for_its_own_files(tmp_path: Path) -> None:
    lines = ci_output(["crates/rlmesh-capi/src/lib.rs", "Cargo.lock"], tmp_path / "a")
    assert lines[2:] == ["python=false", "cpp=false", "esp32=false"]
    lines = ci_output(["cpp/README.md", ".mise/tasks/test/esp32/x"], tmp_path / "b")
    assert lines[2:] == ["python=false", "cpp=true", "esp32=true"]


def test_checks_follow_their_crates_in_ci_only() -> None:
    assert (
        "windows"
        in plan(["crates/rlmesh-spaces/src/box.rs"], INVENTORY, ci=True).checks
    )
    assert not plan(["crates/rlmesh-spaces/src/box.rs"], INVENTORY).checks
    assert not plan(["crates/rlmesh-viewer/src/lib.rs"], INVENTORY, ci=True).checks
    assert not plan(["python/src/rlmesh/env.py"], INVENTORY, ci=True).checks
    assert not plan(["docs/testing.md"], INVENTORY, ci=True).checks
    for path in (
        ".mise/tasks/check/windows",
        "tools/dev/xwin-env.sh",
        ".github/workflows/ci.yml",
        ".github/actions/setup/action.yml",
        "python/pyproject.toml",
    ):
        assert "windows" in plan([path], INVENTORY, ci=True).checks, path
    assert plan([".github/workflows/ci.yml"], INVENTORY) == Plan(rust={})
    assert plan([".github/workflows/ci.yml"], INVENTORY, ci=True) == Plan(
        rust={}, components=EVERYTHING, checks=("sansio", "windows"), pytest=None
    )


def test_a_suite_over_python_sources_runs_with_the_whole_python_suite() -> None:
    manifest = {
        **INVENTORY.manifest,
        "suites": {
            "conformance": {
                "crates": ["rlmesh-python"],
                "inputs": ["conformance", "python/src"],
                "test": "conformance",
                "affected": True,
            }
        },
    }
    inventory = Registry(
        root=INVENTORY.root, manifest=manifest, crates=INVENTORY.crates
    )
    assert plan(["python/src/rlmesh/env.py"], inventory) == Plan(
        rust={}, components=("python",), pytest=None, suites=("conformance",)
    )
    selection = plan(["crates/rlmesh-session/src/lib.rs"], inventory)
    assert selection.suites == ("conformance",)
