from __future__ import annotations

from pathlib import Path, PurePosixPath

from tools.dev.affected import Plan, plan, write_github_output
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


def test_leaf_crate_change_selects_only_that_crate() -> None:
    assert plan(["crates/rlmesh-viewer/src/lib.rs"], INVENTORY) == Plan(
        rust=["rlmesh-viewer"]
    )


def test_change_reaches_every_dependent_and_its_bindings() -> None:
    assert plan(["crates/rlmesh-spaces/src/box.rs"], INVENTORY) == Plan(
        rust=[
            "rlmesh",
            "rlmesh-capi",
            "rlmesh-python",
            "rlmesh-runtime",
            "rlmesh-session",
            "rlmesh-spaces",
        ],
        components=("python", "cpp"),
    )


def test_binding_only_change_skips_rust() -> None:
    assert plan(["python/src/rlmesh/env.py"], INVENTORY) == Plan(
        rust=[], components=("python",)
    )
    assert plan(["cpp/include/rlmesh.hpp"], INVENTORY) == Plan(
        rust=[], components=("cpp",)
    )
    assert plan([".mise/tasks/test/esp32/host"], INVENTORY) == Plan(
        rust=[], components=("esp32",)
    )


def test_glue_crate_change_selects_its_binding() -> None:
    selection = plan(["python/native/src/lib.rs"], INVENTORY)
    assert selection == Plan(rust=["rlmesh-python"], components=("python",))
    assert selection.python


def test_workspace_inputs_select_everything() -> None:
    assert plan(["Cargo.lock"], INVENTORY) == Plan(rust=None, components=EVERYTHING)
    assert plan(["Cargo.lock"], INVENTORY, ci=True) == Plan(
        rust=None, components=EVERYTHING, checks=("sansio", "windows")
    )


def test_docs_only_change_selects_nothing() -> None:
    assert plan(["docs/testing.md", "README.md"], INVENTORY) == Plan(rust=[])


def test_ci_output_names_every_check_and_component_and_appends(tmp_path: Path) -> None:
    output = tmp_path / "github-output"
    output.write_text("existing=value\n")
    selection = plan(["crates/rlmesh-protocol/src/wire.rs"], INVENTORY, ci=True)
    write_github_output(selection, INVENTORY, output)
    assert output.read_text() == (
        "existing=value\nsansio=true\nwindows=false\npython=false\ncpp=false\nesp32=true\n"
    )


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
    assert plan([".github/workflows/ci.yml"], INVENTORY) == Plan(rust=[])
    assert plan([".github/workflows/ci.yml"], INVENTORY, ci=True) == Plan(
        rust=[], components=EVERYTHING, checks=("sansio", "windows")
    )
