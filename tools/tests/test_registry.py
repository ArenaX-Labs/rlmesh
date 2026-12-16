from __future__ import annotations

from pathlib import Path

import tomllib

from tools.dev.affected import SOURCE, TEST_ONLY, plan
from tools.registry import load

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = load(ROOT)


def tasks() -> set[str]:
    names = set(tomllib.loads((ROOT / "mise.toml").read_text())["tasks"])
    files = ROOT / ".mise/tasks"
    return names | {
        path.relative_to(files).as_posix().replace("/", ":")
        for path in files.rglob("*")
        if path.is_file()
    }


def test_every_suite_names_real_inputs_and_a_task() -> None:
    known = tasks()
    assert REGISTRY.suites
    for suite in REGISTRY.suites:
        assert suite.inputs, suite.name
        assert suite.test in known, suite.name
        for path in suite.inputs:
            assert (ROOT / path).exists(), f"{suite.name}: {path}"
    assert (ROOT / REGISTRY.get("bindings.python.tests")).is_dir()


def test_protocol_test_change_selects_only_the_protocol_crate() -> None:
    assert plan(["crates/rlmesh-protocol/tests/bind.rs"], REGISTRY).rust == {
        "rlmesh-protocol": TEST_ONLY
    }
    reach = plan(["crates/rlmesh-protocol/src/lib.rs"], REGISTRY).rust
    assert reach is not None
    assert reach.keys() == REGISTRY.dependents({"rlmesh-protocol"})
    assert reach["rlmesh-protocol"] == SOURCE
    assert len(reach) > 1
