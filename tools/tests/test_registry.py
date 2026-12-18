from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from tools.dev.affected import SOURCE, TEST_ONLY, plan
from tools.registry import load

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = load(ROOT)


def test_protocol_test_change_selects_only_the_protocol_crate() -> None:
    assert plan(["crates/rlmesh-protocol/tests/bind.rs"], REGISTRY).rust == {
        "rlmesh-protocol": TEST_ONLY
    }
    reach = plan(["crates/rlmesh-protocol/src/lib.rs"], REGISTRY).rust
    assert reach is not None
    assert reach.keys() == REGISTRY.dependents({"rlmesh-protocol"})
    assert reach["rlmesh-protocol"] == SOURCE
    assert len(reach) > 1


def test_every_mutants_crate_is_a_workspace_crate() -> None:
    assert REGISTRY.mutants
    assert REGISTRY.mutants.keys() <= REGISTRY.crates.keys()


def test_a_mutants_crate_reads_its_file_scope() -> None:
    manifest = {
        **REGISTRY.manifest,
        "mutants": {"rlmesh-spaces": {"files": ["crates/rlmesh-spaces/src/dtype.rs"]}},
    }
    crate = replace(REGISTRY, manifest=manifest).mutants["rlmesh-spaces"]
    assert crate.files == ("crates/rlmesh-spaces/src/dtype.rs",)


def test_a_mutants_crate_outside_the_workspace_fails() -> None:
    manifest = {**REGISTRY.manifest, "mutants": {"rlmesh-gone": {}}}
    with pytest.raises(ValueError, match="rlmesh-gone, not a workspace crate"):
        _ = replace(REGISTRY, manifest=manifest).mutants
