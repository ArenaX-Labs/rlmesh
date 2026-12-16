from __future__ import annotations

from pathlib import Path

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
