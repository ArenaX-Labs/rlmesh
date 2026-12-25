from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import rlmesh

CRATES = Path(__file__).resolve().parents[3] / "crates"
SOURCES = [CRATES / crate / "src" for crate in ("rlmesh-protocol", "rlmesh-session")]


def string_literal_calls(line: str) -> Iterator[str]:
    for match in re.finditer(r"\brobot\.([a-z_]+)\(", line):
        before = line[: match.start()].replace('\\"', "")
        if before.count('"') % 2 == 1:
            yield match.group(1)


def test_every_robot_call_a_message_names_exists() -> None:
    named: set[str] = set()
    for root in SOURCES:
        for path in root.rglob("*.rs"):
            for line in path.read_text().splitlines():
                if not line.lstrip().startswith("//"):
                    named.update(string_literal_calls(line))
    assert "rearm" in named, "the scan found no message at all"
    for method in sorted(named):
        assert hasattr(rlmesh.Robot, method), f"robot.{method} does not exist"
