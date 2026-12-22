from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tools.policy import protocol_baseline


def test_regenerating_snapshot_cannot_hide_a_wire_break(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = "crates/rlmesh-protocol/proto/rlmesh/test.proto"
    original = b'syntax = "proto3"; package test; message Value { string text = 1; }\n'
    live = tmp_path / name
    live.parent.mkdir(parents=True)
    live.write_bytes(original)
    unfrozen = live.with_name("robot.proto")
    unfrozen.write_bytes(original.replace(b"Value", b"Robot"))
    (tmp_path / "registry.toml").write_text(
        '[protocols."rlmesh-realtime-v1"]\n'
        'proto = "crates/rlmesh-protocol/proto"\n'
        'freezes = "rlmesh/test.proto"\n'
        'baseline = "baseline"\nfrozen_in = "v0.2.0"\n'
    )
    run = subprocess.run

    def tagged_run(command: list[str], **kwargs: Any) -> Any:
        if command[0] == "git":
            assert command[-1] == "refs/tags/v0.2.0^{commit}"
            return subprocess.CompletedProcess(command, 0)
        return run(command, **kwargs)

    def tagged_output(command: list[str], **kwargs: Any) -> str | bytes:
        if command[1] == "ls-tree":
            assert command[4] == "v0.2.0"
            return f"{name}\n{name.replace('test', 'robot')}\n"
        if command[2].endswith("robot.proto"):
            return original.replace(b"Value", b"Robot")
        assert command == ["git", "show", f"v0.2.0:{name}"]
        return original

    monkeypatch.setattr(subprocess, "run", tagged_run)
    monkeypatch.setattr(subprocess, "check_output", tagged_output)
    assert protocol_baseline.regen_protocol(tmp_path, "rlmesh-realtime-v1") == 0
    unfrozen.write_bytes(b'syntax = "proto3"; package test; message Robot {}\n')
    assert protocol_baseline.breaking_protocols(tmp_path) == 0
    assert protocol_baseline.verify(tmp_path) == 0
    live.write_bytes(original.replace(b"text = 1", b"text = 2"))
    assert protocol_baseline.verify(tmp_path) != 0
    assert protocol_baseline.regen_protocol(tmp_path, "rlmesh-realtime-v1") == 0
    assert protocol_baseline.verify(tmp_path) == 0
    assert protocol_baseline.breaking_protocols(tmp_path) != 0


def test_a_frozen_protocol_off_its_baseline_names_the_way_to_land_an_addition(
    tmp_path: Path,
) -> None:
    live = tmp_path / "crates/rlmesh-protocol/proto/rlmesh/test.proto"
    live.parent.mkdir(parents=True)
    live.write_text('syntax = "proto3"; package test; message Value {}\n')
    (tmp_path / "registry.toml").write_text(
        '[protocols."rlmesh-realtime-v1"]\n'
        'proto = "crates/rlmesh-protocol/proto"\n'
        'freezes = "rlmesh/test.proto"\n'
        'baseline = "baseline"\nfrozen_in = "v0.2.0"\n'
    )
    assert protocol_baseline.regen_protocol(tmp_path, "rlmesh-realtime-v1") == 0
    live.write_text(
        'syntax = "proto3"; package test; message Value { string a = 1; }\n'
    )
    [hint] = protocol_baseline.verify_protocols(tmp_path)
    assert "rlmesh-realtime-v1: differs from baseline: rlmesh/test.proto" in hint
    assert "protocol_baseline.py breaking` passes" in hint
    assert "protocol_baseline.py regen rlmesh-realtime-v1" in hint
    assert "not allowed on a frozen protocol" in hint


def test_frozen_protocol_requires_its_release_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "registry.toml").write_text(
        '[protocols."rlmesh-realtime-v1"]\n'
        'proto = "crates/rlmesh-protocol/proto"\n'
        'freezes = "rlmesh/test.proto"\n'
        'baseline = "baseline"\nfrozen_in = "v0.2.0"\n'
    )

    def missing_tag(command: list[str], **kwargs: Any) -> Any:
        raise subprocess.CalledProcessError(128, command)

    monkeypatch.setattr(subprocess, "check_output", missing_tag)
    with pytest.raises(SystemExit, match=r"cannot read v0\.2\.0"):
        protocol_baseline.breaking_protocols(tmp_path)


VERSION = "pub const WIRE_REVISION: u32 = {};\n"
CHANGED = (
    "diff --git a/v/model.txt b/v/model.txt\n--- a/v/model.txt\n"
    "+++ b/v/model.txt\n@@ -1 +1 @@\n-Resolve#1 0a\n+Resolve#1 0b\n"
)
CRYPTO = {"about": "how", "sealed": [{"key": "00", "message": "0a"}]}


def fake_git(refs: dict[str, dict[str, Any]]) -> Callable[..., str]:
    """A git reader over `refs`: each ref's revision, vector diff, proto changes and crypto.json."""

    def git(*args: str) -> str:
        if args[0] == "describe":
            return "v0.2.0-alpha.2\n"
        if args[0] == "merge-base":
            assert args[1:] == ("HEAD", "origin/main")
            return "base\n"
        if args[0] == "show":
            ref, path = args[1].split(":", 1)
            if path.endswith("/src/wire/version.rs"):
                if path != refs[ref].get("version_at", protocol_baseline.WIRE_VERSION):
                    raise subprocess.CalledProcessError(128, ["git", *args])
                return VERSION.format(refs[ref]["revision"])
            assert path == protocol_baseline.CRYPTO_VECTORS
            if "crypto" not in refs[ref]:
                raise subprocess.CalledProcessError(128, ["git", *args])
            return json.dumps(refs[ref]["crypto"])
        assert args[0] == "diff"
        if "--name-only" in args:
            return "\n".join(refs[args[2]].get("proto", []))
        return refs[args[2]].get("vectors", "")

    return git


def tree(tmp_path: Path, revision: int, crypto: Any = CRYPTO) -> Path:
    version = tmp_path / protocol_baseline.WIRE_VERSION
    version.parent.mkdir(parents=True)
    version.write_text(VERSION.format(revision))
    vectors = tmp_path / protocol_baseline.CRYPTO_VECTORS
    vectors.parent.mkdir(parents=True)
    vectors.write_text(json.dumps(crypto))
    return tmp_path


def test_a_wire_change_without_a_revision_bump_is_refused(tmp_path: Path) -> None:
    added = (
        "diff --git a/v/control.txt b/v/control.txt\n--- a/v/control.txt\n"
        "+++ b/v/control.txt\n@@ -3,0 +4 @@\n+Attach#2 0a01\n"
        "diff --git a/v/new.txt b/v/new.txt\n--- /dev/null\n+++ b/v/new.txt\n"
        "@@ -0,0 +1 @@\n+Ping#1 00\n"
    )
    assert protocol_baseline._wire_break([], added) == []
    assert protocol_baseline._wire_break([], added + CHANGED) == ["v/model.txt"]
    assert protocol_baseline._wire_break(["p/session.proto"], "") == ["p/session.proto"]

    root = tree(tmp_path, 3)
    entry = {"proto": "p"}
    for released, refused in [(3, True), (2, False)]:
        git = fake_git(
            {
                "v0.2.0-alpha.2": {"revision": released, "proto": ["p/session.proto"]},
                "base": {"revision": 2},
            }
        )
        errors = protocol_baseline._unbumped_wire_change(root, entry, git)
        assert bool(errors) == refused, errors
        assert all("WIRE_REVISION is still 3" in e for e in errors), errors


def test_a_second_wire_change_after_a_bump_needs_its_own(tmp_path: Path) -> None:
    entry = {"proto": "p"}
    since_tag = {"revision": 2, "vectors": CHANGED}
    for current, base, refused in [
        (3, {"revision": 3, "vectors": CHANGED}, True),
        (4, {"revision": 3, "vectors": CHANGED}, False),
        (3, {"revision": 3}, False),
        (3, {"revision": 2, "vectors": CHANGED}, False),
    ]:
        root = tree(tmp_path / str(len(list(tmp_path.iterdir()))), current)
        git = fake_git({"v0.2.0-alpha.2": since_tag, "main": base})
        errors = protocol_baseline._unbumped_wire_change(root, entry, git, "main")
        assert bool(errors) == refused, (current, base, errors)
        assert all("since the base main (v/model.txt)" in e for e in errors), errors


def test_a_reference_from_before_the_crate_rename_is_read_at_the_old_path(
    tmp_path: Path,
) -> None:
    old = "crates/rlmesh-session-core/src/wire/version.rs"
    git = fake_git(
        {
            "v0.2.0-alpha.2": {
                "revision": 3,
                "version_at": old,
                "proto": ["p/session.proto"],
            },
            "base": {"revision": 3, "version_at": old, "proto": ["p/session.proto"]},
        }
    )
    errors = protocol_baseline._unbumped_wire_change(
        tree(tmp_path, 3), {"proto": "p"}, git
    )
    assert len(errors) == 2, errors
    assert (
        "since v0.2.0-alpha.2 (p/session.proto) but WIRE_REVISION is still 3"
        in errors[0]
    )
    assert "since the base base (p/session.proto)" in errors[1]
    assert all(protocol_baseline.WIRE_VERSION in e for e in errors), errors


def test_the_base_defaults_to_the_merge_base_with_origin_main(tmp_path: Path) -> None:
    git = fake_git(
        {
            "v0.2.0-alpha.2": {"revision": 2},
            "base": {"revision": 3, "proto": ["p/session.proto"]},
        }
    )
    [error] = protocol_baseline._unbumped_wire_change(
        tree(tmp_path, 3), {"proto": "p"}, git
    )
    assert "since the base base (p/session.proto)" in error, error


def test_crypto_vectors_may_grow_but_not_change(tmp_path: Path) -> None:
    old = {
        "about": "a",
        "sealed": [{"key": "00", "message": "0a"}],
        "ik": {"k_up": "01"},
    }
    grown = {
        "about": "a",
        "sealed": [{"key": "00", "message": "0a", "note": "x"}, {"key": "01"}],
        "ik": {"k_up": "01", "k_down": "02"},
        "pairing": {},
    }
    assert protocol_baseline._json_break(old, grown) == []
    changed = {"about": "a", "sealed": [{"key": "00", "message": "0b"}], "ik": {}}
    assert protocol_baseline._json_break(old, changed) == [
        "/sealed/0/message changed",
        "/ik/k_up removed",
    ]
    assert protocol_baseline._json_break(old, {**old, "sealed": []}) == [
        "/sealed/0 removed"
    ]
    assert protocol_baseline._json_break(1, True) == ["/ changed"]

    entry = {"proto": "p"}
    retold = {**CRYPTO, "about": "said another way"}
    changed = {"about": "how", "sealed": [{"key": "00", "message": "0b"}]}
    for crypto, refused in [(CRYPTO, False), (retold, False), (changed, True)]:
        root = tree(tmp_path / str(len(list(tmp_path.iterdir()))), 3, crypto)
        git = fake_git(
            {
                "v0.2.0-alpha.2": {"revision": 3, "crypto": CRYPTO},
                "base": {"revision": 3},
            }
        )
        errors = protocol_baseline._unbumped_wire_change(root, entry, git)
        assert bool(errors) == refused, errors
    assert (
        f"{protocol_baseline.CRYPTO_VECTORS} (/sealed/0/message changed)" in errors[0]
    )


def test_the_wire_check_fails_loudly_without_a_release_tag_or_a_base(
    tmp_path: Path,
) -> None:
    def no_git(*args: str) -> str:
        raise subprocess.CalledProcessError(128, ["git", *args])

    root = tree(tmp_path, 3)
    with pytest.raises(SystemExit, match="shallow clone"):
        protocol_baseline._unbumped_wire_change(root, {"proto": "p"}, no_git)

    tagged = fake_git({"v0.2.0-alpha.2": {"revision": 2}})

    def no_base(*args: str) -> str:
        if args[0] == "merge-base":
            raise subprocess.CalledProcessError(1, ["git", *args])
        return tagged(*args)

    with pytest.raises(SystemExit, match="--base REF"):
        protocol_baseline._unbumped_wire_change(root, {"proto": "p"}, no_base)
