from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tools.policy import protocol_baseline

NAME = "rlmesh-realtime-v1"
PAIR = "proto/rlmesh/pair.proto"
ROBOT = "proto/rlmesh/robot.proto"
LINES = f"{protocol_baseline.WIRE_VECTORS}/pair.txt"
NEW_LINES = f"{protocol_baseline.WIRE_VECTORS}/later.txt"
ROBOT_LINES = f"{protocol_baseline.WIRE_VECTORS}/robot.txt"
CRYPTO_PIN = protocol_baseline.CRYPTO_VECTORS
REVISION = "pub const WIRE_REVISION: u32 = {};\n"


def git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=root,
        check=True,
        capture_output=True,
        env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull},
    )


def edit(root: Path, name: str, old: str, new: str) -> None:
    text = (root / name).read_text()
    assert old in text
    (root / name).write_text(text.replace(old, new))


@pytest.fixture
def frozen(tmp_path: Path) -> Path:
    """A repo whose release v0.2.0 froze `PAIR` and its pins, tagged."""
    files = {
        "registry.toml": f'[protocols."{NAME}"]\nproto = "proto"\n'
        'freezes = "rlmesh/pair.proto"\nbaseline = "baseline"\nfrozen_in = "v0.2.0"\n'
        f'pins = ["{LINES}", "{CRYPTO_PIN}#pair"]\n',
        PAIR: 'syntax = "proto3"; package test; message Pair { string text = 1; }\n',
        ROBOT: 'syntax = "proto3"; package test; message Robot { string text = 1; }\n',
        LINES: "Hello#1 0a\nHello#2 0b\n",
        ROBOT_LINES: "Attach#1 0a\nAttach#2 0b\n",
        protocol_baseline.WIRE_VERSION: REVISION.format(4),
        CRYPTO_PIN: '{"pair": {"k": "00"}, "robot": {"k": "00"}}',
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "alpha")
    git(tmp_path, "tag", "-am", "alpha", "v0.2.0-alpha.1")
    release(tmp_path, "0.2.0")
    return tmp_path


def release(root: Path, version: str) -> None:
    (root / "Cargo.toml").write_text(f'[workspace.package]\nversion = "{version}"\n')
    assert protocol_baseline.regen_protocol(root, NAME) == 0
    git(root, "add", "-A")
    git(root, "commit", "-qm", "release")
    git(root, "tag", "-am", "release", f"v{version}")


def test_a_freeze_covers_the_pair_file_and_no_other(frozen: Path) -> None:
    edit(frozen, ROBOT, "text = 1", "text = 2")
    assert protocol_baseline.verify(frozen) == 0
    assert protocol_baseline.breaking_protocols(frozen) == 0


def test_regenerating_snapshot_cannot_hide_a_wire_break(frozen: Path) -> None:
    edit(frozen, PAIR, "text = 1", "text = 2")
    assert protocol_baseline.regen_protocol(frozen, NAME) == 0
    assert protocol_baseline.verify(frozen) == 0
    assert protocol_baseline.breaking_protocols(frozen) != 0


def test_a_frozen_protocol_off_its_baseline_names_the_way_to_land_an_addition(
    frozen: Path,
) -> None:
    edit(frozen, PAIR, "text = 1;", "text = 1; string more = 2;")
    [hint] = protocol_baseline.verify_protocols(frozen)
    assert f"{NAME}: differs from baseline: rlmesh/pair.proto" in hint
    assert "protocol_baseline.py breaking` passes" in hint
    assert f"protocol_baseline.py regen {NAME}" in hint
    assert "not allowed on a frozen protocol" in hint
    assert protocol_baseline.breaking_protocols(frozen) == 0


@pytest.mark.parametrize(
    ("name", "old", "new", "broken"),
    [
        (LINES, "0b\n", "0b\nHello#3 0c\n", ""),
        (LINES, "Hello#2 0b", "Hello#2 0c", LINES),
        (LINES, "Hello#2 0b\n", "", LINES),
        (LINES, "Hello#1 0a\nHello#2 0b", "Hello#2 0b\nHello#1 0a", LINES),
        (CRYPTO_PIN, '"pair": {"k": "00"}', '"pair": {"k": "01"}', "/pair/k changed"),
        (CRYPTO_PIN, '"pair": {"k": "00"}, ', "", "/pair removed"),
        ("registry.toml", f'"{LINES}", ', "", f"pins {LINES}"),
        ("registry.toml", 'frozen_in = "v0.2.0"\n', "", "registry.toml frozen_in"),
        ("registry.toml", "rlmesh/pair.proto", "rlmesh/robot.proto", "freezes"),
    ],
)
def test_a_pin_may_grow_after_the_freeze_but_not_change(
    frozen: Path, name: str, old: str, new: str, broken: str
) -> None:
    edit(frozen, name, old, new)
    errors = [
        e
        for e in protocol_baseline.verify_protocols(frozen, against="HEAD")
        if "since v0.2.0:" in e
    ]
    assert len(errors) == bool(broken), errors
    assert all(broken in e for e in errors), errors


def test_what_a_later_release_added_is_protected_from_then_on(frozen: Path) -> None:
    edit(frozen, PAIR, "text = 1;", "text = 1; string more = 2;")
    edit(frozen, LINES, "0b\n", "0b\nHello#3 0c\n")
    edit(frozen, "registry.toml", f'"{LINES}"', f'"{LINES}", "{NEW_LINES}"')
    (frozen / NEW_LINES).write_text("Later#1 0a\n")
    release(frozen, "0.3.0-alpha.1")
    edit(frozen, PAIR, "more = 2", "more = 3")
    assert protocol_baseline.regen_protocol(frozen, NAME) == 0
    edit(frozen, NEW_LINES, "0a", "0b")
    assert protocol_baseline.verify(frozen) == 0, "only an alpha had them"
    assert protocol_baseline.breaking_protocols(frozen) == 0
    release(frozen, "0.3.0")
    edit(frozen, PAIR, "more = 3", "more = 4")
    assert protocol_baseline.regen_protocol(frozen, NAME) == 0
    edit(frozen, LINES, "Hello#3 0c", "Hello#3 0d")
    edit(frozen, NEW_LINES, "0b", "0c")
    errors = protocol_baseline.verify_protocols(frozen)
    assert len(errors) == 2 and all("since v0.3.0" in e for e in errors), errors
    assert protocol_baseline.breaking_protocols(frozen) != 0


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (NAME, "another"),
        (f'[protocols."{NAME}"]', "[protocols]\n[other]"),
    ],
)
def test_an_entry_the_release_froze_cannot_leave_the_registry(
    frozen: Path, old: str, new: str
) -> None:
    edit(frozen, "registry.toml", old, new)
    if new == "another":
        edit(frozen, "registry.toml", 'frozen_in = "v0.2.0"\n', "")
        edit(frozen, protocol_baseline.WIRE_VERSION, "= 4", "= 5")
    edit(frozen, LINES, "Hello#2 0b", "Hello#2 0c")
    edit(frozen, PAIR, "text = 1", "text = 2")
    errors = [
        e
        for e in protocol_baseline.verify_protocols(frozen, against="HEAD")
        if e.startswith(f"{NAME}: changed or removed since v0.2.0")
    ]
    assert len(errors) == 2, errors
    assert "the entry itself" in errors[0] and LINES in errors[1], errors
    assert protocol_baseline.breaking_protocols(frozen) != 0
    (frozen / PAIR).unlink()
    assert protocol_baseline.breaking_protocols(frozen) != 0


@pytest.mark.parametrize("later", ["0.2.1", "0.2.0"])
def test_the_highest_stable_release_counts_wherever_it_was_tagged(
    frozen: Path, later: str
) -> None:
    """0.3.0 beside this branch, which then takes a 0.2.1 or no release at all."""
    git(frozen, "checkout", "-qb", "beside")
    edit(frozen, PAIR, "text = 1;", "text = 1; string more = 2;")
    edit(frozen, LINES, "0b\n", "0b\nHello#3 0c\n")
    release(frozen, "0.3.0")
    git(frozen, "checkout", "-q", "-")
    if later == "0.2.1":
        release(frozen, later)
    edit(frozen, PAIR, "text = 1;", "text = 1; int32 other = 2;")
    assert protocol_baseline.regen_protocol(frozen, NAME) == 0
    [error] = protocol_baseline.verify_protocols(frozen)
    assert f"since v0.3.0: {LINES}" in error
    assert protocol_baseline.breaking_protocols(frozen) != 0


def test_the_highest_version_is_the_last_release() -> None:
    tags = "v0.3.0-rc.1 v0.10.0-alpha.9 v0.2.10 v0.10.0-alpha.10 v0.2.9 device-v1 v1"
    order = "v0.10.0-alpha.10 v0.10.0-alpha.9 v0.3.0-rc.1 v0.2.10 v0.2.9"
    assert protocol_baseline._releases(lambda *_: tags) == order.split()


def test_no_git_setting_hides_a_change(frozen: Path) -> None:
    (frozen / ".gitattributes").write_text("* -diff\n")
    for setting, value in (
        ("diff.noprefix", "true"),
        ("diff.mnemonicPrefix", "true"),
        ("color.ui", "always"),
        ("column.ui", "always"),
    ):
        git(frozen, "config", setting, value)
        edit(frozen, LINES, "Hello#2 0b", "Hello#2 0c")
        edit(frozen, ROBOT_LINES, "Attach#2 0b", "Attach#2 0c")
        errors = protocol_baseline.verify_protocols(frozen)
        assert len(errors) == 2, (setting, errors)
        edit(frozen, LINES, "Hello#2 0c", "Hello#2 0b")
        edit(frozen, ROBOT_LINES, "Attach#2 0c", "Attach#2 0b")
        assert protocol_baseline.verify(frozen) == 0


def test_a_renamed_pin_is_a_removed_one(frozen: Path) -> None:
    git(frozen, "mv", LINES, "other.txt")
    [error] = protocol_baseline.verify_protocols(frozen)
    assert LINES in error


@pytest.mark.parametrize(
    ("name", "old", "new", "broken"),
    [
        (ROBOT_LINES, "0b\n", "0b\nAttach#3 0c\n", ""),
        (ROBOT_LINES, "Attach#2 0b", "Attach#2 0c", ROBOT_LINES),
        (ROBOT_LINES, "Attach#2 0b\n", "", ROBOT_LINES),
        (CRYPTO_PIN, '"robot": {', '"laptop": {}, "robot": {', ""),
        (
            CRYPTO_PIN,
            '"robot": {"k": "00"}',
            '"robot": {"k": "01"}',
            "/robot/k changed",
        ),
    ],
)
def test_the_robot_session_may_break_after_the_freeze_under_a_new_revision(
    frozen: Path, name: str, old: str, new: str, broken: str
) -> None:
    edit(frozen, name, old, new)
    errors = protocol_baseline.verify_protocols(frozen)
    assert len(errors) == bool(broken), errors
    for error in errors:
        assert broken in error and "since v0.2.0" in error, error
        assert "WIRE_REVISION is still 4" in error and "bump it in" in error, error
    edit(frozen, protocol_baseline.WIRE_VERSION, "= 4", "= 5")
    assert protocol_baseline.verify_protocols(frozen) == []


def test_the_release_that_freezes_checks_before_its_tag_exists_and_no_later_one_does(
    frozen: Path,
) -> None:
    git(frozen, "tag", "-d", "v0.2.0")
    assert protocol_baseline.verify(frozen) == 0
    assert protocol_baseline.breaking_protocols(frozen) == 0
    for version, why in (("0.2.0-rc.1", "lands only"), ("0.2.1", "fetch release tags")):
        (frozen / "Cargo.toml").write_text(
            f'[workspace.package]\nversion = "{version}"\n'
        )
        for check in (protocol_baseline.verify, protocol_baseline.breaking_protocols):
            with pytest.raises(SystemExit, match=why):
                check(frozen)
    git(frozen, "tag", "-d", "v0.2.0-alpha.1")
    with pytest.raises(SystemExit, match="shallow clone"):
        protocol_baseline.verify(frozen)


MODEL = f"{protocol_baseline.WIRE_VECTORS}/model.txt"
CRYPTO = {"about": "how", "sealed": [{"key": "00", "message": "0a"}]}
TAG = "v0.2.0-alpha.2"


def commit(
    revision: int,
    *,
    crypto: Any = CRYPTO,
    version_at: str = protocol_baseline.WIRE_VERSION,
    **files: str,
) -> dict[str, str]:
    """The files of one commit: `proto`'s and `model`'s text beside the rest."""
    return {
        version_at: REVISION.format(revision),
        CRYPTO_PIN: json.dumps(crypto),
        "p/session.proto": files.get("proto", "message Robot {}\n"),
        MODEL: files.get("model", "Resolve#1 0b\n"),
    }


def fake_git(refs: dict[str, dict[str, str]]) -> Callable[..., str]:
    """A git reader over `refs`: each ref's files."""

    def git(*args: str) -> str:
        if args[0] == "for-each-ref":
            return f"{TAG}\nv0.2.0-alpha.1\n"
        if args[0] == "merge-base":
            assert args[1:] == ("HEAD", "origin/main")
            return "base\n"
        if args[0] == "ls-tree":
            ref, _, tree = args[-3:]
            return "\0".join(name for name in refs[ref] if name.startswith(tree))
        assert args[0] == "show"
        ref, path = args[1].split(":", 1)
        if path not in refs[ref]:
            raise subprocess.CalledProcessError(128, ["git", *args])
        return refs[ref][path]

    return git


def tree(tmp_path: Path, revision: int, crypto: Any = CRYPTO) -> Path:
    root = tmp_path / str(len(list(tmp_path.iterdir())))
    for name, text in commit(revision, crypto=crypto).items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


EARLIER = {"proto": "message Robot { string text = 1; }\n"}
CHANGED = {"model": "Resolve#1 0a\n"}


def test_a_wire_change_without_a_revision_bump_is_refused(tmp_path: Path) -> None:
    root = tree(tmp_path, 3)
    entry = {"proto": "p"}
    (root / MODEL).write_text("Resolve#0 00\nResolve#1 0b\nResolve#2 0c\n")
    (root / MODEL).with_name("new.txt").write_text("Ping#1 00\n")
    unchanged = fake_git({TAG: commit(3), "base": commit(3)})
    assert protocol_baseline._unbumped_wire_change(root, entry, unchanged) == []

    for released, refused in [(3, True), (2, False)]:
        git = fake_git({TAG: commit(released, **EARLIER), "base": commit(2)})
        errors = protocol_baseline._unbumped_wire_change(root, entry, git)
        assert bool(errors) == refused, errors
        assert all("WIRE_REVISION is still 3" in e for e in errors), errors
        assert all("(p/session.proto)" in e for e in errors), errors


def test_a_second_wire_change_after_a_bump_needs_its_own(tmp_path: Path) -> None:
    entry = {"proto": "p"}
    for current, base, refused in [
        (3, commit(3, **CHANGED), True),
        (4, commit(3, **CHANGED), False),
        (3, commit(3), False),
        (3, commit(2, **CHANGED), False),
    ]:
        root = tree(tmp_path, current)
        git = fake_git({TAG: commit(2, **CHANGED), "main": base})
        errors = protocol_baseline._unbumped_wire_change(root, entry, git, "main")
        assert bool(errors) == refused, (current, base, errors)
        assert all(f"since the base main ({MODEL})" in e for e in errors), errors


def test_a_reference_from_before_the_crate_rename_is_read_at_the_old_path(
    tmp_path: Path,
) -> None:
    old = "crates/rlmesh-session-core/src/wire/version.rs"
    before = commit(3, version_at=old, **EARLIER)
    git = fake_git({TAG: before, "base": before})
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
    git = fake_git({TAG: commit(2), "base": commit(3, **EARLIER)})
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
        root = tree(tmp_path, 3, crypto)
        git = fake_git({TAG: commit(3), "base": commit(3, crypto=crypto)})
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

    tagged = fake_git({TAG: commit(2)})

    def no_base(*args: str) -> str:
        if args[0] == "merge-base":
            raise subprocess.CalledProcessError(1, ["git", *args])
        return tagged(*args)

    with pytest.raises(SystemExit, match="--base REF"):
        protocol_baseline._unbumped_wire_change(root, {"proto": "p"}, no_base)
