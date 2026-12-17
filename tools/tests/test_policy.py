from __future__ import annotations

from pathlib import Path, PurePosixPath

import pytest
import tomllib

from tools.policy import check_rlmesh_policy as policy

ROOT = Path(__file__).resolve().parents[2]
Hit = policy.hygiene.Hit


def test_the_build_knows_exactly_the_manifest_editions() -> None:
    lib = 'pub const CURRENT_WORKFLOW_EDITION: &str = "2026.10";\n' + (
        'Edition::E2026_06 => "2026.06",\nEdition::E2026_10 => "2026.10",\n'
    )
    assert policy._edition_arms(lib) == ["2026.06", "2026.10"]
    assert not policy._check_edition_source(lib, "2026.10", ["2026.06", "2026.10"])
    assert policy._check_edition_source(lib, "2026.06", ["2026.06", "2026.10"])
    assert policy._check_edition_source(lib, "2026.10", ["2026.10"])
    assert policy._check_edition_source(
        lib, "2026.10", ["2026.06", "2026.10", "2027.04"]
    )


PREVIOUS = """[editions]
current = "2026.10"

[editions.sealed."2026.06"]
sealed_in = "0.1.0"
spec_sha256 = "checksum"
"""


def test_a_dropped_edition_needs_a_reason_and_cannot_be_current() -> None:
    sealed = tomllib.loads(PREVIOUS)["editions"]["sealed"]
    assert policy._known_editions(sealed, "2026.10") == ["2026.06", "2026.10"]
    dropped = {"2026.06": {**sealed["2026.06"], "dropped": "0.2 is a major break"}}
    assert policy._known_editions(dropped, "2026.10") == ["2026.10"]
    assert policy._check_dropped_editions(dropped, "2026.10") == []
    assert policy._check_dropped_editions({"2026.06": {"dropped": " "}}, "2026.10")
    assert policy._check_dropped_editions(dropped, "2026.06")


def test_a_released_seal_record_never_changes() -> None:
    sealed = tomllib.loads(PREVIOUS)["editions"]["sealed"]
    dropped = {"2026.06": {**sealed["2026.06"], "dropped": "reason"}}
    assert not policy._changed_sealed_records(PREVIOUS, sealed)
    assert not policy._changed_sealed_records(PREVIOUS, dropped)
    for field, value in {"sealed_in": "0.2.0", "spec_sha256": "rewritten"}.items():
        changed = {name: dict(entry) for name, entry in sealed.items()}
        changed["2026.06"][field] = value
        assert policy._changed_sealed_records(PREVIOUS, changed) == ["2026.06"]
    assert policy._changed_sealed_records(PREVIOUS, {}) == ["2026.06"]
    assert not policy._changed_sealed_records("", {})
    workflow = """[workflow.editions."2026.06"]
status = "sealed"
sealed_in = "0.1.0"
spec_sha256 = "checksum"

[workflow.editions."2026.10"]
status = "provisional"
"""
    assert not policy._changed_sealed_records(workflow, sealed)
    assert policy._changed_sealed_records(workflow, {}) == ["2026.06"]


def test_a_released_package_carries_the_repository_licence_texts(
    tmp_path: Path,
) -> None:
    for name in ("LICENSE-APACHE", "LICENSE-MIT"):
        (tmp_path / name).write_text(name)
    for package in ("linked", "broken", "bare", "edited"):
        (tmp_path / package).mkdir()
    for name in ("LICENSE-APACHE", "LICENSE-MIT"):
        (tmp_path / "linked" / name).symlink_to(f"../{name}")
        (tmp_path / "broken" / name).symlink_to(f"../../{name}")
        (tmp_path / "edited" / name).write_text("another text")
    packages = [PurePosixPath(p) for p in ("linked", "broken", "bare", "edited")]

    errors = policy.check_license_files(tmp_path, packages)

    assert errors == [
        "bare/LICENSE-APACHE is missing or a broken link, so the package would be released without it",
        "broken/LICENSE-APACHE is missing or a broken link, so the package would be released without it",
        "edited/LICENSE-APACHE differs from the repository's LICENSE-APACHE",
        "bare/LICENSE-MIT is missing or a broken link, so the package would be released without it",
        "broken/LICENSE-MIT is missing or a broken link, so the package would be released without it",
        "edited/LICENSE-MIT differs from the repository's LICENSE-MIT",
    ]


def test_rust_version_follows_the_toolchain() -> None:
    assert not policy._check_rust_version("1.99", "1.99")
    assert not policy._check_rust_version({"version": "1.99.0"}, "1.99")
    assert policy._check_rust_version("1.100", "1.99")
    assert policy._check_rust_version("stable", "1.99")
    assert policy._check_rust_version(None, "1.99")
    assert policy._check_rust_version("1.99", None)


def test_every_version_file_carries_the_release_version() -> None:
    header = policy.VersionFile(
        PurePosixPath("rlmesh.h"), '#define RLMESH_VERSION "{version}"'
    )
    assert not policy._check_version_file(
        header, '#define RLMESH_VERSION "0.2.0-rc.1"\n', "0.2.0-rc.1"
    )
    assert policy._check_version_file(
        header, '#define RLMESH_VERSION "0.1.0"\n', "0.2.0"
    )
    assert policy._check_version_file(header, "/* no macro */\n", "0.2.0")
    wheel = policy.VersionFile(PurePosixPath("pyproject.toml"), 'version = "{pep440}"')
    assert not policy._check_version_file(wheel, 'version = "0.2.0rc1"\n', "0.2.0-rc.1")


def _registry(root: Path, manifest: str) -> policy.Registry:
    (root / "mise.toml").write_text('[tasks."test:tools"]\nrun = "true"\n')
    (root / ".mise/tasks/test").mkdir(parents=True)
    (root / ".mise/tasks/test/cpp").write_text("#!/bin/sh\n")
    (root / "tools").mkdir()
    return policy.Registry(root, tomllib.loads(manifest), {})


def test_a_suite_names_real_inputs_and_a_task(tmp_path: Path) -> None:
    registry = _registry(
        tmp_path,
        """
[suites.tools]
inputs = ["tools"]
test = "test:tools"

[suites.files]
inputs = ["tools"]
test = "test:cpp"

[suites.gone]
inputs = ["missing"]
test = "test:nothing"

[suites.empty]
test = "test:tools"
""",
    )
    assert policy._validate_components(registry) == [
        "[suites.gone].inputs names missing, which does not exist",
        "[suites.gone].test names test:nothing, not a mise task",
        "[suites.empty].inputs must name the paths the suite tests",
    ]


def test_the_registry_components_and_suites_pass() -> None:
    registry = policy.registry_module.load(ROOT)
    assert registry.suites
    assert policy._validate_components(registry) == []


def test_a_component_tests_directory_must_exist(tmp_path: Path) -> None:
    (tmp_path / "python").mkdir()
    registry = _registry(
        tmp_path,
        '[bindings.python]\npath = "python"\ntests = "python/tests"\ntest = "test:tools"\n',
    )
    assert policy._validate_components(registry) == [
        "[bindings.python].tests does not exist: python/tests"
    ]


WORKFLOW = """
jobs:
  fast:
    steps:
      - run: mise run --skip-tools check
      - run: |
          mise run --skip-tools test:ci
      - run: CC=clang mise run --skip-tools test:board
"""
TASKS = {
    "test:ci": {"depends": ["test:parity"], "run": ["mise run test"]},
    "test": {"depends": ["test:rust", "test:python"]},
    "test:csharp": {"run": "python csharp/tools/run.py test"},
    "check": {"depends": ["fmt --check", "lint"]},
}
FILE_TASKS = {
    "test:parity": '#!/bin/sh\n#MISE depends=["build:fixtures"]\nmise run test:cpp\n',
    "test:board": "#!/bin/sh\n",
}


def test_ci_reaches_tasks_through_depends_and_mise_run() -> None:
    assert policy.ci_tasks(WORKFLOW, TASKS, FILE_TASKS) == {
        "check",
        "fmt",
        "lint",
        "test:ci",
        "test:parity",
        "build:fixtures",
        "test:cpp",
        "test",
        "test:rust",
        "test:python",
        "test:board",
    }


def _coverage(bindings: str) -> list[str]:
    reached = policy.ci_tasks(WORKFLOW, TASKS, FILE_TASKS)
    return policy.check_ci_coverage(tomllib.loads(bindings), "ci.yml", reached)


def test_a_binding_test_outside_ci_needs_ci_false_and_a_reason() -> None:
    assert _coverage('[bindings.python]\ntest = "test:python"\n') == []
    assert (
        _coverage(
            '[integrations.board]\ntest = "test:board"\n'
            '[bindings.csharp]\ntest = "test:csharp"\nci = false\nci_reason = "unshipped"\n'
        )
        == []
    )
    assert _coverage('[bindings.csharp]\ntest = "test:csharp"\n') == [
        "[bindings.csharp].test test:csharp is not run by ci.yml or the tasks it "
        "runs; run it there, or set ci = false with a ci_reason"
    ]
    assert _coverage('[bindings.csharp]\ntest = "test:csharp"\nci = false\n') == [
        "[bindings.csharp].ci = false needs a ci_reason"
    ]
    assert _coverage(
        '[bindings.python]\ntest = "test:python"\nci = false\nci_reason = "r"\n'
    ) == [
        "[bindings.python].ci = false, but ci.yml runs test:python; drop ci and ci_reason"
    ]
    assert _coverage('[bindings.python]\ntest = "test:python"\nci_reason = "r"\n') == [
        "[bindings.python].ci_reason is set, but ci = false is not"
    ]


def test_layout_exceptions_are_exact() -> None:
    hits = [Hit("a.rs", 3, "a second test module `x`")]
    assert policy.check_layout(hits, ["a.rs"]) == []
    assert policy.check_layout(hits, []) == ["a.rs:3: a second test module `x`"]
    assert policy.check_layout([], ["a.rs"]) == [
        "a.rs no longer breaks the Rust unit-test layout rule; remove it from "
        "[policy].layout_exceptions"
    ]


@pytest.mark.parametrize(
    ("count", "errors"),
    [
        (4, []),
        (
            5,
            [
                "rust-sleeps: 5 in test code, baseline.toml allows 4; remove the new "
                "ones (`python tools/policy/check_rlmesh_policy.py --list rust-sleeps`)"
            ],
        ),
        (
            3,
            [
                "rust-sleeps: 3 in test code, below the baseline of 4; lower the "
                "baseline to 3 (`python tools/policy/check_rlmesh_policy.py "
                "--write-baseline`)"
            ],
        ),
    ],
)
def test_a_ratchet_count_must_equal_its_baseline(count: int, errors: list[str]) -> None:
    assert (
        policy.check_ratchets(
            {"rust-sleeps": count}, {"rust-sleeps": 4}, "baseline.toml"
        )
        == errors
    )


def test_a_ratchet_without_a_baseline_fails() -> None:
    assert policy.check_ratchets({"rust-sleeps": 0}, {}, "baseline.toml") == [
        "baseline.toml has no count for rust-sleeps; run "
        "`python tools/policy/check_rlmesh_policy.py --write-baseline`"
    ]


def test_the_rendered_baseline_reads_back() -> None:
    counts = {"rust-sleeps": 4, "python-sleeps": 0}
    assert tomllib.loads(policy.render_baseline(counts)) == counts


def _tree(root: Path, test_code: str, baseline: int) -> policy.Registry:
    (root / "crates/demo/tests").mkdir(parents=True)
    (root / "crates/demo/tests/flow.rs").write_text(test_code)
    (root / "baseline.toml").write_text(
        policy.render_baseline(
            {
                rule: baseline if rule == "rust-sleeps" else 0
                for rule in policy.hygiene.RATCHETS
            }
        )
    )
    manifest = tomllib.loads('[policy]\nbaseline = "baseline.toml"\n')
    crate = policy.registry_module.Crate(
        "demo", PurePosixPath("crates/demo"), "0.1.0", False, frozenset(), frozenset()
    )
    return policy.Registry(root, manifest, {"demo": crate})


SLEEPY = "#[test]\nfn waits() {\n    std::thread::sleep(D);\n}\n"


@pytest.mark.parametrize("baseline", [0, 1, 2])
def test_test_code_is_read_from_the_files_git_lists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, baseline: int
) -> None:
    registry = _tree(tmp_path, SLEEPY, baseline)
    monkeypatch.setattr(
        policy, "_git_output", lambda root, args: "crates/demo/tests/flow.rs\0"
    )
    errors = policy._validate_test_code(registry)
    if baseline == 1:
        assert errors == []
    elif baseline == 0:
        assert errors[0].startswith(
            "rust-sleeps: 1 in test code, baseline.toml allows 0"
        )
        assert errors[1:] == [
            "  in a changed file: crates/demo/tests/flow.rs:3: sleep in test code"
        ]
    else:
        assert errors == [
            "rust-sleeps: 1 in test code, below the baseline of 2; lower the baseline "
            "to 1 (`python tools/policy/check_rlmesh_policy.py --write-baseline`)"
        ]


def test_a_hard_rule_fails_naming_the_file_and_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = _tree(tmp_path, "#[test]\n#[ignore]\nfn later() {}\n", 0)
    monkeypatch.setattr(
        policy, "_git_output", lambda root, args: "crates/demo/tests/flow.rs\0"
    )
    assert policy._validate_test_code(registry) == [
        'crates/demo/tests/flow.rs:2: `#[ignore]` without a reason: `#[ignore = "…"]`'
    ]


def test_no_io_code_fails_on_io_and_on_a_listed_path_that_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = _tree(tmp_path, "fn f() {\n    let _ = Instant::now();\n}\n", 0)
    registry.manifest["policy"]["no_io"] = ["crates/demo/tests", "crates/demo/gone.rs"]
    monkeypatch.setattr(
        policy, "_git_output", lambda root, args: "crates/demo/tests/flow.rs\0"
    )
    assert policy._validate_test_code(registry) == [
        "[policy].no_io names crates/demo/gone.rs, which is not a Rust file or a "
        "directory with one; name the code's current path",
        "crates/demo/tests/flow.rs:2: `Instant` in no-IO code: take the time as "
        "`now_ns`, return an `Output` for the IO half to perform",
    ]


def test_a_no_io_entry_needs_a_rust_file() -> None:
    paths = ["crates/a/src/state.rs", "crates/a/src/state/x.rs", "crates/a/notes.md"]
    assert (
        policy.check_no_io_paths(["crates/a/src/state.rs", "crates/a/src/state"], paths)
        == []
    )
    assert policy.check_no_io_paths(
        ["crates/a/notes.md", "crates/a/src/stat"], paths
    ) == [
        f"[policy].no_io names {entry}, which is not a Rust file or a directory with "
        "one; name the code's current path"
        for entry in ("crates/a/notes.md", "crates/a/src/stat")
    ]


def test_the_registry_no_io_code_does_no_io() -> None:
    registry = policy.registry_module.load(ROOT)
    files = policy._test_code_files(ROOT)
    assert files is not None and policy._no_io(registry)
    assert (
        policy.check_no_io_paths(policy._no_io(registry), [p for p, _ in files]) == []
    )
    assert policy._scan(registry, files)["rust-no-io"] == []


def test_write_baseline_only_lowers(tmp_path: Path) -> None:
    registry = _tree(tmp_path, SLEEPY, 0)
    hits = {rule: [] for rule in policy.hygiene.RATCHETS}
    hits["rust-sleeps"] = [Hit("crates/demo/tests/flow.rs", 3, "sleep in test code")]
    assert policy._write_baseline(registry, hits) == 1
    assert tomllib.loads((tmp_path / "baseline.toml").read_text())["rust-sleeps"] == 0
    hits["rust-sleeps"] = []
    (tmp_path / "baseline.toml").write_text("rust-sleeps = 2\n")
    assert policy._write_baseline(registry, hits) == 0
    assert tomllib.loads((tmp_path / "baseline.toml").read_text())["rust-sleeps"] == 0


FENCE = {"features": ["cli/gw"], "crates": ["a"], "filter": "test(/gw/) | binary(only)"}


def fenced_files(
    *files: tuple[str, str],
) -> dict[str, list[tuple[PurePosixPath, str, str]]]:
    return {
        "a": [(PurePosixPath(path), f"crates/a/{path}", text) for path, text in files]
    }


def test_a_test_gated_on_a_fenced_feature_must_be_selected() -> None:
    files = fenced_files(
        ("src/x.rs", '#[test]\nfn reads() { if cfg!(feature = "gw") {} }\n'),
        ("src/y.rs", '#[test]\nfn reads_gw() { if cfg!(feature = "gw") {} }\n'),
        ("src/z.rs", "#[test]\nfn plain() {}\n"),
        ("tests/only.rs", '#![cfg(feature = "gw")]\n#[test]\nfn t() {}\n'),
    )
    assert policy.check_fenced_filter("gw", FENCE, files) == [
        "crates/a/src/x.rs:2: `x::reads` changes with the gw feature but "
        "[fenced.gw].filter does not select it; put gw in its name or widen the filter"
    ]


def test_a_module_gated_in_its_parent_gates_the_tests_in_its_file() -> None:
    files = fenced_files(
        ("src/lib.rs", '#[cfg(feature = "gw")]\nmod relay;\n'),
        ("src/relay/tests.rs", "#[test]\nfn t() {}\n"),
    )
    fence = {**FENCE, "filter": "test(t)"}
    assert policy.check_fenced_filter("gw", fence, files) == []
    (error, _) = policy.check_fenced_filter(
        "gw", {**fence, "filter": "test(=t)"}, files
    )
    assert error.startswith("crates/a/src/relay/tests.rs:2: `relay::tests::t`")


def test_a_fence_without_a_filter_runs_everything_and_a_bad_one_fails() -> None:
    files = fenced_files(("src/x.rs", '#[test]\n#[cfg(feature = "gw")]\nfn t() {}\n'))
    assert policy.check_fenced_filter("gw", {"features": ["gw"]}, files) == []
    (error,) = policy.check_fenced_filter("gw", {**FENCE, "filter": "kind(lib)"}, files)
    assert error.startswith("[fenced.gw].filter: 'kind(lib)' is not")


def test_the_registry_fenced_filters_select_every_gated_test() -> None:
    registry = policy.registry_module.load(ROOT)
    assert any("filter" in fence for fence in registry.manifest["fenced"].values())
    assert policy._validate_fenced_filters(registry) == []


def test_a_fenced_filter_term_that_selects_no_test_fails() -> None:
    files = fenced_files(("src/x.rs", "#[test]\nfn t_gw() {}\n"))
    assert policy.check_fenced_filter("gw", FENCE, files) == [
        "[fenced.gw].filter: 'binary(only)' selects no test"
    ]
