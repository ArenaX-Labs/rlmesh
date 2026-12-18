from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, ClassVar

import pytest

from conformance.driver import __main__ as cli
from conformance.driver import program as transport
from conformance.driver.program import Failure, Launch
from conformance.driver.run import (
    BindingFile,
    Catalogue,
    Outcome,
    Runner,
    _tree_hash,
    judge,
)
from conformance.driver.scenario import SCENARIOS, Scenario, Trial

FAKE = r"""
import json, socket, sys, time
host, port = sys.argv[sys.argv.index("--connect") + 1].rsplit(":", 1)
conn = socket.create_connection((host, int(port)))
for line in conn.makefile("rb"):
    request = json.loads(line)
    op = request["op"]
    if op == "crash":
        sys.exit(3)
    if op == "hang":
        time.sleep(60)
    if op == "garbage":
        conn.sendall(b"not json\n")
        continue
    reply = {"id": request["id"], "ok": {"echo": request["args"]}} if op in ("echo", "exit") else {"id": request["id"], "unsupported": op}
    conn.sendall(json.dumps(reply).encode() + b"\n")
    if op == "exit":
        break
"""


class FakeProgram:
    """An in-process program that echoes `echo`, refuses `fail`, and implements nothing else."""

    touched: ClassVar[set[str]] = set()

    def handle(self, request: Mapping[str, Any]) -> dict[str, Any]:
        op = request["op"]
        if op in ("echo", "exit"):
            return {"id": request["id"], "ok": {"echo": request.get("args", {})}}
        if op == "fail":
            return {
                "id": request["id"],
                "error": {"class": "ValueError", "text": "refused"},
            }
        return {"id": request["id"], "unsupported": op}


class FakePrograms:
    def __init__(self, launch: Launch | None = None) -> None:
        self._launch = launch

    def dispatcher(self, binding: str) -> Callable[[], Any] | None:
        return None if self._launch else FakeProgram

    def launch(self, binding: str) -> Launch | None:
        return self._launch

    def build(self, binding: str) -> None:
        return None


CATALOGUE = Catalogue(
    capabilities={
        "fake.echo": {
            "title": "Echo",
            "group": "fake.all",
            "scopes": ["host"],
            "area": "fake",
        },
        "fake.other": {
            "title": "Other",
            "group": "fake.all",
            "scopes": ["host"],
            "area": "fake",
        },
        "fake.client": {
            "title": "Client",
            "group": "fake.all",
            "scopes": ["client"],
            "area": "fake",
        },
    },
    groups={"fake.all": {"title": "All", "area": "fake"}},
    scopes={"host": "Host", "client": "Client"},
    core_owned=[],
)


@pytest.fixture
def scenarios() -> Iterator[Callable[..., Scenario]]:
    added: list[str] = []

    def add(capability: str, name: str, run: Callable[[Trial], None]) -> Scenario:
        entry = Scenario(capability, name, "usable", "host", run)
        SCENARIOS[entry.id] = entry
        added.append(entry.id)
        return entry

    yield add
    for sid in added:
        SCENARIOS.pop(sid, None)


def echo(t: Trial) -> None:
    t.step("echo")
    t.check("echo", t.call("echo", value=1)["echo"], {"value": 1})


def unsupported(t: Trial) -> None:
    t.step("missing op")
    t.call("not.implemented")


def failing(t: Trial) -> None:
    t.step("refused")
    t.call("fail")


def run(
    entries: list[Scenario], launch: Launch | None = None, binding: str = "fake"
) -> dict[str, Outcome]:
    runner = Runner(FakePrograms(launch), lambda _: None, lambda _: None)  # type: ignore[arg-type]
    return runner.run(binding, entries, [1])


def file(**fields: Any) -> BindingFile:
    return BindingFile(
        "fake",
        fields.get("scopes", ["host"]),
        fields.get("quirks", []),
        fields.get("na", []),
        fields.get("expected", []),
    )


def errors(
    outcomes: Mapping[str, Outcome],
    label: str = "unreleased",
    in_ci: bool = True,
    **fields: Any,
) -> list[str]:
    binding_file = file(**fields)
    return judge(
        "fake", label, CATALOGUE, binding_file, outcomes, binding_file.quirks, in_ci
    ).errors


def test_an_unlisted_unsupported_reply_fails_and_never_counts_as_a_pass(
    scenarios: Any,
) -> None:
    outcomes = run([scenarios("fake.echo", "missing", unsupported)])
    assert outcomes["fake.echo/missing"].status == "unsupported at missing op"
    assert any(
        "FAIL fake fake.echo/missing seed=1 unsupported" in e for e in errors(outcomes)
    )


def test_an_unlisted_failure_fails_with_a_replay_command(scenarios: Any) -> None:
    outcomes = run([scenarios("fake.echo", "refused", failing)])
    found = [e for e in errors(outcomes) if e.startswith("FAIL")]
    assert len(found) == 1
    assert "--binding fake --scenario fake.echo/refused --seed 1 --trace" in found[0]


def test_a_listed_failure_is_accepted_and_one_that_now_passes_is_stale(
    scenarios: Any,
) -> None:
    outcomes = run(
        [
            scenarios("fake.echo", "refused", failing),
            scenarios("fake.other", "echo", echo),
        ]
    )
    expected = [
        {"scenario": "fake.echo/refused", "step": "refused", "kind": "error"},
        {"scenario": "fake.other/echo", "step": "echo", "kind": "check"},
    ]
    found = errors(outcomes, expected=expected)
    assert not any("fake.echo/refused" in e for e in found)
    assert any(
        "expected failure fake.other/echo (check at echo) did not happen" in e
        for e in found
    )


def test_an_unused_quirk_fails(scenarios: Any) -> None:
    outcomes = run([scenarios("fake.echo", "echo", echo)])
    quirk = {
        "scenario": "fake.echo/echo",
        "step": "echo",
        "field": "value",
        "value": 2,
        "reason": "r",
        "used": False,
    }
    assert any("matched nothing" in e for e in errors(outcomes, quirks=[quirk]))


def test_an_unused_not_applicable_entry_fails(scenarios: Any) -> None:
    outcomes = run([scenarios("fake.echo", "echo", echo)])
    na = [
        {"capability": "fake.echo", "reason": "r"},
        {"capability": "fake.client", "reason": "r"},
    ]
    found = errors(outcomes, na=na)
    assert any("fake.echo passes every scenario" in e for e in found)
    assert any("fake.client is not in the binding's scope" in e for e in found)


@pytest.mark.parametrize(
    ("label", "in_ci", "problem"),
    [
        ("stable", True, "fake.other is no scenario"),
        ("stable", False, "its run is not in CI"),
        ("preview", True, "fake.other is no scenario"),
        ("experimental", True, None),
        ("unreleased", True, None),
    ],
)
def test_a_label_the_results_do_not_support_fails(
    scenarios: Any, label: str, in_ci: bool, problem: str | None
) -> None:
    outcomes = run([scenarios("fake.echo", "echo", echo)])
    found = [
        e for e in errors(outcomes, label=label, in_ci=in_ci) if "release label" in e
    ]
    assert (problem is None and not found) or any(problem in e for e in found)


def test_an_experimental_label_needs_one_proven_capability(scenarios: Any) -> None:
    outcomes = run([scenarios("fake.echo", "refused", failing)])
    assert any(
        "no capability is proven" in e for e in errors(outcomes, label="experimental")
    )


@pytest.fixture
def fake_process(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Launch:
    script = tmp_path / "fake.py"
    script.write_text(FAKE)
    monkeypatch.setattr(transport, "REPLY_SECONDS", 1.0)
    return Launch([sys.executable, str(script)], {})


def op(name: str) -> Callable[[Trial], None]:
    def scenario(t: Trial) -> None:
        t.step(name)
        t.call(name)

    return scenario


@pytest.mark.parametrize(
    ("name", "kind"),
    [("crash", "crash"), ("hang", "timeout"), ("garbage", "malformed")],
)
def test_a_crash_a_timeout_and_a_malformed_reply_are_fatal_and_the_fix_command_refuses_them(
    scenarios: Any,
    fake_process: Launch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    kind: str,
) -> None:
    outcomes = run([scenarios("fake.echo", name, op(name))], launch=fake_process)
    failure = outcomes[f"fake.echo/{name}"].failure
    assert failure is not None and failure[1].kind == kind
    expected = [{"scenario": f"fake.echo/{name}", "step": name, "kind": kind}]
    assert any(e.startswith("FAIL") for e in errors(outcomes, expected=expected))
    (tmp_path / "bindings").mkdir()
    cli._fix(tmp_path, "fake", file(), outcomes, [f"fake.echo/{name}"])
    assert json.loads((tmp_path / "bindings" / "fake.expected.json").read_text()) == []
    assert "can never be accepted" in capsys.readouterr().out


def test_the_fix_command_writes_only_the_scenarios_it_names(
    scenarios: Any, tmp_path: Path
) -> None:
    outcomes = run(
        [
            scenarios("fake.echo", "refused", failing),
            scenarios("fake.other", "missing", unsupported),
        ]
    )
    (tmp_path / "bindings").mkdir()
    keep = {"scenario": "fake.zzz/kept", "step": "s", "kind": "check"}
    cli._fix(tmp_path, "fake", file(expected=[keep]), outcomes, ["fake.echo/refused"])
    written = json.loads((tmp_path / "bindings" / "fake.expected.json").read_text())
    assert written == [
        {"scenario": "fake.echo/refused", "step": "refused", "kind": "error"},
        keep,
    ]


def test_a_floor_drop_fails_and_a_rise_only_asks_for_an_edit(
    scenarios: Any, tmp_path: Path
) -> None:
    outcomes = run([scenarios("fake.echo", "echo", echo)])
    judgement = judge("fake", "unreleased", CATALOGUE, file(), outcomes, [], True)
    (tmp_path / "floor.toml").write_text("[proven]\nfake = 2\n")
    assert any("below its floor of 2" in e for e in cli._floor(tmp_path, [judgement]))
    (tmp_path / "floor.toml").write_text("[proven]\nfake = 0\n")
    assert cli._floor(tmp_path, [judgement]) == []


def test_a_results_hash_changes_when_an_input_changes(tmp_path: Path) -> None:
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.txt").write_text("one")
    before = _tree_hash(tmp_path, ["src"])
    (tmp_path / "src" / "a.txt").write_text("two")
    assert _tree_hash(tmp_path, ["src"]) != before


def test_python_failing_a_scenario_fails_every_other_binding_as_reference(
    scenarios: Any,
) -> None:
    entry = scenarios("fake.echo", "refused", failing)
    runner = Runner(FakePrograms(), lambda _: None, lambda _: None)  # type: ignore[arg-type]
    runner.reference[(entry.id, 1)] = Failure("error", "refused", "Python broke")
    failure = runner.run("other", [entry], [1])[entry.id].failure
    assert failure is not None and failure[1].kind == "error"
    found = runner._compare("other", entry, 1, [])
    assert found is not None and found.kind == "reference"
