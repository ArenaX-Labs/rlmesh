from __future__ import annotations

import json
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, ClassVar

import pytest
import tomllib

from conformance.driver import __main__ as cli
from conformance.driver import program as transport
from conformance.driver.program import Failure, Launch
from conformance.driver.run import (
    BindingFile,
    Catalogue,
    Outcome,
    Runner,
    _tree_hash,
    built_executable,
    judge,
)
from conformance.driver.scenario import SCENARIOS, Scenario, Trial
from conformance.driver.scenarios import values
from tools.registry import load

FAKE = r"""
import json, os, socket, sys, time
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
    if op == "exit" and os.environ.get("FAKE_EXIT_ERROR"):
        reply = {"id": request["id"], "error": {"class": "RuntimeError", "text": "no exit"}}
    conn.sendall(json.dumps(reply).encode() + b"\n")
    if op == "exit":
        break
"""

FAKE_BLOCKING = r"""
import json, sys
report = sys.argv[sys.argv.index("--report") + 1]
with open(report, "w") as file:
    json.dump({"outcome": {"unsupported": "no blocking serve here"}}, file)
"""


class FakeProgram:
    """An in-process program that echoes `echo`, refuses `fail`, answers `answers`, and implements nothing else."""

    touched: ClassVar[set[str]] = set()
    answers: ClassVar[dict[str, Callable[[Mapping[str, Any]], Any]]] = {}

    def handle(self, request: Mapping[str, Any]) -> dict[str, Any]:
        op = request["op"]
        if op in self.answers:
            return {"id": request["id"], "ok": self.answers[op](request["args"])}
        if op in ("echo", "exit"):
            return {"id": request["id"], "ok": {"echo": request.get("args", {})}}
        if op == "fail":
            return {
                "id": request["id"],
                "error": {"class": "ValueError", "text": "refused"},
            }
        if op == "hang":
            threading.Event().wait(3)
        return {"id": request["id"], "unsupported": op}


@pytest.fixture
def answers() -> Iterator[dict[str, Callable[[Mapping[str, Any]], Any]]]:
    yield FakeProgram.answers
    FakeProgram.answers.clear()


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
    entries: list[Scenario],
    launch: Launch | None = None,
    binding: str = "fake",
    seeds: list[int] | None = None,
) -> dict[str, Outcome]:
    runner = Runner(FakePrograms(launch), lambda _: None, lambda _: None)  # type: ignore[arg-type]
    return runner.run(binding, entries, seeds or [1])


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


def recording(t: Trial) -> None:
    t.step("echo")
    sent = {"python": 1, "matches": 1, "quirky": 2, "other": 3}[t.binding]
    t.record("value", t.call("echo", value=sent)["echo"]["value"])


@pytest.mark.parametrize(
    ("binding", "problem"),
    [
        ("quirky", None),
        ("matches", "matched nothing"),
        ("other", "matched nothing"),
    ],
)
def test_a_quirk_counts_only_where_the_binding_gives_its_value_and_python_differs(
    scenarios: Any, binding: str, problem: str | None
) -> None:
    entry = scenarios("fake.echo", "echo", recording)
    runner = Runner(FakePrograms(), lambda _: None, lambda _: None)  # type: ignore[arg-type]
    quirk = {
        "scenario": entry.id,
        "step": "echo",
        "field": "value",
        "value": "2",
        "reason": "r",
    }
    runner.quirks[binding] = {(entry.id, "echo", "value"): {**quirk, "used": False}}
    outcomes = runner.run(binding, [entry], [1])
    found = judge(
        binding,
        "unreleased",
        CATALOGUE,
        file(quirks=[quirk]),
        outcomes,
        runner.quirks[binding].values(),
        True,
    ).errors
    assert (outcomes[entry.id].failure is None) == (binding != "other")
    if problem is None:
        assert found == []
    else:
        assert any(problem in e for e in found)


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


def by_seed(**steps: Callable[[Trial], None]) -> Callable[[Trial], None]:
    def scenario(t: Trial) -> None:
        steps[f"s{t.seed}"](t)

    return scenario


def missing_field(t: Trial) -> None:
    t.step("read")
    t.field(t.call("echo", value=1), "absent")


def driver_bug(t: Trial) -> None:
    t.step("read")
    _ = t.call("echo", value=1)["absent"]


def test_a_listed_failure_on_one_seed_does_not_hide_a_fatal_one_on_another(
    scenarios: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    entry = scenarios("fake.echo", "mixed", by_seed(s1=failing, s7=missing_field))
    outcomes = run([entry], seeds=[1, 7])
    expected = [{"scenario": entry.id, "step": "refused", "kind": "error"}]
    found = [e for e in errors(outcomes, expected=expected) if e.startswith("FAIL")]
    assert any("seed=7 malformed at read" in e for e in found)
    (tmp_path / "bindings").mkdir()
    cli._fix(tmp_path, "fake", file(), outcomes, [entry.id])
    assert json.loads((tmp_path / "bindings" / "fake.expected.json").read_text()) == []
    assert "can never be accepted" in capsys.readouterr().out


def test_an_expected_failure_matches_only_when_every_failing_seed_agrees(
    scenarios: Any,
) -> None:
    agree = scenarios("fake.echo", "agree", by_seed(s1=failing, s7=echo, s9=failing))
    differ = scenarios("fake.other", "differ", by_seed(s1=failing, s7=unsupported))
    outcomes = run([agree, differ], seeds=[1, 7, 9])
    expected = [
        {"scenario": agree.id, "step": "refused", "kind": "error"},
        {"scenario": differ.id, "step": "refused", "kind": "error"},
    ]
    found = [e for e in errors(outcomes, expected=expected) if e.startswith("FAIL")]
    assert not any(agree.id in e for e in found)
    assert any(f"{differ.id} seed=7 unsupported at missing op" in e for e in found)


@pytest.mark.parametrize(
    ("run_it", "kind"),
    [(missing_field, "malformed"), (driver_bug, "driver")],
)
def test_a_reply_of_the_wrong_shape_or_a_driver_bug_is_fatal(
    scenarios: Any, run_it: Callable[[Trial], None], kind: str
) -> None:
    entry = scenarios("fake.echo", "shape", run_it)
    outcomes = run([entry])
    failure = outcomes[entry.id].failure
    assert failure is not None and failure[1].kind == kind
    expected = [{"scenario": entry.id, "step": "read", "kind": kind}]
    assert any(e.startswith("FAIL") for e in errors(outcomes, expected=expected))


def test_a_missing_program_binary_is_a_driver_failure(
    scenarios: Any, tmp_path: Path
) -> None:
    entry = scenarios("fake.echo", "echo", echo)
    outcomes = run([entry], launch=Launch([str(tmp_path / "no-such-program")], {}))
    failure = outcomes[entry.id].failure
    assert failure is not None and failure[1].kind == "driver"


def test_a_binding_error_and_a_client_exception_stay_errors(scenarios: Any) -> None:
    def client_raises(t: Trial) -> None:
        t.step("client")
        with t.driving("reset"):
            raise RuntimeError("the client refused")

    refused = scenarios("fake.echo", "refused", failing)
    client = scenarios("fake.other", "client", client_raises)
    outcomes = run([refused, client])
    assert outcomes[refused.id].status == "error at refused"
    assert outcomes[client.id].status == "error at client"


def test_an_in_process_call_that_stops_answering_times_out(
    scenarios: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(transport, "REPLY_SECONDS", 0.5)
    outcomes = run([scenarios("fake.echo", "hang", op("hang"))])
    assert outcomes["fake.echo/hang"].status == "timeout at hang"


def test_a_python_client_call_with_no_timeout_of_its_own_is_bounded(
    scenarios: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(transport, "REPLY_SECONDS", 0.5)

    def stuck(t: Trial) -> None:
        t.step("run")
        t.bounded("run", lambda: threading.Event().wait(3))

    outcomes = run([scenarios("fake.echo", "stuck", stuck)])
    assert outcomes["fake.echo/stuck"].status == "timeout at run"


class Stalling:
    """An env whose second step never returns until released."""

    def __init__(self) -> None:
        import rlmesh.spaces

        self.observation_space = rlmesh.spaces.Discrete(2)
        self.action_space = rlmesh.spaces.Discrete(2)
        self.release = threading.Event()
        self.steps = 0

    def reset(self, *, seed: int | None = None, options: Any = None) -> Any:
        return 0, {}

    def step(self, action: Any) -> Any:
        self.steps += 1
        if self.steps > 1:
            self.release.wait(30)
        return 0, 0.0, False, False, {}

    def close(self) -> None:
        self.release.set()


def test_a_served_env_that_stops_answering_mid_episode_times_out(
    scenarios: Any,
    answers: dict[str, Callable[[Mapping[str, Any]], Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rlmesh

    monkeypatch.setattr(transport, "REPLY_SECONDS", 2.0)
    servers: list[Any] = []
    stalling = Stalling()

    def serve(_: Mapping[str, Any]) -> dict[str, Any]:
        server = rlmesh.EnvServer(stalling, ":0/env")
        server.start()
        servers.append(server)
        return {"server": 1, "address": server.address}

    def shutdown(_: Mapping[str, Any]) -> dict[str, Any]:
        stalling.release.set()
        servers[0].shutdown()
        return {}

    answers.update({"env.serve": serve, "server.shutdown": shutdown})

    def episode(t: Trial) -> None:
        served = t.serve({})
        with t.client(served.address) as env:
            t.step("reset")
            with t.driving("reset"):
                env.reset(seed=1)
            t.step("step 1")
            with t.driving("step"):
                env.step(0)
            t.step("step 2")
            with t.driving("step"):
                env.step(0)

    outcomes = run([scenarios("fake.echo", "stall", episode)])
    assert outcomes["fake.echo/stall"].status == "timeout at step 2"


def test_a_blocking_program_that_cannot_serve_scores_unsupported(
    scenarios: Any, tmp_path: Path
) -> None:
    script = tmp_path / "blocking.py"
    script.write_text(FAKE_BLOCKING)

    def blocking(t: Trial) -> None:
        process = t.blocking({"script": {}, "address": ":0/env"})
        t.step("ready")
        process.address(t.current)

    entry = scenarios("fake.echo", "blocking", blocking)
    outcomes = run([entry], launch=Launch([sys.executable, str(script)], {}))
    failure = outcomes[entry.id].failure
    assert failure is not None
    assert (failure[1].kind, failure[1].step) == ("unsupported", "ready")
    assert "no blocking serve here" in failure[1].detail


def inspect_reply(**changes: Any) -> Callable[[Mapping[str, Any]], Any]:
    fields = {"kind": "discrete", "dtype": "int64", "shape": [], "details": {}}

    def answer(args: Mapping[str, Any]) -> dict[str, Any]:
        reply = {
            **fields,
            "contains": args["value"] == 0,
            "sample": 0,
            "rebuilt": dict(fields),
        }
        for key, value in changes.items():
            if key == "rebuilt":
                reply["rebuilt"] = {**fields, **value}
            else:
                reply[key] = value(args) if callable(value) else value
        return reply

    return answer


@pytest.mark.parametrize(
    ("changes", "detail"),
    [
        ({}, None),
        ({"rebuilt": {"dtype": "int32"}}, "rebuilt from its spec"),
        ({"contains": True}, "contains a value outside it"),
    ],
)
def test_space_inspect_compares_the_rebuilt_space_and_a_value_outside_it(
    scenarios: Any,
    answers: dict[str, Callable[[Mapping[str, Any]], Any]],
    changes: dict[str, Any],
    detail: str | None,
) -> None:
    answers["space.inspect"] = inspect_reply(**changes)
    space = {"discrete": {"n": 1, "start": 0}}
    entry = scenarios("fake.echo", "inspect", lambda t: values._inspect(t, space))
    outcome = run([entry])[entry.id]
    if detail is None:
        assert outcome.failure is None
    else:
        assert outcome.failure is not None
        assert outcome.failure[1].kind == "check"
        assert detail in outcome.failure[1].detail


def describe_params(published: Any) -> Callable[[Mapping[str, Any]], Any]:
    def answer(args: Mapping[str, Any]) -> dict[str, Any]:
        declared = args["factory"].get("params")
        return {
            "describe": {
                "params": published(declared)
                if declared
                else {"param_spec": None, "signature_tier": []}
            }
        }

    return answer


@pytest.mark.parametrize(
    ("published", "passes"),
    [
        (
            lambda declared: {
                "param_spec": {
                    "params": [
                        {"name": n, "required": True, **p} for n, p in declared.items()
                    ]
                },
                "signature_tier": [],
            },
            True,
        ),
        (
            lambda declared: {
                "param_spec": None,
                "signature_tier": [
                    {"name": n, "type": p["type"], "default": 1}
                    for n, p in declared.items()
                ],
            },
            False,
        ),
    ],
)
def test_params_published_checks_the_declared_choices(
    answers: dict[str, Callable[[Mapping[str, Any]], Any]],
    published: Callable[[Any], Any],
    passes: bool,
) -> None:
    answers["factory.describe"] = describe_params(published)
    entry = SCENARIOS["env.factory.params/params_published"]
    outcome = run([entry])[entry.id]
    assert outcome.status == ("pass" if passes else "check at declared")


def test_the_fix_command_keeps_scenarios_that_did_not_run_and_skips_the_reference(
    scenarios: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    outcomes = run([scenarios("fake.echo", "refused", failing)])
    (tmp_path / "bindings").mkdir()
    kept = {"scenario": "fake.other/missing", "step": "s", "kind": "check"}
    cli._fix(
        tmp_path,
        "fake",
        file(expected=[kept]),
        outcomes,
        ["fake.echo/refused", "fake.other/missing"],
    )
    written = json.loads((tmp_path / "bindings" / "fake.expected.json").read_text())
    assert kept in written
    cli._fix(tmp_path, "python", file(), outcomes, ["fake.echo/refused"])
    assert not (tmp_path / "bindings" / "python.expected.json").exists()
    assert "did not run fake.other/missing" in capsys.readouterr().out


def test_a_binding_error_on_exit_is_scored_not_raised(
    scenarios: Any, fake_process: Launch
) -> None:
    launch = Launch(fake_process.command, {"FAKE_EXIT_ERROR": "1"})
    outcomes = run([scenarios("fake.echo", "echo", echo)], launch=launch)
    assert outcomes["fake.echo/echo"].status == "error at exit"


def test_a_program_that_dies_before_connecting_is_a_crash_with_its_log(
    scenarios: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(transport, "CONNECT_SECONDS", 10.0)
    launch = Launch(
        [sys.executable, "-c", "import sys; sys.exit('no such flag --connect')"], {}
    )
    outcomes = run([scenarios("fake.echo", "echo", echo)], launch=launch)
    failure = outcomes["fake.echo/echo"].failure
    assert failure is not None and failure[1].kind == "crash"
    assert "no such flag" in failure[1].detail


def test_the_built_executable_comes_from_the_cargo_messages() -> None:
    messages = [
        {"reason": "compiler-artifact", "executable": None},
        {"reason": "compiler-artifact", "executable": "/t/debug/examples/program"},
        {"reason": "build-finished", "success": True},
    ]
    output = "\n".join(json.dumps(m) for m in messages)
    assert built_executable(output) == "/t/debug/examples/program"
    with pytest.raises(RuntimeError, match="no executable"):
        built_executable("")


def test_the_conformance_suite_covers_every_program_input() -> None:
    registry = load()
    suite = registry.get("suites.conformance")
    for name, program in registry.get("conformance.programs").items():
        assert set(program.get("crates", ())) <= set(suite.get("crates", ())), name
        assert set(program.get("inputs", ())) <= set(suite["inputs"]), name


def test_the_conformance_task_waits_for_the_rust_tests() -> None:
    tasks = tomllib.loads((Path(load().root) / "mise.toml").read_text())["tasks"]
    assert "test:rust" in tasks["conformance"].get("wait_for", [])
