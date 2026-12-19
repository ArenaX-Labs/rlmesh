"""Run scenarios per binding, apply the binding files, and judge the results."""

from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tomllib

from . import scenarios as _scenarios  # noqa: F401
from .program import Failure, Launch, Session
from .scenario import SCENARIOS, Scenario, Trial

REFERENCE = "python"
FIXED_SEEDS = (1, 7, 2026)
#: The failure kinds a binding's expected failures may list; every other kind is fatal.
ACCEPTABLE = frozenset({"check", "differs", "unsupported", "error"})
STATES = ("proven", "partly", "unproven", "no scenario", "not applicable")


@dataclass(frozen=True)
class Catalogue:
    """Capabilities, groups and scopes from `conformance/*.toml`."""

    capabilities: dict[str, dict[str, Any]]
    groups: dict[str, dict[str, str]]
    scopes: dict[str, str]
    core_owned: list[dict[str, str]]


def load_catalogue(root: Path) -> Catalogue:
    """Read every catalogue file under the conformance folder."""
    capabilities: dict[str, dict[str, Any]] = {}
    groups: dict[str, dict[str, str]] = {}
    scopes: dict[str, str] = {}
    core_owned: list[dict[str, str]] = []
    for path in sorted(root.glob("*.toml")):
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        area = str(data.get("area", path.stem))
        for name, raw in data.get("scope", {}).items():
            scopes[name] = raw["title"]
        for name, raw in data.get("group", {}).items():
            groups[f"{area}.{name}"] = {"title": raw["title"], "area": area}
        for cid, raw in data.get("capability", {}).items():
            capabilities[cid] = {**raw, "group": f"{area}.{raw['group']}", "area": area}
        core_owned += data.get("core_owned", [])
    return Catalogue(capabilities, groups, scopes, core_owned)


@dataclass
class BindingFile:
    """A binding's hand-written file and its machine-written expected failures."""

    name: str
    scopes: list[str]
    quirks: list[dict[str, Any]]
    not_applicable: list[dict[str, str]]
    expected: list[dict[str, str]]

    @classmethod
    def load(cls, root: Path, name: str) -> BindingFile:
        data = tomllib.loads(
            (root / "bindings" / f"{name}.toml").read_text(encoding="utf-8")
        )
        expected_path = root / "bindings" / f"{name}.expected.json"
        expected = (
            json.loads(expected_path.read_text()) if expected_path.exists() else []
        )
        return cls(
            name,
            list(data.get("scopes", [])),
            list(data.get("quirk", [])),
            list(data.get("not_applicable", [])),
            list(expected),
        )


@dataclass
class Outcome:
    """One scenario for one binding over every seed it ran."""

    scenario: Scenario
    seeds: dict[int, Failure | None] = field(default_factory=dict)

    @property
    def failures(self) -> list[tuple[int, Failure]]:
        """Every failing seed and its failure, in run order."""
        return [(s, f) for s, f in self.seeds.items() if f is not None]

    @property
    def failure(self) -> tuple[int, Failure] | None:
        """The first failing seed, if any."""
        found = self.failures
        return found[0] if found else None

    @property
    def acceptable(self) -> Failure | None:
        """The failure every failing seed shares, when there is one and its kind may be listed."""
        found = self.failures
        if not found:
            return None
        first = found[0][1]
        if first.kind not in ACCEPTABLE or any(
            (f.step, f.kind) != (first.step, first.kind) for _, f in found
        ):
            return None
        return first

    @property
    def status(self) -> str:
        seen = dict.fromkeys(f"{f.kind} at {f.step}" for _, f in self.failures)
        return "; ".join(seen) or "pass"


@dataclass
class Judgement:
    """Everything the run decided about one binding."""

    binding: str
    label: str
    outcomes: dict[str, Outcome]
    states: dict[str, str]
    in_scope: list[str]
    errors: list[str]
    accepted: list[str]


class Programs:
    """The way to reach each binding's program."""

    def __init__(self, registry: Any, trace: Callable[[str], None]) -> None:
        self._table = registry.get("conformance.programs")
        self._root = Path(registry.root)
        self._trace = trace
        self._built: dict[str, str] = {}

    @property
    def names(self) -> list[str]:
        return list(self._table)

    def launch(self, binding: str) -> Launch | None:
        raw = self._table[binding]
        if "build" in raw:
            if binding not in self._built:
                raise RuntimeError(f"{binding}'s program is not built yet")
            command = [self._built[binding]]
        elif "command" in raw:
            command = [
                sys.executable
                if part == "python"
                else str(self._root / part)
                if "/" in part
                else part
                for part in raw["command"]
            ]
        else:
            return None
        return Launch(command, {"PYTHONPATH": str(self._root)})

    def build(self, binding: str) -> None:
        raw = self._table[binding]
        if binding in self._built or "build" not in raw:
            return
        self._trace(f"build {binding}: {' '.join(raw['build'])}")
        output = subprocess.run(
            raw["build"], cwd=self._root, check=True, stdout=subprocess.PIPE, text=True
        ).stdout
        self._built[binding] = built_executable(output)

    def dispatcher(self, binding: str) -> Callable[[], Any] | None:
        target = self._table[binding].get("in_process")
        if target is None:
            return None
        module, name = target.split(":")
        return getattr(importlib.import_module(module), name)

    def inputs_hash(self, binding: str, registry: Any) -> str:
        raw = self._table[binding]
        crates = set(raw.get("crates", ()))
        queue = list(crates)
        while queue:
            for dep in registry.crates[queue.pop()].deps:
                if dep in registry.crates and dep not in crates:
                    crates.add(dep)
                    queue.append(dep)
        paths = [registry.crates[c].dir.as_posix() for c in sorted(crates)]
        paths += [*raw.get("inputs", ()), registry.get("conformance.path")]
        return _tree_hash(self._root, paths)


def built_executable(output: str) -> str:
    """The executable a cargo build reports last in its JSON messages."""
    found = None
    for line in output.splitlines():
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(message, dict)
            and message.get("reason") == "compiler-artifact"
            and message.get("executable")
        ):
            found = str(message["executable"])
    if found is None:
        raise RuntimeError(
            "the build reported no executable; its command must pass --message-format=json"
        )
    return found


def _tree_hash(root: Path, paths: Iterable[str]) -> str:
    listed = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard", "-z", "--", *paths],
        cwd=root,
        capture_output=True,
        check=True,
    ).stdout.split(b"\0")
    digest = hashlib.sha256()
    for name in sorted(n for n in listed if n):
        path = root / name.decode()
        if path.name.endswith(".json") and path.parent.name == "results":
            continue
        if path.is_file():
            digest.update(name + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()[:16]


def scenario_hash() -> str:
    """A hash of the scenario list: ids, kinds and capabilities."""
    text = "\n".join(
        f"{s.id} {s.kind} {s.scope}"
        for s in sorted(SCENARIOS.values(), key=lambda s: s.id)
    )
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class Runner:
    """Runs trials and keeps Python's outcomes as the reference."""

    def __init__(
        self,
        programs: Programs,
        trace: Callable[[str], None],
        verbose: Callable[[str], None],
    ) -> None:
        self.programs = programs
        self.trace = trace
        self.verbose = verbose
        self.reference: dict[tuple[str, int], list[tuple[str, str, Any]] | Failure] = {}
        self.touched: set[str] = set()
        self.quirks: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {}

    def trial(
        self, binding: str, entry: Scenario, seed: int
    ) -> tuple[Failure | None, list[tuple[str, str, Any]]]:
        """Run one scenario once; return its failure, if any, and its recorded outcome."""
        dispatcher = self.programs.dispatcher(binding)
        launch = self.programs.launch(binding)
        program = dispatcher() if dispatcher and entry.process == "session" else None
        session = Session(
            None if program else launch, program.handle if program else None, self.trace
        )
        trial = Trial(binding, entry, seed, session, launch, self.trace)
        failure: Failure | None = None
        try:
            entry.run(trial)
        except Failure as caught:
            failure = caught
        except Exception as error:
            failure = Failure(
                "driver",
                trial.current,
                f"the driver raised {type(error).__name__}: {error}",
            )
        finally:
            trial.finish()
            try:
                session.close()
            except Failure as caught:
                failure = failure or caught
            finally:
                session.kill()
        if program is not None:
            self.touched |= program.touched
        self.touched |= trial.touched
        if failure is None and binding != REFERENCE:
            failure = self._compare(binding, entry, seed, trial.outcome)
        return failure, trial.outcome

    def _compare(
        self,
        binding: str,
        entry: Scenario,
        seed: int,
        outcome: list[tuple[str, str, Any]],
    ) -> Failure | None:
        reference = self.reference.get((entry.id, seed))
        if reference is None:
            failure, recorded = self.trial(REFERENCE, entry, seed)
            reference = failure if failure is not None else recorded
            self.reference[(entry.id, seed)] = reference
        if isinstance(reference, Failure):
            return Failure(
                "reference", reference.step, f"Python fails this scenario: {reference}"
            )
        quirks = self.quirks.get(binding, {})
        theirs = {(step, what): value for step, what, value in outcome}
        for step, what, value in reference:
            got = theirs.get((step, what), "<missing>")
            quirk = quirks.get((entry.id, step, what))
            if quirk is not None and got != value and got == json.loads(quirk["value"]):
                quirk["used"] = True
                continue
            if got != value:
                return Failure(
                    "differs",
                    step,
                    f"{what}: Python gives {json.dumps(value)}, {binding} gives {json.dumps(got)}",
                )
        return None

    def run(
        self, binding: str, entries: list[Scenario], seeds: Iterable[int]
    ) -> dict[str, Outcome]:
        """Run every scenario over every seed for one binding."""
        self.programs.build(binding)
        results: dict[str, Outcome] = {}
        for entry in entries:
            outcome = Outcome(entry)
            for seed in seeds:
                failure, recorded = self.trial(binding, entry, seed)
                if binding == REFERENCE:
                    self.reference[(entry.id, seed)] = (
                        failure if failure is not None else recorded
                    )
                outcome.seeds[seed] = failure
                self.verbose(
                    f"{binding} {entry.id} seed={seed}: {'pass' if failure is None else failure}"
                )
            results[entry.id] = outcome
        return results


def judge(
    binding: str,
    label: str,
    catalogue: Catalogue,
    file: BindingFile,
    outcomes: Mapping[str, Outcome],
    used_quirks: Iterable[dict[str, Any]],
    in_ci: bool,
) -> Judgement:
    """Apply the binding file to a run and compute each capability's state."""
    errors: list[str] = []
    accepted: list[str] = []
    for scope in file.scopes:
        if scope not in catalogue.scopes:
            errors.append(
                f"{binding}: scope {scope!r} is not in conformance/scopes.toml"
            )
    in_scope = sorted(
        c
        for c, raw in catalogue.capabilities.items()
        if set(raw["scopes"]) & set(file.scopes)
    )
    not_applicable = {entry["capability"]: entry for entry in file.not_applicable}
    for capability, entry in not_applicable.items():
        if not entry.get("reason"):
            errors.append(f"{binding}: not-applicable {capability} has no reason")
        if capability not in in_scope:
            errors.append(
                f"{binding}: not-applicable {capability} is not in the binding's scope; remove it"
            )
        else:
            mine = [o for o in outcomes.values() if o.scenario.capability == capability]
            if mine and all(o.failure is None for o in mine):
                errors.append(
                    f"{binding}: not-applicable {capability} passes every scenario; remove the entry"
                )
    expected = {(e["scenario"], e["step"], e["kind"]): e for e in file.expected}
    used: set[tuple[str, str, str]] = set()
    for sid, outcome in sorted(outcomes.items()):
        if not outcome.failures or outcome.scenario.capability in not_applicable:
            continue
        shared = outcome.acceptable
        if shared is not None and binding != REFERENCE:
            key = (sid, shared.step, shared.kind)
            if key in expected:
                used.add(key)
                accepted.append(f"{sid} ({shared.kind} at {shared.step})")
                continue
        for seed, failure in outcome.failures:
            replay = f"mise run conformance -- --binding {binding} --scenario {sid} --seed {seed} --trace"
            errors.append(
                f"FAIL {binding} {sid} seed={seed} {failure.kind} at {failure.step}: {failure.detail}\n    replay: {replay}"
            )
    for key in sorted(set(expected) - used):
        errors.append(
            f"{binding}: expected failure {key[0]} ({key[2]} at {key[1]}) did not happen; run the fix command for it"
        )
    for quirk in file.quirks:
        if not quirk.get("reason"):
            errors.append(
                f"{binding}: quirk {quirk.get('scenario')} {quirk.get('field')} has no reason"
            )
    for quirk in used_quirks:
        if not quirk.get("used"):
            errors.append(
                f"{binding}: quirk {quirk['scenario']} / {quirk['step']} / {quirk['field']} matched nothing; remove it"
            )
    states = {c: _state(c, outcomes, not_applicable, used) for c in in_scope}
    errors += _label_errors(binding, label, states, in_ci)
    return Judgement(binding, label, dict(outcomes), states, in_scope, errors, accepted)


def _state(
    capability: str,
    outcomes: Mapping[str, Outcome],
    not_applicable: Mapping[str, Any],
    used: set[tuple[str, str, str]],
) -> str:
    if capability in not_applicable:
        return "not applicable"
    mine = [o for o in outcomes.values() if o.scenario.capability == capability]
    if not mine:
        return "no scenario"
    if all(o.failure is None for o in mine):
        return "proven"
    listed = {key[0] for key in used}
    if all(o.failure is None or o.scenario.id in listed for o in mine):
        return "partly"
    return "unproven"


def _label_errors(
    binding: str, label: str, states: Mapping[str, str], in_ci: bool
) -> list[str]:
    counted = {c: s for c, s in states.items() if s != "not applicable"}
    proven = [c for c, s in counted.items() if s == "proven"]
    if label == "stable":
        short = [c for c, s in counted.items() if s != "proven"]
        problems = [f"{c} is {counted[c]}" for c in short] + (
            [] if in_ci else ["its run is not in CI"]
        )
    elif label == "preview":
        problems = [
            f"{c} is {s}" for c, s in counted.items() if s not in ("proven", "partly")
        ]
    elif label == "experimental":
        problems = [] if proven else ["no capability is proven"]
    else:
        problems = []
    return [
        f"{binding}: release label {label!r} claims more than the results support: {p}"
        for p in problems
    ]


def results_document(
    binding: str, outcomes: Mapping[str, Outcome], inputs: str, scenarios: str
) -> dict[str, Any]:
    """The committed results file: outcomes only, sorted."""
    return {
        "binding": binding,
        "inputs": inputs,
        "scenarios": scenarios,
        "seeds": list(FIXED_SEEDS),
        "outcomes": {sid: outcomes[sid].status for sid in sorted(outcomes)},
    }


def _resolve(path: str) -> Any:
    parts = path.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            value: Any = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        try:
            for part in parts[cut:]:
                value = (
                    value.__dict__[part]
                    if isinstance(value, type) and part in value.__dict__
                    else getattr(value, part)
                )
        except AttributeError:
            return None
        return value
    return None


def _identity(value: Any) -> int | None:
    return (
        None
        if value is None or isinstance(value, (str, int, float, bool, tuple))
        else id(value)
    )


def touched_errors(
    catalogue: Catalogue,
    surface: Mapping[str, Any],
    metadata: Mapping[str, Any],
    touched: set[str],
    scopes: list[str],
) -> list[str]:
    """Stable symbols tagged with an in-scope capability that no Python scenario used."""
    in_scope = {
        c
        for c, raw in catalogue.capabilities.items()
        if set(raw["scopes"]) & set(scopes)
    }
    touched = touched | {
        f"#{i}" for i in (_identity(_resolve(p)) for p in touched) if i is not None
    }
    exports = metadata.get("exports", {})
    errors: list[str] = []
    for module, section in surface.items():
        for export, obj in section.get("objects", {}).items():
            path = f"{module}.{export}"
            meta = exports.get(path, {})
            if obj.get("stability") == "Stable":
                errors += _untouched(
                    path, obj.get("capability", []), meta, in_scope, touched
                )
            for member, info in obj.get("members", {}).items():
                stability = info.get("stability") or obj.get("stability")
                if stability != "Stable":
                    continue
                capability = info.get("capability", obj.get("capability", []))
                errors += _untouched(
                    f"{path}.{member}",
                    capability,
                    meta.get("members", {}).get(member, {}),
                    in_scope,
                    touched,
                )
    return errors


def _untouched(
    path: str,
    capability: list[str],
    meta: Mapping[str, Any],
    in_scope: set[str],
    touched: set[str],
) -> list[str]:
    if (
        not set(capability) & in_scope
        or path in touched
        or meta.get("conformance_exempt")
    ):
        return []
    if f"#{_identity(_resolve(path))}" in touched:
        return []
    if any(t.startswith(path + ".") for t in touched):
        return []
    return [
        f"{path} is tagged {', '.join(capability)} but no scenario touched it: cover it in a scenario, "
        f'or give it "conformance_exempt": "<reason>" in tools/rlmesh_api_surface/src/rlmesh_api_surface/api_metadata.json'
    ]
