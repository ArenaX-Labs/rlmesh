"""`mise run conformance`: run the scenarios per binding, judge them and print the table."""

from __future__ import annotations

import argparse
import json
import re
import secrets
import subprocess
import sys
from pathlib import Path
from typing import Any

import tomllib

from tools.registry import load

from .run import (
    ACCEPTABLE,
    FIXED_SEEDS,
    REFERENCE,
    BindingFile,
    Catalogue,
    Judgement,
    Outcome,
    Programs,
    Runner,
    judge,
    load_catalogue,
    results_document,
    scenario_hash,
    touched_errors,
)
from .scenario import SCENARIOS, Scenario


def main(argv: list[str] | None = None) -> int:
    """Run the conformance suite; return non-zero when a rule fails."""
    parser = argparse.ArgumentParser(
        prog="mise run conformance --", description=__doc__
    )
    parser.add_argument(
        "--binding", action="append", help="run only this binding (repeatable)"
    )
    parser.add_argument(
        "--scenario", action="append", help="run only this scenario id (repeatable)"
    )
    parser.add_argument(
        "--seed",
        action="append",
        type=int,
        help="run these seeds instead of the fixed set",
    )
    parser.add_argument(
        "--random", type=int, default=0, metavar="N", help="also run N random seeds"
    )
    parser.add_argument(
        "--trace", action="store_true", help="print every request and reply"
    )
    parser.add_argument(
        "--verbose", action="store_true", help="print each trial's outcome"
    )
    parser.add_argument(
        "--fix",
        nargs="+",
        metavar="SCENARIO",
        help="rewrite the expected failures of these scenarios",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="write each binding's results file (a full run only: no --scenario, --seed or --random)",
    )
    options = parser.parse_args(argv)
    if options.write and (options.scenario or options.seed or options.random):
        parser.error("--write needs the full run: drop --scenario, --seed and --random")

    registry = load()
    root = Path(registry.root)
    folder = registry.path("conformance.path")
    catalogue = load_catalogue(folder)
    errors = _catalogue_errors(catalogue)

    def say(text: str) -> None:
        print(text, flush=True)

    programs = Programs(registry, say if options.trace else lambda _: None)
    runner = Runner(
        programs,
        programs._trace,
        say if options.verbose or options.trace else lambda _: None,
    )
    bindings = options.binding or programs.names
    if REFERENCE in bindings:
        bindings = [REFERENCE, *[b for b in bindings if b != REFERENCE]]
    files = {b: BindingFile.load(folder, b) for b in bindings}
    for name, file in files.items():
        runner.quirks[name] = {
            (q["scenario"], q["step"], q["field"]): {**q, "used": False}
            for q in file.quirks
        }

    fixed = options.seed is None and options.random == 0
    seeds = list(options.seed or FIXED_SEEDS)
    extra = [secrets.randbits(62) for _ in range(options.random)]
    if extra:
        say(f"random seeds: {', '.join(map(str, extra))}")
    full = fixed and not options.scenario
    selected = _selected(options.scenario)

    judgements: list[Judgement] = []
    for binding in bindings:
        file = files[binding]
        entries = [s for s in selected if s.scope in file.scopes]
        outcomes = runner.run(binding, entries, [*seeds, *extra])
        quirks = runner.quirks[binding].values()
        label = registry.release_label(binding)
        judgement = judge(
            binding,
            label,
            catalogue,
            file,
            outcomes,
            quirks if full else [],
            _in_ci(root),
        )
        if not full:
            judgement.errors = [e for e in judgement.errors if e.startswith("FAIL")]
        judgements.append(judgement)
        if options.fix:
            _fix(folder, binding, file, outcomes, options.fix)
        if options.write:
            document = results_document(
                binding,
                outcomes,
                programs.inputs_hash(binding, registry),
                scenario_hash(),
            )
            path = folder / "results" / f"{binding}.json"
            path.parent.mkdir(exist_ok=True)
            path.write_text(_json(document))

    if full and REFERENCE in bindings:
        metadata = json.loads(
            (
                root
                / "tools/rlmesh_api_surface/src/rlmesh_api_surface/api_metadata.json"
            ).read_text()
        )
        surface = json.loads((root / "python/surface/api_surface.json").read_text())
        errors += touched_errors(
            catalogue, surface, metadata, runner.touched, files[REFERENCE].scopes
        )
    for judgement in judgements:
        errors += judgement.errors
    if full:
        errors += _floor(folder, judgements)
        _changes(root, folder, bindings)
    _table(catalogue, judgements, folder, programs, registry, [*seeds, *extra])
    if errors:
        say("")
        for error in errors:
            say(error)
        say(f"\nconformance: {len(errors)} problem(s)")
        return 1
    return 0


def _json(value: Any) -> str:
    """JSON as the repo's formatter writes it: two-space indent, a list of scalars on one line."""
    text = json.dumps(value, indent=2, sort_keys=True)
    return (
        re.sub(
            r"\[\n\s*([^\[\]{}]*?)\n\s*\]",
            lambda m: "[" + re.sub(r",\n\s*", ", ", m.group(1)) + "]",
            text,
        )
        + "\n"
    )


def _in_ci(root: Path) -> bool:
    """Whether the `ci` task reaches the `conformance` task through its depends and `mise run` lines."""
    tasks = tomllib.loads((root / "mise.toml").read_text()).get("tasks", {})
    seen: set[str] = set()
    queue = ["ci"]
    while queue:
        name = queue.pop()
        if name in seen or name not in tasks:
            continue
        seen.add(name)
        raw = tasks[name]
        runs = raw.get("run", [])
        lines = [runs] if isinstance(runs, str) else list(runs)
        queue += [d.split()[0] for d in raw.get("depends", [])]
        queue += [
            line.split()[2]
            for line in lines
            if line.startswith("mise run ") and len(line.split()) > 2
        ]
    return "conformance" in seen


def _selected(ids: list[str] | None) -> list[Scenario]:
    if not ids:
        return sorted(SCENARIOS.values(), key=lambda s: s.id)
    unknown = [i for i in ids if i not in SCENARIOS]
    if unknown:
        raise SystemExit(
            f"unknown scenario(s): {', '.join(unknown)}; known: {', '.join(sorted(SCENARIOS))}"
        )
    return [SCENARIOS[i] for i in ids]


def _catalogue_errors(catalogue: Catalogue) -> list[str]:
    errors = []
    for cid, raw in catalogue.capabilities.items():
        if raw["group"] not in catalogue.groups:
            errors.append(
                f"catalogue: {cid} names group {raw['group']!r}, which no area defines"
            )
        errors += [
            f"catalogue: {cid} names scope {s!r}, which scopes.toml lacks"
            for s in raw["scopes"]
            if s not in catalogue.scopes
        ]
    for entry in SCENARIOS.values():
        if entry.capability not in catalogue.capabilities:
            errors.append(
                f"scenario {entry.id} names capability {entry.capability!r}, which the catalogue lacks"
            )
        elif entry.scope not in catalogue.capabilities[entry.capability]["scopes"]:
            errors.append(
                f"scenario {entry.id} runs in scope {entry.scope!r}, which its capability does not list"
            )
    return errors


def _fix(
    folder: Path,
    binding: str,
    file: BindingFile,
    outcomes: dict[str, Outcome],
    scenarios: list[str],
) -> None:
    if binding == REFERENCE:
        print(f"fix: {binding} is the reference; it never has expected failures")
        return
    for sid in scenarios:
        if sid not in outcomes:
            print(f"fix: {binding} did not run {sid}; its entries stay as they are")
    ran = [sid for sid in scenarios if sid in outcomes]
    kept = [e for e in file.expected if e["scenario"] not in ran]
    for sid in ran:
        outcome = outcomes[sid]
        if not outcome.failures:
            continue
        shared = outcome.acceptable
        if shared is None:
            found = ", ".join(
                sorted({f"{f.kind} at {f.step}" for _, f in outcome.failures})
            )
            accepted = ", ".join(sorted(ACCEPTABLE))
            print(
                f"fix: {binding} {sid} fails with {found}, which can never be accepted: "
                f"every failing seed must fail at the same step with one of {accepted}"
            )
            continue
        kept.append({"scenario": sid, "step": shared.step, "kind": shared.kind})
    kept.sort(key=lambda e: (e["scenario"], e["step"], e["kind"]))
    path = folder / "bindings" / f"{binding}.expected.json"
    path.write_text(_json(kept))
    print(
        f"fix: wrote {path.relative_to(folder.parent)} ({len(kept)} expected failure(s))"
    )


def _floor(folder: Path, judgements: list[Judgement]) -> list[str]:
    path = folder / "floor.toml"
    floor = tomllib.loads(path.read_text()).get("proven", {}) if path.exists() else {}
    errors = []
    for judgement in judgements:
        proven = sum(1 for s in judgement.states.values() if s == "proven")
        minimum = int(floor.get(judgement.binding, 0))
        if proven < minimum:
            errors.append(
                f"{judgement.binding}: {proven} capabilities proven, below its floor of {minimum}; "
                f"restore them, or lower `{judgement.binding} = {minimum}` in conformance/floor.toml on purpose"
            )
        elif proven > minimum:
            print(
                f"{judgement.binding}: {proven} proven, above its floor of {minimum}; raise it in conformance/floor.toml"
            )
    return errors


def _committed(root: Path, path: Path) -> str | None:
    shown = subprocess.run(
        ["git", "show", f"HEAD:{path.relative_to(root).as_posix()}"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    return shown.stdout if shown.returncode == 0 else None


def _changes(root: Path, folder: Path, bindings: list[str]) -> None:
    lines: list[str] = []
    for binding in bindings:
        hand = folder / "bindings" / f"{binding}.toml"
        machine = folder / "bindings" / f"{binding}.expected.json"
        before = tomllib.loads(_committed(root, hand) or "")
        after = tomllib.loads(hand.read_text())
        for key, what in (
            ("scopes", "scope"),
            ("not_applicable", "not applicable"),
            ("quirk", "quirk"),
        ):
            old = {json.dumps(v, sort_keys=True) for v in before.get(key, [])}
            new = {json.dumps(v, sort_keys=True) for v in after.get(key, [])}
            lines += [f"  {binding} {what} added: {v}" for v in sorted(new - old)]
            lines += [f"  {binding} {what} removed: {v}" for v in sorted(old - new)]
        old_expected = {
            json.dumps(v, sort_keys=True)
            for v in json.loads(_committed(root, machine) or "[]")
        }
        new_expected = (
            {json.dumps(v, sort_keys=True) for v in json.loads(machine.read_text())}
            if machine.exists()
            else set()
        )
        lines += [
            f"  {binding} expected failure added: {v}"
            for v in sorted(new_expected - old_expected)
        ]
        lines += [
            f"  {binding} expected failure removed: {v}"
            for v in sorted(old_expected - new_expected)
        ]
    floor = folder / "floor.toml"
    old_floor = tomllib.loads(_committed(root, floor) or "").get("proven", {})
    new_floor = (
        tomllib.loads(floor.read_text()).get("proven", {}) if floor.exists() else {}
    )
    lines += [
        f"  floor {b}: {old_floor.get(b)} -> {new_floor.get(b)}"
        for b in sorted(set(old_floor) | set(new_floor))
        if old_floor.get(b) != new_floor.get(b)
    ]
    if lines:
        print("changed since HEAD:")
        print("\n".join(lines))


def _table(
    catalogue: Catalogue,
    judgements: list[Judgement],
    folder: Path,
    programs: Programs,
    registry: Any,
    seeds: list[int],
) -> None:
    print(
        f"\nconformance · seeds {', '.join(map(str, seeds))} · catalogue {len(catalogue.capabilities)} capabilities"
    )
    header = f"{'binding':<10}{'label':<14}{'proven':>7}{'in scope':>10}{'catalogue':>11}{'scenarios':>12}  results"
    print(header)
    for j in judgements:
        proven = sum(1 for s in j.states.values() if s == "proven")
        passing = sum(1 for o in j.outcomes.values() if o.failure is None)
        print(
            f"{j.binding:<10}{j.label:<14}{proven:>7}{len(j.in_scope):>10}{len(catalogue.capabilities):>11}"
            f"{f'{passing}/{len(j.outcomes)}':>12}  {_freshness(folder, j.binding, programs, registry)}"
        )
    print(f"\n{'group':<34}" + "".join(f"{j.binding:>12}" for j in judgements))
    for group in sorted(catalogue.groups):
        members = [
            c for c, cap in catalogue.capabilities.items() if cap["group"] == group
        ]
        cells = []
        for j in judgements:
            scoped = [
                c for c in members if c in j.states and j.states[c] != "not applicable"
            ]
            proven = sum(1 for c in scoped if j.states[c] == "proven")
            cells.append(f"{proven}/{len(scoped)}" if scoped else "n/a")
        print(f"{group:<34}" + "".join(f"{c:>12}" for c in cells))
    shown = {s for j in judgements for s in j.states.values()} - {"proven"}
    if shown:
        print("\nnot proven:")
        for j in judgements:
            for c, s in sorted(j.states.items()):
                if s != "proven":
                    print(f"  {j.binding} {c}: {s}")


def _freshness(folder: Path, binding: str, programs: Programs, registry: Any) -> str:
    path = folder / "results" / f"{binding}.json"
    if not path.exists():
        return "missing"
    document = json.loads(path.read_text())
    current = (programs.inputs_hash(binding, registry), scenario_hash())
    return (
        "fresh"
        if (document.get("inputs"), document.get("scenarios")) == current
        else "stale"
    )


if __name__ == "__main__":
    sys.exit(main())
