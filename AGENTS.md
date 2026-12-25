# RLMesh agent context (open-source framework)

RLMesh connects models to environments for evaluation. This repo is the OSS
framework: Rust crates in `crates/` (`rlmesh`, the runtime and public Rust API;
the v2 session `rlmesh-session` and its sans-IO core `rlmesh-protocol`;
adapters, spaces, CLI and C API; `rlmesh-managed`, the managed platform client;
and `rlmesh-doctor`, the checks behind `rlmesh doctor`) and one directory per
language binding: `python/` (a maturin build whose extension crate is
`python/native`), `javascript/`, `csharp/` and `cpp/`. The Python package is
the supported surface. The managed platform consumes this repo as pinned
releases; keep its contracts here.

`registry.toml` and `Cargo.toml`'s `[workspace]` are the only lists of crates,
bindings and paths; scripts and tasks read them through `tools/registry.py`.
Never hard-code a crate name or a path in a script, a task or CI: add it to
`registry.toml` and read it from there. `docs/layout.md` has the layout, the
registry tables and the steps to add a language.

## Workflow

`mise run setup | check | test | build`; `mise tasks` lists the rest. Prefer
repo tasks over ad hoc commands.

1. Iterate with `mise run test:affected`. It diffs against your own work
   (`--base`, else `RLMESH_AFFECTED_BASE`, else the branch's upstream, else
   `origin/main`, plus uncommitted files) and runs nextest for changed crates
   and their dependents (a change only to a crate's tests runs that crate
   alone), the changed Python test files or the whole Python suite, and the
   `[suites.*]` a path belongs to. It names every other affected binding and
   suite and its task. `-- --dry-run` shows the base, why each crate was
   chosen and the Python selection. `mise run test:mutants` mutates the
   Rust lines changed since the same base and fails when no test notices a
   mutant (`docs/testing.md`). For one test, run
   `cargo nextest run -p <crate> -E 'test(<name>)'` or
   `uv run pytest <file>::<test>`.
2. Before handing off, run `mise run check` and `mise run test`, which
   includes `mise run conformance` (a failing scenario prints the command that
   replays it). `mise run ci` is the whole pull request gate (it adds a wheel
   build, the installed-wheel system tests and the previous-release test,
   which installs the last release from PyPI); CI runs it on the pull
   request, so run it or a release wheel build locally only when asked.

The editable Python install loads the in-tree extension; after Rust changes or
a commit, `mise run setup:python` refreshes it (`test` and `test:affected` do
this themselves).

## Rules

- The realtime session protocol `crates/rlmesh-protocol/proto/` is the
  only governed wire contract (`[protocols."rlmesh-realtime-v1"]` in
  `registry.toml`). 0.2.0 freezes the pair channel's half, `pair.proto`; the
  robot session's, `session.proto`, stays provisional. buf lints both; byte
  goldens (`crates/rlmesh-protocol/tests/vectors/wire`) guard encodings;
  `check:policy` enforces a frozen one, which takes additive changes only
  (`docs/release.md`, "Change a frozen protocol").
- Never hand-edit generated files: regenerate native stubs with
  `mise run generate:python`, and update the Python API surface snapshot
  (`python/surface/`) with the change it records.
- Conventional commit titles; squash-merged PR titles become the commit. The
  changelog is hand-written (`mise run changelog:draft` only drafts bullets).
- Unreleased work may be fenced if CI builds and tests it; nothing half-built ships.
- A Rust file's unit tests are one `#[cfg(test)]` module named `tests`: inline
  under 200 lines, otherwise in a sibling file (`join.rs` and `join/tests.rs`).
  Integration tests go in the crate's `tests/`.

## Comments

Write almost none. Don't narrate history (incidents, dates, names, PR or
issue numbers, design-doc ids, "previously" or "no longer"), restate the code,
describe test cases, or leave commented-out code. Keep a one-line, timeless
comment only for what the code can't show: an invariant, an ordering, locking
or concurrency constraint, a security rule, or a surprising external fact.

Public docs are the product, so keep them concise rather than absent:
rustdoc on public items (several crates deny `missing_docs`), PyO3 `///`
(Python `__doc__` and the stubs), public Python docstrings, clap help text, C
header, C# and JSDoc API docs, and proto comments. Keep their usage sections
(Errors, Panics, Safety, arguments) and doctests. Tool directives, `TODO:`
lines and license headers stay.

Maintainer docs: `docs/layout.md`, `docs/local-dev.md`, `docs/testing.md`,
`CONTRIBUTING.md`, `crates/rlmesh-capi/DESIGN.md`, and each binding's
`MAINTAINING.md`.
