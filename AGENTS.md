# RLMesh agent context (open-source framework)

RLMesh connects models to environments for evaluation. This repo is the OSS
framework: Rust crates in `crates/` (the `rlmesh` facade, the v2 session
`rlmesh-session` and its sans-IO core `rlmesh-protocol`,
adapters, spaces, CLI, C API, and the internal driver data/editions crate `rlmesh-proto`) and one directory per
language binding: `python/` (a maturin build whose extension crate is
`python/native`), `javascript/`, `csharp/` and `cpp/`. The Python package is
the supported surface. The managed platform consumes this repo as pinned
releases; keep its contracts here.

`rlmesh.toml` and `Cargo.toml`'s `[workspace]` are the only lists of crates,
bindings and paths; scripts and tasks read them through `tools/registry.py`.
Never hard-code a crate name or a path in a script, a task or CI: add it to
`rlmesh.toml` and read it from there. `docs/layout.md` has the layout, the
registry tables and the steps to add a language.

## Workflow

`mise run setup | check | test | build`; `mise tasks` lists the rest. Prefer
repo tasks over ad hoc commands.

The host has limited CPU and memory and is shared with other worktrees:

1. Iterate with `mise run test:affected`: Rust tests (nextest) for crates
   changed since `origin/main` and their dependents, plus Python tests when
   they can be affected. It names every other affected binding and the task
   that tests it. `-- --dry-run` shows the selection.
2. Wrap any other heavy local command (cargo builds, full test runs, wheel
   builds) in `mise run dev:heavy -- <command>` so it queues behind other jobs
   instead of competing for memory.
3. Before handing off, run `mise run check`, then `mise run ci:remote`: the
   full CI job on Depot compute, with your uncommitted changes uploaded as a
   patch. Do not run `test:ci` or release wheel builds locally unless asked.
   For a failed remote run, `depot ci diagnose <run-id>` and
   `depot ci logs <job-id>` explain it.

Compiled crates are cached by sccache (`RUSTC_WRAPPER` in `mise.toml`), so a
fresh worktree mostly rebuilds from cache. The editable Python install loads
the in-tree extension; after Rust changes or a commit, `mise run setup:python`
refreshes it (`test` and `test:affected` do this themselves).

## Rules

- The realtime session protocol `crates/rlmesh-protocol/proto/` is the
  only governed wire contract (`[protocols."rlmesh-realtime-v1"]` in
  `rlmesh.toml`, provisional until 0.2.0 freezes it). buf lints it; byte
  goldens (`crates/rlmesh-protocol/tests/vectors/wire`) guard encodings;
  `check:protocol:baseline` and `check:protocol:breaking` enforce a frozen one.
  `rlmesh-proto` contains internal driver data and editions, with no wire
  compatibility promise; it is published only as an internal dependency of
  `rlmesh` and `rlmesh-cli`.
- Never hand-edit generated files: regenerate native stubs with
  `mise run generate:python`, and update the Python API surface snapshot
  (`python/surface/`) with the change it records.
- Conventional commit titles; squash-merged PR titles become the commit. The
  changelog is hand-written (`mise run changelog:draft` only drafts bullets).
- Unreleased work may be fenced if CI builds and tests it; nothing half-built ships.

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
`CONTRIBUTING.md`, and each binding's `MAINTAINING.md`.
