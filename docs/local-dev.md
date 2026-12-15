# Local Development

This page covers the maintainer workflow for the RLMesh repository.

## Requirements

Install Git and [mise](https://mise.jdx.dev/getting-started.html). The remaining tools are pinned in `mise.toml`, including Python, Rust, uv, Protobuf tooling, and release build helpers.

The root `mise.toml` also creates and sources the repository `.venv` automatically when mise is active.

## Setup

Install mise-managed tools:

```bash
mise install
```

Then sync the Python development environment and install git hooks:

```bash
mise run setup
```

Useful setup subtasks:

```bash
mise run setup:python
mise run setup:hooks
```

Release wheel builds need extra Python and Rust targets:

```bash
mise run setup:python:release
mise run setup:rust:targets
```

## Daily Checks

Run static checks without modifying source files:

```bash
mise run check
```

The Node addon (`javascript/native`) and the wasm crate (`javascript/wasm`) are members of the Rust workspace, so `check` formats and lints them for this machine, with no browser tools.

Run the default test set:

```bash
mise run test
```

Run exactly what CI tests (adds the API surface, examples, system harness, and an installed-wheel system profile):

```bash
mise run test:ci
```

For faster iteration, run focused tasks, or `mise watch <task>` to rerun one on every file change:

```bash
mise run fmt:check
mise run lint
mise run typecheck
mise run test:rust
mise run test:python:unit
mise run test:python:integration
```

The editable install loads the last native extension built in this tree. It is rebuilt at these points:

- `uv run` and `mise run setup:python` rebuild it when Rust sources or the commit change. The commit is part of its stamp (see [dev builds](#dev-builds)).
- `mise run test` syncs once before its Rust, Python and C/C++ suites start, so all three load one build, stamped like the C library they test against.
- `mise run test:affected` syncs it under the heavy lock it holds.
- The git hooks that `setup:hooks` installs rebuild an existing build on checkout and merge when Rust sources changed.

The Python lint and format tasks run `uv run --no-sync`, so a commit's hooks never rebuild the extension with the tree half staged. When `.venv` lacks a locked dev dependency, as in a new worktree, they stop with one line saying to run `mise run setup:python` rather than fall back to whatever ruff is on PATH.

At any other time the last build stays loaded. When a source build was stamped from a commit other than the checkout's HEAD, rlmesh warns once, on first use of the native core, to run `mise run build:python:develop`. Set `RLMESH_STALE_CHECK=0` to skip the check. Installed wheels are never checked.

See [testing](testing.md) for the full test layering.

## Worktrees and Limited Compute

The repository is set up for several worktrees (and coding agents) sharing one modest machine, with heavy work offloaded to [Depot](https://depot.dev).

- **Worktree setup.** `scripts/dev/setup-worktree.sh` prepares a fresh worktree: it links the main checkout's gitignored `*.local.toml`, trusts and installs the mise tools, and runs `setup`. T3 Code runs it automatically from `t3.json`, which also defines Check/Test/Build actions and clears `target/` and `.venv` when a thread settles.
- **Affected tests.** `mise run test:affected` runs Rust tests (under [nextest](https://nexte.st)) for crates changed since `origin/main` plus every crate that depends on them, and the Python tests when Python sources or the extension crate are affected. Pass `-- --base <ref>` to compare elsewhere, or `-- --dry-run` to print the selection.
- **Heavy-job queue.** `mise run dev:heavy -- <command>` runs a command under a machine-wide lock, so two full builds never compete for memory. A waiting job prints which command holds the lock.
- **Compile cache.** Every `rustc` call goes through [sccache](https://github.com/mozilla/sccache) (`RUSTC_WRAPPER` in `mise.toml`). By default it caches on local disk, shared by all worktrees. With `RLMESH_BUILDER=depot` in your mise environment (for example `~/.config/mise/config.toml`) and a `depot login`, it uses Depot Cache instead, the same cache CI's Depot runners use. Run `sccache --show-stats` to see hit rates, and set `RUSTC_WRAPPER = ""` in `mise.local.toml` to opt out.
- **Remote CI.** `mise run ci:remote` runs the CI `Fast Checks` job on Depot compute with your local changes uploaded as a patch, so the full `test:ci` gate runs without pushing and without loading this machine. Depot reports the run on GitHub as a `ci:remote / Fast Checks` check on the commit your branch is based on, separate from the real `Fast Checks`. Extra arguments go to `depot ci run` (for example `-- --ssh` to open a shell on the job's sandbox). It needs the `depot` CLI, which mise does not install (see [Depot's installation guide](https://depot.dev/docs/cli/installation)), a `depot login`, and an organization with Depot CI enabled for this repository.

uv uses one per-user cache (`~/.cache/uv`) for every worktree and hardlinks from it, so syncing a new worktree is fast.

## Build

Build the Rust workspace and current-platform Python wheels:

```bash
mise run build
```

Build only one side:

```bash
mise run build:rust
mise run build:python
```

Local wheel builds may use plain `linux_*` tags for smoke testing. Release wheels must use uploadable platform tags such as `manylinux`, `musllinux`, `macosx`, or `win`.

Build the linux-glibc wheel pair consumed by container images (skips when the wheels for the current version and architecture already exist):

```bash
mise run build:python:docker
```

### Install From Source

To install the latest code on `main` into another environment, build it with pip. The build needs a Rust toolchain and `protoc` (`apt install protobuf-compiler` or `brew install protobuf`):

```bash
RLMESH_RELEASE_BUILD=1 pip install "rlmesh[gymnasium,numpy] @ git+https://github.com/ArenaX-Labs/rlmesh@main#subdirectory=python/rlmesh"
```

Without `RLMESH_RELEASE_BUILD=1`, the result is a [dev build](#dev-builds). Two builds talk only when their session wire revisions match, so install the same build in every process and container that takes part.

### Dev Builds

A build from this checkout is a **dev build**: `crates/rlmesh-proto/build.rs` stamps it with its 12-character HEAD commit, which `rlmesh.build_info()` reports as `git`, with `build_source == "git"`. `RLMESH_RELEASE_BUILD=1` makes a release build instead. `rlmesh --version` shows the commit of a dev build, `rlmesh 0.2.0-alpha.6 (1a2b3c4d5e6f)`, and only the version of a release build; `rlmesh version` adds the workflow edition and session wire revision. Every build reports the same bare workflow edition, and any two builds talk when their session wire revisions match, whatever their kind or commit.

## Docs

The user docs and the Python API reference are published at [rlmesh.dev/docs](https://rlmesh.dev/docs/). Generate an API reference from this checkout with `uv run rlmesh-api-surface docs-api-surface --output-dir <dir>`. This `docs/` directory keeps the maintainer docs, the CLI reference, the workflow edition specs that `rlmesh.toml` names, the language parity spec that `parity:check` reads, and the env tags JSON grammar.

## Release Gate

The release gate is `mise run release:check`. [Release check](testing.md#release-check) says what it runs, and [release](release.md) describes the release process.
