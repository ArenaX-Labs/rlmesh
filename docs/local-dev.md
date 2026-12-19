# Local development

## Set up

Install Git and [mise](https://mise.jdx.dev/getting-started.html). `mise.toml` pins every other tool: Python, Rust, uv, the Protobuf tools and the release build helpers. With mise active, the repository's `.venv` is created and sourced for you.

```bash
mise install      # the pinned tools
mise run setup    # the Python environment and the git hooks
```

The Rust tests also need `ffmpeg` and `ffprobe` with libx264 on `PATH`, for the recorder's codec test. `mise run setup:python` syncs the Python environment alone. The wheel build tasks install the Python versions and Rust targets they need.

## Everyday tasks

| Task                     | What it does                                    |
| ------------------------ | ----------------------------------------------- |
| `mise run test:affected` | The tests your change can reach                 |
| `mise run check`         | The static checks, without changing any file    |
| `mise run test`          | The default test set                            |
| `mise run ci`            | What a pull request's CI job runs               |
| `mise run fix`           | The safe clippy and ruff fixes, then formatting |
| `mise run deps:outdated` | Newer tools, crates and Python dependencies     |
| `mise watch <task>`      | The task again on every file change             |
| `mise run bench`         | The env step benchmark, before a pre-release    |

[Testing](testing.md) describes the test sets. [`python/bench/README.md`](../python/bench/README.md) describes the benchmark and how to read its table.

`test:affected` compares against `-- --base <ref>`, else `RLMESH_AFFECTED_BASE`, else the branch's upstream, else `origin/main`. `-- --dry-run` prints the base and what it selected. `mise run test:mutants` takes the same base and mutates the Rust lines your change touched, as [mutation testing](testing.md#mutation-testing) describes.

`check` also formats and lints the Node addon (`javascript/native`) and the wasm crate (`javascript/wasm`) for this machine, since both are in the Rust workspace. It needs no browser tools.

## The native extension

The editable install loads the last native extension built in this tree. These rebuild it:

- `uv run` and `mise run setup:python`, when Rust sources or the commit changed. The commit is part of the build's stamp, as [dev builds](#dev-builds) describes.
- `mise run test`, once before its Rust, Python and C/C++ suites, so all three load one build stamped like the C library they test.
- `mise run test:affected`, before the tests it selects.
- The git hooks, on checkout and merge, when Rust sources changed and a build exists.

Otherwise the last build stays loaded. When it was stamped from a commit other than HEAD, rlmesh warns once, on first use, to run `mise run build:python:develop`. `RLMESH_STALE_CHECK=0` turns the warning off. Installed wheels are never checked.

The commit hooks check formatting, spelling and dependency policy. Clippy runs in `mise run lint`. The hooks and the format task run `.venv/bin/ruff` directly, so a commit never rebuilds the extension from a half-staged tree, and a `.venv` without ruff fails instead of using another ruff on `PATH`.

## Build

`mise run build` builds the Rust workspace and this platform's Python wheels. `build:rust` and `build:python` build one side.

Local wheels may carry plain `linux_*` tags for smoke tests. Release wheels need tags PyPI accepts, such as `manylinux`, `musllinux`, `macosx` or `win`.

`mise run build:python:docker` builds the linux-glibc wheel pair that container images use. It skips the build when those wheels already exist for this version and architecture.

### Install from source

To install `main` into another environment, build it with pip. The build needs a Rust toolchain and `protoc` (`apt install protobuf-compiler` or `brew install protobuf`):

```bash
RLMESH_RELEASE_BUILD=1 pip install "rlmesh[gymnasium,numpy] @ git+https://github.com/ArenaX-Labs/rlmesh@main#subdirectory=python"
```

Without `RLMESH_RELEASE_BUILD=1`, you get a [dev build](#dev-builds). Install the same build in every process and container that takes part, because two builds talk only when their session wire revisions match.

### Dev builds

A build from this checkout is a dev build. `crates/rlmesh/build.rs` stamps it with the 12-character HEAD commit, which `rlmesh.build_info()` reports as `git`, with `build_source == "git"`. `RLMESH_RELEASE_BUILD=1` makes a release build instead.

`rlmesh --version` shows a dev build's commit, as in `rlmesh 0.2.0-alpha.8 (1a2b3c4d5e6f)`, and only the version for a release build. `rlmesh version` adds the workflow edition and the session wire revision. Every build reports the same workflow edition, and any two builds talk when their session wire revisions match, whatever their kind or commit.

## Compile and package caches

mise installs [sccache](https://github.com/mozilla/sccache), and CI compiles through it. It is off locally. To share compiled crates between checkouts, set `RUSTC_WRAPPER = "sccache"` under `[env]` in a gitignored `mise.local.toml`. `sccache --show-stats` shows the hit rate.

uv keeps one cache per user, `~/.cache/uv`, and hardlinks from it, so syncing a new checkout is fast.

## Docs

The user docs and the Python API reference are at [rlmesh.dev/docs](https://rlmesh.dev/docs/). To generate an API reference from this checkout, run `uv run rlmesh-api-surface docs-api-surface --output-dir <dir>`.

This `docs/` directory holds the maintainer docs, the CLI reference, the workflow edition specs, the language parity spec that `check:parity` reads, and the env tags JSON grammar.
