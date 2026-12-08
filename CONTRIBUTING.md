# Contributing

RLMesh is pre-1.0 (`0.x`). Issues and focused pull requests are welcome. Maintainers may be selective while the API and package structure are still settling.

For larger API, architecture, dependency, or roadmap changes, please open an issue before starting implementation work. Small bug fixes, docs improvements, tests, and narrowly scoped compatibility fixes can come directly as pull requests.

Please do not report vulnerabilities, credential exposure, sandbox escape concerns, or dependency-chain compromises in public issues. Use the repository security policy or contact research@competesai.com.

## Pull Request Expectations

Use focused pull requests rather than broad refactors. Internal and external contributors should follow the same PR template and validation expectations.

PRs should explain the intent, scope, user-facing impact, and checks run. Maintainers may ask for smaller scope, additional tests, or follow-up issues before merge.

Changes that touch public Python or Rust APIs should update API surface snapshots or generated native stubs when needed. Changes that touch packaging, wheels, sandboxing, transport, or compatibility should explain which system validation was run or why it was skipped.

## Examples

Examples live in `examples/python/` and `crates/rlmesh/examples/`. Each one shares the repository environment and runs against the working tree, so it breaks in the same pull request that breaks the code it exercises: every Python example is typechecked by `basedpyright`, and the headless ones (quickstart, adapters) are executed end to end in CI by `mise run test:python:examples`. Run a Python example from the repository root:

```bash
uv run python examples/python/<dir>/<file>.py
```

One rule keeps the set honest: an in-repo example shares the repo environment. If an example needs its own `pyproject.toml` or lockfile, it is a Demo rather than an Example, and it belongs in the separate `rlmesh-examples` repository.

## Commit Messages

Commits follow the [Conventional Commits](https://www.conventionalcommits.org) format: `type(scope): summary`, with `!` after the type or scope for breaking changes (`feat(proto)!: ...`). Common types are `feat`, `fix`, `perf`, `refactor`, `docs`, `chore`, `ci`, `test`, and `build`.

The changelog is hand-written. `mise run changelog:draft` reads these messages and appends draft bullets under `## [Unreleased]`: `feat`, `fix`, `perf`, and `refactor` commits become draft entries; `chore`, `ci`, `test`, and `build` commits are skipped. You then rewrite each bullet by hand and delete every `<!-- DRAFT -->` marker before the release ships. Write summaries that read well in release notes. Squash-merged pull requests must keep a conventional title, since that title becomes the commit message. Draft pending entries with:

```bash
mise run changelog:draft
```

## Local Setup

Install local tools, Python development dependencies, and git hooks:

```bash
mise run setup
```

Building the Rust crates requires the Protocol Buffers compiler `protoc`, because the session protobuf messages are generated from `.proto` files at build time. `mise` pins a `protoc` for in-repo development; downstream crates.io consumers must provide their own (`apt install protobuf-compiler`, `brew install protobuf`, or set `PROTOC`). More setup and build details live in [docs/local-dev.md](docs/local-dev.md).

## Checks

Run these before opening a pull request:

```bash
mise run check
mise run test:ci
mise run release:check
```

Use targeted tests while iterating, then run the full checks before asking for review. If a check cannot be run locally, explain why in the PR template. Test layers and system profiles are described in [docs/testing.md](docs/testing.md).

For cross-language API changes, follow [When parity:check or parity:fixtures fails](docs/testing.md#when-paritycheck-or-parityfixtures-fails), including manifest mappings and shared behavioural fixtures.

Maintainer release process notes live in [docs/release.md](docs/release.md).

## Development Notes

- Keep Python public API changes reflected in `python/rlmesh/tests/api_surface/snapshots/api_surface.json`.
- Keep generated native stubs current with `mise run stubs:generate`.
- Keep release-prep changes scoped and testable.
- Before adding a workflow edition default, read [Adding a Default](docs/editions/index.md#adding-a-default): a default the other side applies is published, never looked up by edition name.
