# Contributing

RLMesh is pre-1.0, so the API still changes. Issues and focused pull requests are welcome. Open an issue before you start a large change to the API, architecture, dependencies or roadmap. Small fixes, docs and tests can come straight as pull requests.

Report security issues privately, as [`SECURITY.md`](SECURITY.md) describes, never in a public issue.

## Set up

```bash
mise run setup
```

This installs the tools, the Python development dependencies and the git hooks. [Local development](docs/local-dev.md) covers building, and [the repository layout](docs/layout.md) shows where each part of the code lives.

## Check your change

While you work, run the tests for what you changed. Before you open a pull request, run the static checks too:

```bash
mise run test:affected
mise run check
```

CI runs the full suite once the pull request is ready for review. [Testing](docs/testing.md) describes the test layers.

## Change a public API

- Update the Python API surface snapshot, `python/surface/api_surface.json`.
- Regenerate the native stubs with `mise run generate:python`.
- For an API in more than one language, follow [When check:capabilities or conformance fails](docs/testing.md#when-checkcapabilities-or-conformance-fails).
- Before you add a workflow edition default, read [Adding a Default](docs/editions/index.md#adding-a-default).

## Open a pull request

Keep it focused. Fill in the template: what the change is for, what it touches, what users see, and which checks you ran. If you could not run a check, say why.

The title follows [Conventional Commits](https://www.conventionalcommits.org), such as `fix(session): ...`, with `!` for a breaking change. Pull requests are squash-merged, so the title becomes the commit, and maintainers write the changelog from it.

## Examples

Examples in `examples/python/` and `crates/rlmesh/examples/` share the repository's environment and run against the working tree. An example that needs its own `pyproject.toml` or lockfile belongs in [rlmesh-examples](https://github.com/ArenaX-Labs/rlmesh-examples).

Maintainers cut releases as [docs/release.md](docs/release.md) describes.
