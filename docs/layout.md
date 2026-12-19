# Repository layout

RLMesh is one Rust core with a binding per language. This page says where each part lives, what `registry.toml` records about it, and how to add a language.

## Directories

| Path                             | Holds                                                                                              |
| -------------------------------- | -------------------------------------------------------------------------------------------------- |
| `crates/`                        | The Rust crates. `rlmesh-capi` is the C API: `rlmesh.h` and the library every C-based binding uses |
| `python/`                        | The Python package, the supported surface                                                          |
| `javascript/`                    | The Node and browser package                                                                       |
| `csharp/`                        | The C# package                                                                                     |
| `cpp/`                           | The C++ wrapper `rlmesh.hpp`, its CMake package and its tests                                      |
| `integrations/`                  | Hosts that embed a binding: Unity, Unreal and ESP32                                                |
| `examples/<language>/`           | Example programs                                                                                   |
| `conformance/`                   | The conformance catalogue, driver, Python program and binding files                                |
| `tests/parity/`, `tests/system/` | Tests that span languages: the generated defaults check and the installed-wheel harness            |
| `tools/`                         | Scripts that serve the whole repo: `dev/`, `release/`, `policy/` and `registry.py`                 |
| `docs/`                          | Maintainer docs, specs and editions                                                                |

## A language directory

Each language directory follows this shape, so a task or a script can treat them alike. A language leaves out the parts it does not need.

| Path             | Holds                                                                  |
| ---------------- | ---------------------------------------------------------------------- |
| Package manifest | At the directory root: `pyproject.toml`, `package.json`, `global.json` |
| `src/`           | The package source                                                     |
| `native/`        | The Rust crate that binds the core, when the language has one          |
| `tests/`         | The language's own tests                                               |
| `tools/`         | Scripts only this language needs                                       |
| `surface/`       | The API snapshot that a public change must update                      |
| `mise.toml`      | Tools only this language needs, so no other task installs them         |
| `README.md`      | The page a user of the package reads                                   |
| `MAINTAINING.md` | How to build and test it from this repo                                |

A Rust crate under a language directory is a member of the root Cargo workspace, so one `Cargo.lock` and one dependency audit cover it. The JavaScript crates are not default members, so a plain `cargo build` skips them.

## The registry

`registry.toml` and the `[workspace]` table of `Cargo.toml` are the only lists of crates and paths. `tools/registry.py` reads both, and the version bump, the release driver, the policy check, `test:affected` and CI read it from there.

| Table              | Records                                                        |
| ------------------ | -------------------------------------------------------------- |
| `[editions]`       | The current workflow edition and each sealed one               |
| `[protocols.*]`    | A governed wire protocol: its proto files and baseline         |
| `[api.*]`          | The Rust, C and C++ API surfaces and their stability labels    |
| `[bindings.*]`     | A language: its path, crates, inputs, test task, version files |
| `[integrations.*]` | A host: the same fields                                        |
| `[suites.*]`       | A test suite for paths no crate or binding owns                |
| `[checks.*]`       | A CI check that runs only when its crates or inputs change     |
| `[fenced.*]`       | Features that are linted and tested apart from the default set |
| `[conformance]`    | The conformance catalogue and each measured binding's program  |
| `[affected]`       | Paths whose change affects everything                          |

A binding is affected by a change when a file under its `path` or `inputs` changes, or when one of its `crates` or a crate that one depends on changes. `mise run test:affected -- --dry-run` prints the result.

A `version_files` entry names a file and the text around the version in it. `{version}` stands for the SemVer version and `{pep440}` for its Python spelling. `mise run bump` rewrites each one, and `mise run check:policy` fails when one does not carry the current version.

Read a value in a task with `python tools/registry.py get <key>`:

```bash
python tools/registry.py get checks.sansio.crates --flag=-p
python tools/registry.py publish-order
python tools/registry.py crate-dirs
```

## Tasks

`mise tasks` lists the tasks. `setup`, `fmt`, `fix`, `lint`, `typecheck`, `check`, `test`, `test:affected`, `ci` and `build` cover the whole repository. A task for one language is named with the verb, then the language, then a detail: `test:python:unit`, `build:javascript:native`, `check:csharp:interop`. The verbs are `setup`, `lint`, `typecheck`, `check`, `test`, `build`, `generate`, `bench` and `release`.

## Add a language

1. Create the directory with the shape above. Put the Rust glue crate in `native/` and add its path to `members` in `Cargo.toml`.
2. Add a `[bindings.<name>]` table to `registry.toml` with `path`, `crates`, `test` and `version_files`.
3. Add its tasks to `mise.toml` under the verbs it supports. Scope its tools in `<name>/mise.toml`.
4. Add a conformance program that speaks `conformance/protocol.md`, its `[conformance.programs.<name>]` table and its binding file in `conformance/bindings/`, and examples in `examples/<name>/`.
5. Run `mise run check:policy`. It names any crate, path or task the new table gets wrong.
