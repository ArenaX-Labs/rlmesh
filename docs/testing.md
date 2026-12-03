# Testing

RLMesh uses a few test layers so local iteration stays fast while release checks still exercise packaged artifacts.

## Fast Tests

Run the default Rust, Python unit, and Python integration tests:

```bash
mise run test
```

Focused variants:

```bash
mise run test:rust
mise run test:python
mise run test:python:unit
mise run test:python:integration
mise run test:python:conformance
mise run test:python:perf
mise run test:rust:slow
```

`test:python:perf` runs the tests marked `perf`, the ones that hold a
wall-clock budget. A busy machine fails them whatever the code does, so every
other run leaves them out (`addopts` in `pyproject.toml`) and `test:ci` runs
them on its own. `test:rust:slow` does the same for the Rust tests that need
tens of seconds of wall clock: they are `#[ignore]`d with a reason naming the
task.

`test:python:conformance` holds the gates other code is measured against. The
Gymnasium gate (`python/rlmesh/tests/conformance/test_gym_conformance.py`) runs
plain gymnasium and the same env behind `rlmesh.numpy.RemoteEnv` /
`RemoteVectorEnv`, over realtime sessions, and compares every
observation, reward, flag and info bit for bit; its docstring lists the
documented differences. MuJoCo cases skip when `mujoco` is not installed
(`uv sync --group mujoco`). `native_gate.py` beside it runs the same rows
over an env, a model and clients written in another language, against
Python on a session: `test:cxx` runs it for C++ and the Unreal plugin's
game-thread env, `test:csharp` for C# and the Unity host, each naming its gate
program in `RLMESH_NATIVE_GATE`; a row the language cannot express is skipped
with the reason it prints.

Run only what a change can affect (changed crates since `origin/main`, their dependents, and Python when reachable):

```bash
mise run test:affected
```

Locally, C# tests run only for direct changes under `csharp/`,
`integrations/unity/`, `tools/rlmesh_csharp_surface/` or `crates/rlmesh-capi/`
(including `rlmesh.h`), changes to `scripts/dev/affected.py`, or changes to the
`csharp` Python dependency group in `pyproject.toml` / `uv.lock`. The group
comparison includes resolved transitive dependencies and selected extras;
unrelated Python dependency edits do not require dotnet. Transitive Rust core
changes still select the affected Rust and Python tests, without installing
dotnet locally. Use `mise run test:csharp` to request the managed suite directly.

CI invokes the planner with `--ci` and deliberately selects C# more broadly:
any crate reaching `rlmesh-capi`, workspace build inputs, either Python manifest
or lockfile, `python/rlmesh/**` (the interoperability client), the C/C++ package
task, the planner and `.github/workflows/ci.yml` all select it. The existing
Linux job installs the scoped C# toolchain only when selected, then runs interop
staleness, managed tests, NativeAOT and package checks. `test:ci` itself does not
install dotnet.

The Windows wheel and Node addon are cross-built only at release, so the same
planner selects `check:windows` for any change reaching the extension crate or
the addon crate (and for workspace inputs, the task, `scripts/xwin-env.sh`,
`python/rlmesh/pyproject.toml` and the CI workflow). It type-checks both crates
for `x86_64-pc-windows-msvc` with cargo-xwin, the release's cross toolchain, and
runs their build scripts, so C dependencies compile and archive as they do at
release. It needs `clang` on `PATH`; `scripts/xwin-env.sh` adds the Rust
toolchain's `llvm-tools` component for the archiver (`llvm-lib`) and its
`rust-lld` for the linker (`lld-link`). The first run downloads the MSVC CRT and
SDK into `~/.cache/cargo-xwin`. A check does not link, so the addon's link and
static CRT are first exercised by the release build.

Rust tests run under [cargo-nextest](https://nexte.st) (configured in `.config/nextest.toml`); doctests still run through `cargo test --doc`.

A loopback host leaves its key and link-gate files in the runtime directory. On Unix, nextest (every repo task, and a bare `cargo nextest run`) points `RLMESH_RUNTIME_DIR` at `target/rlmesh-test-runtime` unless it is already set; the Python suites use a temporary one. A bare `cargo test` does not: its hosts write to your real runtime directory and remove their files when they close.

Rerun a task whenever a file changes:

```bash
mise watch test:rust
mise watch test:python:unit
```

## CI Parity

`test:ci` is the single test entrypoint CI runs after `check`. It runs `test`, the API surface tests, the perf budgets, the example programs, the system harness tests, then builds a local wheel and runs the installed-artifact system profile against it:

```bash
mise run test:ci
```

To run the whole CI job on Depot compute instead of locally, including uncommitted changes, use `mise run ci:remote` (see [local development](local-dev.md#worktrees-and-limited-compute)).

CI uses one required job, `Fast Checks`, on pull requests, pushes to `main`, and manual runs. It runs `check` and `test:ci`, verifies Rust and C/C++ packages, and repeats the C/C++ smoke under gcc (pull requests) or under both gcc and clang (pushes to `main` and manual runs); `test` itself already covers zig's clang with libc++. Package failures therefore fail the same required check as the rest of CI; there are no event-specific skipped jobs.

Toolchain setup installs the committed `mise.lock` with `--locked`; CI does not regenerate it against changing upstream dependency metadata. Refresh the lock explicitly when updating tools.

CI sets `RLMESH_RELEASE_BUILD=1` so one local wheel build covers the installed-artifact profiles. To reproduce its checks locally:

```bash
RLMESH_RELEASE_BUILD=1 mise run check
RLMESH_RELEASE_BUILD=1 mise run test:ci
mise run release:rust:package
CC=clang CXX=clang++ mise run test:cxx:pkg
CC=clang CXX=clang++ mise run test:cxx
CC=gcc CXX=g++ mise run test:cxx
```

`release:rust:package` extracts and compiles the packaged crates, catching omitted source files and invalid published dependency metadata that a workspace build can miss. Keep this verification even when workspace tests pass.

## API Surface Tests

The Python API surface tests check exported symbols, native stub exports, and the stable API surface snapshot:

```bash
mise run test:python:api-surface
```

Run these when changing public Python modules, generated native stubs, or package exports.

Every public Python symbol carries a stability label: Stable, Experimental, Bridge (a Python-only conversion helper) or Internal (binding plumbing). The labels live in `tools/rlmesh_api_surface/src/rlmesh_api_surface/api_metadata.json`, and the snapshot records them, so a changed label shows in its diff. A Stable symbol without a docstring fails the tests. `[api_surface]` in `rlmesh.toml` names these files and gives the Rust, C and C++ surfaces their labels (Preview or Experimental). `policy:check` checks that manifest.

## Dependency Floors

The optional framework extras declare the lowest versions they support, in `python/rlmesh/pyproject.toml`. This task builds a `cp310` wheel and runs the framework tests on Python 3.10 against those floors (NumPy 1.22.4, Torch 1.13.1, JAX 0.4.24):

```bash
mise run test:python:floors
```

It runs weekly in the `Dependency Floors` workflow and in `release:check`, so a release cannot ship with untested floors. It installs Torch 1.13.1, not the declared 1.11, because Torch wheels older than 1.13 fail to load on glibc 2.41 and newer.

## System Harness Tests

The system harness tests validate the runner and private fixture package without building or installing a wheel:

```bash
mise run test:system:harness
```

Fixture scenarios and deterministic trace baselines live under `tests/system`.

## Installed-Artifact System Tests

Installed-artifact system tests validate built Python wheels in clean `uv` environments. They cover process boundaries, optional dependencies, deterministic traces, and artifact-level benchmark signal.

List profiles and scenarios:

```bash
mise run test:system:list
```

Run the basic profile against `python/rlmesh/dist`:

```bash
mise run test:system -- --dry-run
mise run test:system
```

Run heavier optional profiles:

```bash
mise run test:system -- --profile gymnasium
mise run test:system -- --profile torch
mise run test:system -- --profile mujoco
mise run test:system:heavy
```

Clean system-test environments, logs, and reports:

```bash
mise run test:system:clean
```

## Sandbox Docker Gate

`SandboxEnv` and `SandboxModel` must work on a stock Docker host every time.
The unit tests stub Docker out, so a gate runs them against real containers:

```bash
mise run test:sandbox:docker                # skips, saying so, when no Docker daemon answers
mise run test:sandbox:docker --require      # fails instead (release machines)
mise run test:sandbox:docker --starts 30 --runs 10
```

Both sides of every session run this tree, built as a release build
(`RLMESH_RELEASE_BUILD=1`, see [local development](local-dev.md)): the in-tree extension
(`build:python:develop`, which your editable install then keeps) and the
manylinux wheel (`build:python:docker`, rebuilt unless it was made from this
tree state; `--rebuild` forces it). It builds env, model and failing-env
images from the wheel and the
env and model entrypoints in [`python/rlmesh/tests/docker/images`](../python/rlmesh/tests/docker/images), then runs
`python/rlmesh/tests/docker` (pytest marker `docker`, which other runs leave
out):

- `--starts` sequential starts of each of `SandboxEnv` and `SandboxModel`
  (default 10), and `--runs` evaluations of the model image against the env
  image (default 3), with no failure allowed;
- a wrong key against a running container is a final `Unauthenticated`
  refusal within 2 s, and one dialled while the container starts is refused
  only once its host listens;
- a container that exits while starting fails with its own error and logs,
  not a join timeout;
- a container that publishes only its one session port serves: every
  traffic class dials it;
- two sandboxes start at once;
- Docker's userland port proxy, with nothing listening behind a published
  port, closes a link well within the 250 ms a join waits to tell it from a
  session host.

It prints the join times it measured. Every container and image it creates
carries the label `rlmesh.test.run=<run>`, and only those are removed at the
end; base images and build cache are kept. It uses a scratch
`RLMESH_STATE_DIR`, and Docker picks every published port.

## Embedded Runner Contract

A program that embeds the runtime to drive served envs and models itself uses hidden plumbing: `rlmesh::binding::runtime` (`RuntimeEnv`, `RuntimeDriver`, `RuntimeHooks`, `episode_seed`), `rlmesh::binding::model` (`ModelHandler`, `LockstepEnv`, `ConnectedEnv`) and `rlmesh::lockstep::ServedModel`. None of it carries a stability promise, even across patch releases, so such a runner pins an exact `rlmesh` version. `crates/rlmesh/tests/embedded_runner.rs` drives a run through these types the way such a runner does. A change that breaks that path fails there first.

A runner relies on these rules:

- `LockstepEnv::connect(address, options)` makes the checks `Model.run` makes before it drives an env. `LockstepEnv::new` over a bare `lockstep::connect` skips them.
- The driver takes its model by value. With `close_model_on_end` set in the session spec, the driver closes the model when the run ends. Leave it unset for a model that other runs share.
- `rlmesh::ext::ErrorExt::is_transient` says whether retrying a failed call can succeed. `Error::is_recoverable` says whether the session stays usable after a failure. A `ModelHandler` signals a failure worth retrying with `Error::model_recoverable`.
- The driver sends the groups waiting for a prediction to the model as one `predict_grouped` call, and applies the results when that call returns. A handler that serves groups concurrently does so inside `predict_grouped`, and reports how many lanes rode its forward with `ModelHandler::take_group_size`.

## Release Check

The local release gate combines static checks, tests, package verification, wheel builds, and installed-artifact validation:

```bash
mise run release:check
```

It includes the sandbox Docker gate with `--require`, so the release machine
needs a Docker daemon, and `test:python:wire-previous`, which installs the last
release from PyPI and checks that it and this tree refuse each other by name
when the session wire revision has changed since (it skips when it has not).

## When parity:check or parity:fixtures fails

`mise run parity:check` compares the Stable Python snapshot with the live Rust,
C and C++ APIs. `mise run parity:fixtures` runs shared behavioural scenarios in
all four languages. The reviewed source of mappings is
[`docs/specs/language-parity/manifest.toml`](specs/language-parity/manifest.toml);
checks never regenerate it. Read the cited [parity rule](specs/language-parity/rules.md)
and inspect the implementation before changing a mapping to silence a failure.

Each `["module:Symbol.member"]` table records Python `parameters`, including
`default` literals and, where needed, their snapshot `expression`. Its `.rust`,
`.c` and `.cpp` tables record `status`, native `path`, and `params` targets.
`Type#field` addresses a data field; `function#parameter` addresses an input.
Members have their own symbol tables. Preserve Python's input order (R-6/R-7)
and reset/step output order (R-15).

| Failure                                                 | Where to fix it                                                                                                                                                                                                                                                                                                                  |
| ------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| E-2.1: absent symbol or keyword                         | Add the symbol table or `parameters` entry and each language's `params`. Implement shared APIs required by R-1.                                                                                                                                                                                                                  |
| E-2.1: bridge or exemption                              | `status = "bridge"` is restricted to R-24's Python framework and typing scopes. `bridges` lists only Python bridge inputs. An `exempt` mapping needs its **own** `rule` citing a declared decision, never a generic `R-n`.                                                                                                       |
| E-2.2: missing target, name, parameter, order or return | Correct `path`, `params`, `protocol`, `returns` or `result_tuple`, or fix native code to follow R-4/R-7/R-12/R-15. C++ protocol parameters come from detected calls cross-checked against C callback slots.                                                                                                                      |
| E-2.3: stale gap                                        | Change `missing` to `present` and supply `path`/`params`. A genuinely missing implementation needs `status = "missing"` and `gap = "G-n"` from the spec's gap table.                                                                                                                                                             |
| E-2.4: public native addition                           | Map a shared field/member directly. `also` inventories individual translation helpers; structural fields (`has_*`, `_reserved*`, `*_len`, `struct_size`), mapped setters and traits are recognized. Other helpers need a per-target `also_rules` citation. Adding an arbitrary member to `also` alone does not establish parity. |
| E-2.4: native extra or plumbing                         | `[ext].rust/c/cpp` accepts only R-25 fences and its closed list of shared cancellation/serve/ABI exceptions. `[binding]` accepts binding plumbing (R-12/R-25 and vendored SPC-19 DLPack declarations). Move an inappropriate public extra into its fence or remove it.                                                           |
| E-2.5: default                                          | Fix native initializers/`Default`, or intentionally update `parameters.*.default` with Python. `translations.<parameter>` cites a declared decision for a deliberate translation (for example RUN-20's C sentinel). Regenerate assertions with `python tests/parity/generate_defaults.py`.                                       |
| E-2.6 / E-2.7: vocabulary or error                      | Fix the native enum/hierarchy to R-9/R-21; update its symbol's `path`/`also` only when the mapping itself is wrong.                                                                                                                                                                                                              |

`translations` are per-parameter decision citations, independent of the row's
`rule`; a naming rule cannot authorize a rename. Rust default assertions cover
mapped fields on every `Default` type. Types with required constructor inputs
use an explicit `default_constructor`; `default_serializers` records a typed
representation when a Python literal needs translation. A callable default
that has no data field requires `default_skip.<parameter>` with a concrete
reason. Keep behavioural coverage for those defaults; a skip is reviewable
source, not an inferred naming exception.

Fixture failures print the scenario, observed key and expected value. Locate
it under `tests/parity/fixtures/`, then inspect the corresponding operation in
`python_runner.py`, `c_runner.c`, `cpp_runner.cpp` and
`crates/rlmesh/tests/parity_fixtures.rs`. Expectations must come from library
behaviour; runners must not manufacture expected results. A restricted
`languages` list requires a `why` explanation. Check warnings counts as well as
categories/text, and preserve authored error text across local and remote calls.
Repeat a repaired gate under load with
`mise run parity:fixtures -- --repeat 5 --load`. The task takes its own heavy
lock; do not wrap it again. `run.py` honours `CARGO_TARGET_DIR` and supports
`--no-build` when reusing native consumers.

The header checks parse `rlmesh.h` and `rlmesh.hpp` with the pinned libclang
(LLVM 18) against the host compiler's system headers. When those headers are
newer than libclang can read (GCC 16's libstdc++, a newer libc++), and every
error is inside them rather than in the RLMesh headers, the check parses again
against zig 0.13's (also LLVM 18) and prints a `note:` saying so; an error in the
RLMesh headers fails either way. To choose the driver yourself,
`RLMESH_PARITY_HEADER_CC` / `RLMESH_PARITY_HEADER_CXX` (for example
`"mise exec zig@0.13.0 -- zig c++"`) apply only to parity header extraction.
