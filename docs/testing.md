# Testing

## Fast Tests

`mise run test` runs the default Rust, Python unit and Python integration tests. `mise tasks` lists the focused variants under `test:`.

`test:python:perf` runs the tests marked `perf`, the ones that hold a
wall-clock budget. A busy machine fails them whatever the code does, so every
other run leaves them out (`addopts` in `pyproject.toml`) and `test:ci` runs
them on its own. `test:rust:slow` does the same for the Rust tests that need
tens of seconds of wall clock: they are `#[ignore]`d with a reason naming the
task.

`test:python:conformance` holds the gates other code is measured against. The
Gymnasium gate (`python/tests/conformance/test_gym_conformance.py`) runs
plain gymnasium and the same env behind `rlmesh.numpy.RemoteEnv` /
`RemoteVectorEnv`, over realtime sessions, and compares every
observation, reward, flag and info bit for bit; its docstring lists the
documented differences. Its two MuJoCo rows skip, saying so, in every run but
`test:python:mujoco`, which installs the `mujoco` dependency group for that run
only; `release:check` runs it, so a release cannot ship without them.
`native_gate.py` beside it runs the same rows
over an env, a model and clients written in another language, against
Python on a session: `test:cpp` runs it for C++ and the Unreal plugin's
game-thread env, `test:csharp` for C# and the Unity host, each naming its gate
program in `RLMESH_NATIVE_GATE`; a row the language cannot express is skipped
with the reason it prints.

Run only what a change can affect: crates changed since the base (`--base`, `RLMESH_AFFECTED_BASE`, the branch's upstream, else `origin/main`) and the dependents of source changes, the changed Python test files or the whole Python suite, and the `[suites.*]` the changed paths belong to:

```bash
mise run test:affected
```

`test:affected` runs the Python tests and the `[suites.*]` marked `affected`
itself. For every other binding, integration or suite the change reaches, it
prints the task that tests it, taken from `registry.toml`. CI does not build or test the C# binding, the Unity
integration or the JavaScript (Node and browser) binding, the entries marked
`ci = false` there; run `test:csharp` and `test:javascript` directly.

The Windows wheel is cross-built only at release, so the same planner selects
`check:windows` for any change reaching the extension crate (and for workspace
inputs, the task, `tools/dev/xwin-env.sh`, `python/pyproject.toml` and the
CI workflow). It type-checks the crate for `x86_64-pc-windows-msvc` with cargo-xwin, the release's cross toolchain, and
runs its build scripts, so C dependencies compile and archive as they do at
release. It needs `clang` on `PATH`; `tools/dev/xwin-env.sh` adds the Rust
toolchain's `llvm-tools` component for the archiver (`llvm-lib`) and its
`rust-lld` for the linker (`lld-link`). The first run downloads the MSVC CRT and
SDK into `~/.cache/cargo-xwin`. A check does not link, so the wheel's link is
first exercised by the release build.

Rust tests run under [cargo-nextest](https://nexte.st) (configured in `.config/nextest.toml`); doctests still run through `cargo test --doc`.

`test:rust` runs nextest over the workspace with default features, then over the crates of `[fenced.gateway]` in `registry.toml` with that feature on. The second run builds every target but runs only the tests its `filter` selects, the ones the feature can change: those with `gateway` in their path and the test binaries that exist only with it. `check:policy` fails on a test that the feature gates (its file, module or attributes, or a `cfg` in its body) and the filter does not select (put `gateway` in its name), and on a filter term that selects no test.

The session host's deciding half, the files `[policy].no_io` in `registry.toml` lists with their tests, takes the time and its inputs as arguments and returns `Output`s for the IO half to perform. `check:policy` fails on any clock, thread, `async`, `.await`, IO crate (`tokio`, `zenoh` and the like) or `std::net`, `std::fs`, `std::process` or `std::env` in that code, comments and strings aside, and on a listed path that no longer exists.

A hung test fails rather than stalling the run. nextest marks a test SLOW each period and kills it after `terminate-after` periods: the realtime tests at 30 s and 90 s (each of their three tries), the `slow_peer` tests at 60 s and 180 s, unit tests at 10 s and 60 s, everything else at 60 s and 600 s. The `ci` profile also writes `target/nextest/ci/junit.xml`; the `mutants` profile stops at the first failure and never retries.

pytest prints the reason for every skip (`-rs`), refuses a marker not listed in `pyproject.toml` (`--strict-markers`), and fails an `xfail` test that passes (`xfail_strict`).

pytest fails a test, its fixtures included, that runs longer than 120 s (`timeout` in `pyproject.toml`, from pytest-timeout) and carries on with the next. The Docker gate and the previous-release test set a longer limit with `pytest.mark.timeout`. The limit is a signal, so it cannot end a native call that never returns to Python.

`test:python` and its `unit`, `integration` and `conformance` tasks run on four worker processes, each file's tests in one worker (`-n 4 --dist loadfile`, from pytest-xdist). A bare `uv run pytest` runs in one process; add `-n 4 --dist loadfile` to match the tasks.

A loopback host leaves its key and link-gate files in the runtime directory. On Unix, nextest (every repo task, and a bare `cargo nextest run`) points `RLMESH_RUNTIME_DIR` at a directory of its own for each run, `target/rlmesh-test-runtime/<run id>`, unless it is already set; the Python suites use a temporary one. Each run then removes the directories of earlier runs whose nextest has exited and whose key files no live host still locks (`tools/dev/nextest_runtime_dir.py`). A bare `cargo test` sets none: its hosts write to your real runtime directory and remove their files when they close.

## Mutation Testing

`test:mutants` checks that the tests notice what a change does. It takes the base `test:affected` takes, and for each crate of `[mutants.*]` in `registry.toml` whose Rust source the change touched, it runs [cargo-mutants](https://mutants.rs) on the changed lines only (`--in-diff`): it plants one small bug at a time (a function returning a default, a flipped comparison) and runs that crate's tests against it. It works on a scratch copy of the tree, uncommitted files included, and never edits the checkout. A change only to tests makes no mutants.

```bash
mise run test:mutants -- --dry-run                           # the base, the crates and every mutant
mise run test:mutants                                        # run them
mise run test:mutants -- --file crates/rlmesh-spaces/src/dtype.rs   # a whole file instead of a diff
```

Run it on a finished change before handing it off; a small change takes minutes. Two mutants build and test at once (`-j`), under the nextest `mutants` profile. It prints each crate's caught, missed, timed-out and unviable counts and every survivor as `file:line: mutation`, and fails when a mutant is missed or times out. Full results are in `target/mutants/changed/<crate>/mutants.out`.

A survivor is a change to the code that no test noticed. There are three honest answers: write the test that catches it; show that the mutant is equivalent, behaving exactly as the original does, and leave it; or decide that the code is not worth a test. Each crate's `[mutants.*]` entry lists the nextest arguments its mutants run under and the tests it leaves out: tests that another task runs, that are red on purpose, or that depend on sockets and wall-clock time. The options common to every crate are in `.cargo/mutants.toml`. CI does not run it.

## CI Parity

`test:ci` is the single test entrypoint CI runs after `check`. It runs `test`, the parity fixtures, the API surface tests, the perf budgets, the slow Rust tests, the example programs, the tool and system harness tests, then builds a local wheel and runs the installed-artifact system profile against it. `mise run ci` runs the pull request job's three tasks in order: `check`, `test:ci` and `test:cpp:package`.

```bash
mise run ci
```

CI runs two jobs on pull requests that are ready for review, pushes to `main` and manual runs. `Fast Checks` runs `check` and `test:ci`, then verifies the C/C++ packages under clang. On pushes to `main` and manual runs it also verifies the Rust packages and runs `test:cpp` again under clang. `Boards and sans-IO` runs `check:sans-io`, the ESP32 builds and `test:esp32:host` when their inputs change, and all of them on a manual run.

Toolchain setup installs the committed `mise.lock` with `--locked`; CI does not regenerate it against changing upstream dependency metadata. Refresh the lock explicitly when updating tools.

CI sets `RLMESH_RELEASE_BUILD=1` so one local wheel build covers the installed-artifact profiles. To reproduce its checks locally:

```bash
RLMESH_RELEASE_BUILD=1 mise run check
RLMESH_RELEASE_BUILD=1 mise run test:ci
mise run release:rust:package
CC=clang CXX=clang++ mise run test:cpp:package
CC=clang CXX=clang++ mise run test:cpp
CC=gcc CXX=g++ mise run test:cpp
```

`release:rust:package` extracts and compiles the packaged crates, catching omitted source files and invalid published dependency metadata that a workspace build can miss. Keep this verification even when workspace tests pass.

## API Surface Tests

`mise run test:python:api-surface` checks exported symbols, native stub exports and the stable API surface snapshot.

Every public Python symbol carries a stability label: Stable, Experimental, Bridge (a Python-only conversion helper) or Internal (binding plumbing). The labels live in `tools/rlmesh_api_surface/src/rlmesh_api_surface/api_metadata.json`, and the snapshot records them, so a changed label shows in its diff. A Stable symbol without a docstring fails the tests. `[api.*]` in `registry.toml` gives the Rust, C and C++ surfaces their labels (Preview or Experimental), and `check:policy` checks it.

## Dependency Floors

The optional framework extras declare the lowest versions they support, in `python/pyproject.toml`. This task builds a `cp310` wheel and runs the framework tests on Python 3.10 against those floors (NumPy 1.22.4, Torch 1.13.1, JAX 0.4.24):

```bash
mise run test:python:floors
```

It runs weekly in the `Dependency Floors` workflow and in `release:check`, so a release cannot ship with untested floors. It installs Torch 1.13.1, not the declared 1.11, because Torch wheels older than 1.13 fail to load on glibc 2.41 and newer.

## System Harness Tests

`mise run test:system:harness` validates the runner and private fixture package without building or installing a wheel. Fixture scenarios and deterministic trace baselines live under `tests/system`.

## Installed-Artifact System Tests

Installed-artifact system tests validate built Python wheels in clean `uv` environments. They cover process boundaries, optional dependencies and deterministic traces.

```bash
mise run test:system:list                      # profiles and scenarios
mise run test:system                           # the basic profile against python/dist
mise run test:system -- --profile gymnasium    # also torch, mujoco
mise run test:system:heavy
mise run test:system:clean                     # environments, logs and reports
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
env and model entrypoints in [`python/tests/docker/images`](../python/tests/docker/images), then runs
`python/tests/docker` (pytest marker `docker`, which other runs leave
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

`mise run release:check` is the local release gate. It includes the sandbox Docker gate with `--require`, so the release machine
needs a Docker daemon, and `test:python:wire-previous`, which installs the last
release from PyPI and checks that it and this tree refuse each other by name
when the session wire revision has changed since (it skips when it has not).

## When check:parity or test:parity fails

`mise run check:parity` compares the Stable Python snapshot with the live Rust,
C and C++ APIs. `mise run test:parity` runs shared behavioural scenarios in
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
`mise run test:parity -- --repeat 5 --load`. `run.py` honours
`CARGO_TARGET_DIR` and supports `--no-build` when reusing native consumers.

The header checks parse `rlmesh.h` and `rlmesh.hpp` with the pinned libclang
(LLVM 18) against the host compiler's system headers. When those headers are
newer than libclang can read (GCC 16's libstdc++, a newer libc++), and every
error is inside them rather than in the RLMesh headers, the check parses again
against zig 0.13's (also LLVM 18) and prints a `note:` saying so; an error in the
RLMesh headers fails either way. To choose the driver yourself,
`RLMESH_PARITY_HEADER_CC` / `RLMESH_PARITY_HEADER_CXX` (for example
`"mise exec zig@0.13.0 -- zig c++"`) apply only to parity header extraction.
