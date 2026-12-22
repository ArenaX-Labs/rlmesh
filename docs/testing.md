# Testing

## Run the tests

`mise run test` runs the default Rust tests and the Python unit and integration tests. `mise tasks` lists the focused variants under `test:`.

While you work, run only what your change can reach:

```bash
mise run test:affected
```

It compares against `--base`, else `RLMESH_AFFECTED_BASE`, else the branch's upstream, else `origin/main`. It runs the tests of the crates changed since then and the crates that depend on changed sources, the changed Python test files or the whole Python suite, and the `[suites.*]` marked `affected` that the changed paths belong to. For every other binding, integration or suite the change reaches, it prints the task that tests it, taken from `registry.toml`.

The pull request job, Fast Checks, does not build or test the entries marked `ci = false` in `registry.toml`: the C# binding, the Unity and ESP32 integrations and the JavaScript binding, for Node and the browser. A change to shared Rust can break them without a failing check, so run `test:csharp`, `test:javascript`, `test:javascript:native` and `test:esp32:host` yourself after one.

## Test sets apart from the default

| Task                      | What it runs                                                                                                                                                          |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test:rust:slow`          | The Rust tests that need tens of seconds. They are `#[ignore]`d with a reason that names this task.                                                                   |
| `test:python:conformance` | The gates other code is measured against. See [the Gymnasium gate](#the-gymnasium-gate).                                                                              |
| `test:python:mujoco`      | The Gymnasium gate's two MuJoCo rows, with the `mujoco` dependency group installed for this run only. `release:check` runs it, so a release cannot ship without them. |
| `check:windows`           | A type check of the extension crate for Windows. See [the Windows check](#the-windows-check).                                                                         |

### The Gymnasium gate

`python/tests/conformance/test_gym_conformance.py` runs plain Gymnasium and the same environment behind `rlmesh.numpy.RemoteEnv` or `RemoteVectorEnv`, over real-time sessions. It compares every observation, reward, flag and info bit for bit. Its docstring lists the documented differences. Its two MuJoCo rows skip, saying so, in every run but `test:python:mujoco`.

`native_gate.py` beside it runs the same rows over an environment, a model and clients written in another language, against Python on a session. `test:cpp` runs it for C++ and the Unreal plugin's game-thread environment. `test:csharp` runs it for C# and the Unity host. Each names its gate program in `RLMESH_NATIVE_GATE`. A row the language cannot express is skipped with the reason it prints.

### The Windows check

The Windows wheel is cross-built only at release. So `test:affected` selects `check:windows` for any change that reaches the extension crate, and for the workspace inputs, the task itself, `tools/dev/xwin-env.sh`, `python/pyproject.toml` and the CI workflow.

It type-checks the crate for `x86_64-pc-windows-msvc` with cargo-xwin, the release's cross toolchain, and runs its build scripts, so C dependencies compile and archive as they do at release. It needs `clang` on `PATH`. `tools/dev/xwin-env.sh` adds the Rust toolchain's `llvm-tools` component for the archiver (`llvm-lib`) and its `rust-lld` for the linker (`lld-link`). The first run downloads the MSVC CRT and SDK into `~/.cache/cargo-xwin`. A check does not link, so the release build is the first to link the wheel.

## Rust tests

Rust tests run under [cargo-nextest](https://nexte.st), configured in `.config/nextest.toml`. Doctests still run through `cargo test --doc`.

`test:rust` runs nextest over the workspace with default features, then over the crates of `[fenced.gateway]` in `registry.toml` with that feature on. The second run builds every target but runs only the tests its `filter` selects: those with `gateway` in their path, and the test binaries that exist only with the feature. `check:policy` fails on a test the feature gates (by its file, module, attributes or a `cfg` in its body) that the filter does not select, and on a filter term that selects no test. Put `gateway` in such a test's name.

The session host's deciding half takes the time and its inputs as arguments and returns `Output`s for the IO half to perform. `[policy].no_io` in `registry.toml` lists its files and their tests. `check:policy` fails on any clock, thread, `async`, `.await`, IO crate (`tokio`, `zenoh` and the like), `std::net`, `std::fs`, `std::process` or `std::env` in that code, outside comments and strings. It also fails on a listed path that no longer exists.

### Timeouts

A hung test fails instead of stalling the run. nextest marks a test SLOW each period and kills it after `terminate-after` periods:

| Tests             | Period | Killed after                       |
| ----------------- | ------ | ---------------------------------- |
| Real-time tests   | 30 s   | 90 s, on each of their three tries |
| `slow_peer` tests | 60 s   | 180 s                              |
| Unit tests        | 10 s   | 60 s                               |
| Everything else   | 60 s   | 600 s                              |

The `ci` profile also writes `target/nextest/ci/junit.xml`. The `mutants` profile stops at the first failure and never retries.

### The runtime directory

A loopback host leaves its key and link-gate files in the runtime directory. On Unix, nextest points `RLMESH_RUNTIME_DIR` at a directory of its own for each run, `target/rlmesh-test-runtime/<run id>`, unless it is already set. That covers every repo task and a bare `cargo nextest run`. Each run then removes the directories of earlier runs whose nextest has exited and whose key files no live host still locks (`tools/dev/nextest_runtime_dir.py`). The Python suites use a temporary directory.

A bare `cargo test` sets none. Its hosts write to your real runtime directory and remove their files when they close.

### Network namespaces

Five tests put a host, a model or a driver where the other side cannot reach it, or on a slowed link. They need the network namespaces a Linux user may create without root. Ubuntu refuses them by default, and `sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0` allows them until the next boot.

Without them, a Python test skips. A Rust test passes, because nextest has no skipped result, and its output after the run says `SKIPPED`. A test that can still run on one machine does, and says `PROVED LESS`. With `RLMESH_REQUIRE_NETNS=1`, which CI sets, each of the five fails instead.

## Python tests

| Setting                               | Effect                                                                                                      |
| ------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `-rs`                                 | Prints the reason for every skip                                                                            |
| `--strict-markers`                    | Refuses a marker that `pyproject.toml` does not list                                                        |
| `xfail_strict`                        | Fails an `xfail` test that passes                                                                           |
| `timeout = 120` (pytest-timeout)      | Fails a test, fixtures included, that runs longer than 120 s, and carries on with the next                  |
| `-n 4 --dist loadfile` (pytest-xdist) | Runs `test:python` and its `unit`, `integration` and `conformance` tasks on four workers, a file per worker |

The Docker gate and the previous-release test set a longer limit with `pytest.mark.timeout`. The limit works by signal, so it cannot end a native call that never returns to Python. A bare `uv run pytest` runs in one process. Add `-n 4 --dist loadfile` to match the tasks.

## Allocations per env step

`crates/rlmesh/tests/step_allocations.rs` and `python/tests/integration/test_step_allocations.py` step a few workloads between two processes and count the bytes each process allocates per step. Each fails when a side goes over its budget in the test file. The budgets are a ratchet: lower one when a change saves bytes, and treat raising one as a decision. The Python check preloads `python/bench/count_allocations.c` over glibc's `malloc`, with `PYTHONMALLOC=malloc` so Python's own small objects count too. It skips off Linux. Times are never checked: `mise run bench` reports them ([`python/bench/README.md`](../python/bench/README.md)).

## Mutation testing

`test:mutants` checks that the tests notice what a change does. It takes the base `test:affected` takes. For each crate of `[mutants.*]` in `registry.toml` whose Rust source the change touched, it runs [cargo-mutants](https://mutants.rs) on the changed lines only (`--in-diff`). It plants one small bug at a time, such as a function returning a default or a flipped comparison, and runs that crate's tests against it. It works on a scratch copy of the tree, uncommitted files included, and never edits the checkout. A change only to tests makes no mutants.

```bash
mise run test:mutants -- --dry-run                                # the base, the crates and every mutant
mise run test:mutants                                             # run them
mise run test:mutants -- --file crates/rlmesh-spaces/src/dtype.rs # a whole file instead of a diff
```

Run it on a finished change before you hand it off. A small change takes minutes. Two mutants build and test at once (`-j`), under the nextest `mutants` profile. It prints each crate's caught, missed, timed-out and unviable counts, and every survivor as `file:line: mutation`. It fails when a mutant is missed or times out. Full results are in `target/mutants/changed/<crate>/mutants.out`. CI does not run it.

A survivor is a change to the code that no test noticed. There are three honest answers:

- Write the test that catches it.
- Show that the mutant is equivalent, behaving exactly as the original does, and leave it.
- Decide that the code is not worth a test.

Each crate's `[mutants.*]` entry lists the nextest arguments its mutants run under, and the tests it leaves out: tests another task runs, tests that are red on purpose, and tests that depend on sockets and wall-clock time. Its `files` limit a crate to the source its own tests cover: `rlmesh-python` mutates only its array conversion, since Python tests cover the rest of the extension. The options common to every crate are in `.cargo/mutants.toml`.

## What CI runs

`test:ci` is the one test entry point CI runs after `check`. It runs `test` (which includes the conformance run), the API surface tests, the slow Rust tests, the example programs, the tool and system harness tests, and [the previous-release test](#the-previous-release-test). Then it builds a local wheel and runs the installed-artifact system profile against it.

`mise run ci` runs the pull request job's three tasks in order: `check`, `test:ci` and `test:cpp:package`.

```bash
mise run ci
```

CI's main job, Fast Checks, runs on pull requests that are ready for review, on pushes to `main` and on manual runs. It runs `check`, then `check:sans-io` when its inputs change, then `test:ci` and the C/C++ packages under clang. On pushes to `main` and manual runs, it also verifies the Rust packages and runs `test:cpp` again under clang.

The `Bindings` workflow runs on pull requests, drafts included. It runs `test:csharp` and `test:csharp:aot` when a file of the C# binding changes, and `test:javascript` and `test:javascript:native` when a file of the JavaScript binding does. A binding's files are those under its `path` and `inputs` in `registry.toml`.

The `Boards` workflow runs only when you start it by hand. It builds the ESP32 libraries and examples and runs `test:esp32:host`.

Toolchain setup installs the committed `mise.lock` with `--locked`, so CI never regenerates it against changing upstream metadata. Refresh the lock yourself when you update tools.

CI sets `RLMESH_RELEASE_BUILD=1`, so one local wheel build covers the installed-artifact profiles. To reproduce its checks locally:

```bash
RLMESH_RELEASE_BUILD=1 mise run check
RLMESH_RELEASE_BUILD=1 mise run test:ci
mise run release:rust:package
CC=clang CXX=clang++ mise run test:cpp:package
CC=clang CXX=clang++ mise run test:cpp
CC=gcc CXX=g++ mise run test:cpp
```

`release:rust:package` extracts and compiles the packaged crates. It catches missing source files and invalid published dependency metadata that a workspace build can miss, so keep it even when the workspace tests pass.

## API surface tests

`mise run test:python:api-surface` checks the exported symbols, the native stub exports and the stable API surface snapshot.

Every public Python symbol carries a stability label:

| Label        | Meaning                              |
| ------------ | ------------------------------------ |
| Stable       | Covered by the compatibility promise |
| Experimental | May change in any release            |
| Bridge       | A Python-only conversion helper      |
| Internal     | Binding plumbing                     |

The labels live in `tools/rlmesh_api_surface/src/rlmesh_api_surface/api_metadata.json`. The snapshot records them, so a changed label shows in its diff. A Stable symbol without a docstring fails the tests. The extractor reads the source without importing it, so a function built at import time, such as a backend's `realtime.drive`, names the function it wraps under `wraps` in the same file to get its signature. `[api.*]` in `registry.toml` gives the Rust, C and C++ surfaces their labels, Preview or Experimental, and `check:policy` checks it.

Every public Python export also names the conformance capabilities it belongs to (`capability` in the same file, one id or a list; a member names its own only where they differ from its export's, and a re-export of a tagged object takes its tag), ids from the catalogue in `conformance/`. There is no module default: `mise run check:capabilities` fails on an untagged export not listed by name in `capability_pending`, on a pending list longer than `capability_pending_max`, on an id the catalogue lacks, on a stale pending entry, and on a public module with `__all__` missing from `module_order`. `"capability": "none"` needs a `capability_reason`, and `"conformance_exempt": "<reason>"` marks a tagged symbol no conformance scenario exercises; the snapshot carries neither. `uv run python -m rlmesh_api_surface.capabilities --write-pending` rewrites `capability_pending` as the untagged exports and lowers `capability_pending_max` to their count when it is larger; raise the maximum only on purpose, by hand.

## Dependency floors

The optional framework extras declare the lowest versions they support, in `python/pyproject.toml`. This task builds a `cp310` wheel and runs the framework tests on Python 3.10 against those floors, NumPy 1.22.4, Torch 1.13.1 and JAX 0.4.24:

```bash
mise run test:python:floors
```

It runs weekly in the `Weekly` workflow and in `release:check`, so a release cannot ship with untested floors. It installs Torch 1.13.1, not the declared 1.11, because Torch wheels older than 1.13 fail to load on glibc 2.41 and newer.

## System tests

`mise run test:system:harness` checks the runner and the private fixture package without building or installing a wheel. Fixture scenarios and deterministic trace baselines live under `tests/system`.

The installed-artifact system tests check built Python wheels in clean `uv` environments. They cover process boundaries, optional dependencies and deterministic traces.

```bash
mise run test:system:list                      # profiles and scenarios
mise run test:system                           # the basic profile against python/dist
mise run test:system -- --profile gymnasium    # also torch, mujoco
mise run test:system:heavy
mise run test:system:clean                     # environments, logs and reports
```

## Sandbox Docker gate

`SandboxEnv` and `SandboxModel` must work on a stock Docker host every time. The unit tests stub Docker out, so a gate runs them against real containers:

```bash
mise run test:sandbox:docker                # skips, saying so, when no Docker daemon answers
mise run test:sandbox:docker --require      # fails instead (release machines)
mise run test:sandbox:docker --starts 30 --runs 10
```

Both sides of every session run this tree, built as a release build (`RLMESH_RELEASE_BUILD=1`, see [local development](local-dev.md)). One side is the in-tree extension, from `build:python:develop`, which your editable install then keeps. The other is the manylinux wheel, from `build:python:docker`, rebuilt unless it was made from this tree state. `--rebuild` forces it.

It builds environment, model and failing-environment images from the wheel and the entry points in [`python/tests/docker/images`](../python/tests/docker/images). Then it runs `python/tests/docker`, under the pytest marker `docker`, which other runs leave out. It checks that:

- `--starts` sequential starts of each of `SandboxEnv` and `SandboxModel` (default 10), and `--runs` evaluations of the model image against the environment image (default 3), all succeed.
- A wrong key against a running container is a final `Unauthenticated` refusal within 2 s. One dialled while the container starts is refused only once its host listens.
- A container that exits while starting fails with its own error and logs, not a join timeout.
- A container that publishes only its one session port serves, because every traffic class dials it.
- Two sandboxes start at once.
- Docker's userland port proxy, with nothing listening behind a published port, closes a link well within the 250 ms a join waits to tell it from a session host.

It prints the join times it measured. Every container and image it creates carries the label `rlmesh.test.run=<run>`, and only those are removed at the end. Base images and the build cache are kept. It uses a scratch `RLMESH_STATE_DIR`, and Docker picks every published port.

## The embedded runner contract

A program that embeds the runtime to drive served environments and models itself uses hidden plumbing:

- `rlmesh::binding::runtime`: `RuntimeEnv`, `RuntimeDriver`, `RuntimeHooks` and `episode_seed`
- `rlmesh::binding::model`: `ModelHandler`, `LockstepEnv` and `ConnectedEnv`
- `rlmesh::lockstep::ServedModel`

None of it carries a stability promise, even across patch releases, so such a runner pins an exact `rlmesh` version. `crates/rlmesh/tests/embedded_runner.rs` drives a run through these types the way such a runner does, so a change that breaks that path fails there first.

A runner relies on these rules:

- `LockstepEnv::connect(address, options)` makes the checks `Model.run` makes before it drives an environment. `LockstepEnv::new` over a bare `lockstep::connect` skips them.
- The driver takes its model by value. With `close_model_on_end` set in the session spec, the driver closes the model when the run ends. Leave it unset for a model that other runs share.
- `rlmesh::ext::ErrorExt::is_transient` says whether retrying a failed call can succeed. `Error::is_recoverable` says whether the session stays usable after a failure. A `ModelHandler` signals a failure worth retrying with `Error::model_recoverable`.
- The driver sends the groups waiting for a prediction to the model as one `predict_grouped` call, and applies the results when that call returns. With `RuntimeDriver::share_predicts`, which `Model.run` uses, a group that is ready may wait for others, up to the time of one predict, when one call for all serves them sooner. It is off by default, because a handler that gathers batches itself would wait twice. A handler that serves groups concurrently does so inside `predict_grouped`, and reports how many lanes rode its forward pass with `ModelHandler::take_group_size`.

## The release check

`mise run release:check` is the local release gate. It runs `test:ci`, so it includes the previous-release test, and it includes the sandbox Docker gate with `--require`, so the release machine needs a Docker daemon.

## The previous-release test

`test:python:wire-previous` installs the last release from PyPI, and the release that froze the pair once there is one, and serves an env and a model on each side for the other to drive. `test:ci` runs it, so every pull request checks it; `test` does not, so the inner loop stays offline. It needs network access to PyPI and fails, quoting uv's error, when it cannot install the release. When the session wire revision has changed since, both refuse each other by name over a robot session; on the env path, each side that can tell names both revisions (a release from before the pair channel cannot, so the env server it dials logs its own revision and the last one before the pair). When the pair revision has changed, both refuse each other by name on the env path, and otherwise each side runs the same seeded episodes against the env and the model the other serves, steps and rewards equal to a run of this tree alone. With one session wire revision, the robot session connects both ways too.

## When check:parity or conformance fails

`mise run check:parity` compares the Stable Python snapshot with the live Rust, C and C++ APIs. `mise run conformance` runs each capability's scenarios against every measured binding's program (`conformance/protocol.md`), compares each binding with Python, checks the binding files and prints the table; `test:python:conformance` is the Gymnasium and adapter-vector gates, which measure Python alone.

The reviewed source of mappings is [`docs/specs/language-parity/manifest.toml`](specs/language-parity/manifest.toml), and no check regenerates it. Before you change a mapping to silence a failure, read the cited [parity rule](specs/language-parity/rules.md) and inspect the implementation.

Each `["module:Symbol.member"]` table records the Python `parameters`, including `default` literals and, where needed, their snapshot `expression`. Its `.rust`, `.c` and `.cpp` tables record the `status`, the native `path` and the `params` targets. `Type#field` addresses a data field, and `function#parameter` addresses an input. Members have their own symbol tables. Keep Python's input order (R-6, R-7) and its reset and step output order (R-15).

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

`translations` are per-parameter decision citations, independent of the row's `rule`. A naming rule cannot authorize a rename. Rust default assertions cover mapped fields on every `Default` type. Types with required constructor inputs use an explicit `default_constructor`. `default_serializers` records a typed representation when a Python literal needs translation. A callable default that has no data field needs `default_skip.<parameter>` with a concrete reason. Keep behavioural coverage for those defaults, since a skip is reviewable source, not an inferred naming exception.

A conformance failure prints the binding, scenario, seed, step and a replay command (`mise run conformance -- --binding <name> --scenario <id> --seed <n> --trace`, which prints every request and reply). Fix the binding, or, for a binding that is not Python, record a legitimate difference as a quirk in `conformance/bindings/<name>.toml` with its reason, or an expected failure with `mise run conformance -- --binding <name> --fix <scenario>`; a crash, a timeout, a malformed reply, a driver error or a failure in Python is never accepted. `--random N` adds N random seeds; `--write` rewrites the committed results in `conformance/results/`.

The header checks parse `rlmesh.h` and `rlmesh.hpp` with the pinned libclang (LLVM 18) against the host compiler's system headers. Those headers can be newer than libclang can read, such as GCC 16's libstdc++ or a newer libc++. When every error is inside them and none is in the RLMesh headers, the check parses again against zig 0.13's headers (also LLVM 18) and prints a `note:` saying so. An error in the RLMesh headers fails either way. To choose the driver yourself, set `RLMESH_PARITY_HEADER_CC` or `RLMESH_PARITY_HEADER_CXX`, for example to `"mise exec zig@0.13.0 -- zig c++"`. They apply only to parity header extraction.
