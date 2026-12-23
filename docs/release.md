# Release process

A maintainer versions, gates and tags a release from their own machine. Pushing the tag hands off to CI (`.github/workflows/release.yml`). CI builds the wheel matrix on Linux and macOS runners and publishes the Python wheels to PyPI and, when switched on, the Rust crates to crates.io.

The SemVer version in `Cargo.toml` (`[workspace.package].version`) is the source of truth, and the PEP 440 spelling for PyPI comes from it. [Versions and channels](#versions-and-channels) has the rules.

The mechanical steps are scripted. You still own the changelog prose and the version number. The one irreversible action, pushing the tag, never runs without you asking.

## One-command flow

```bash
# Curate the changelog first (see below), then:
python tools/release/release.py X.Y.Z --dry-run   # bump + full gate; no commit, tag, or publish
python tools/release/release.py X.Y.Z             # also commit and tag vX.Y.Z (does NOT push)
git push origin HEAD --tags                       # you push, CI does the rest
```

The gate is `mise run release:check`. One of its steps, `test:sandbox:docker --require`, runs `SandboxEnv` and `SandboxModel` against real containers built from the release's wheel, as [testing](testing.md#sandbox-docker-gate) describes. It is required, so run the release from a machine with a Docker daemon. A failure there blocks the release like any other.

`release.py` stops when:

- the working tree is dirty
- the `vX.Y.Z` tag already exists
- the changelog still has `<!-- DRAFT -->` markers
- the changelog has no `## [X.Y.Z]` section

The tag push starts the release workflow:

1. Six jobs build the wheels side by side: one for each Linux and Windows target, on Linux runners, and one for both macOS targets, which also system-tests its arm64 wheels.
2. A job checks that all 14 wheels are there and uploadable, and system-tests the Linux x86_64 ones.
3. A publish job waits for that check and for the approval of the `release` environment. It publishes the wheels to PyPI through trusted publishing, and to crates.io when that is switched on, as [publish order](#publish-order) describes.
4. It creates the GitHub Release with the curated release notes.

Retry failed jobs only, so the successful builders keep their artifacts, as [what 0.2 publishes](#what-02-publishes) explains. Registry pushes skip package versions that already exist. In 0.2 the GitHub Release has no native distribution assets.

## Prerequisites

You need no publish tokens locally. crates.io and PyPI authenticate through OIDC trusted publishing, scoped to `release.yml` and the `release` GitHub environment. The GitHub Release uses the workflow's own token.

Set up once:

- A trusted publisher on the PyPI `rlmesh` project and on each published `rlmesh*` crate, with repository `ArenaX-Labs/rlmesh`, workflow `release.yml` and environment `release`.
- The `release` environment in the repository settings. Add required reviewers there for a manual approval before publishing.

To publish by hand in an emergency, start from the tagged commit:

1. Assemble `python/dist`. No single host builds the whole wheel matrix, so either download the release run's artifacts (`gh run download <run-id> -p 'wheels-*'`, then move the `.whl` files in), or build each half on its own host with `mise run release:python:wheels` and copy the wheels together. The task clears `python/dist` before it builds.
2. Run `python tools/release/release.py X.Y.Z --publish-crates`, which needs `CARGO_REGISTRY_TOKEN`, and `--github-release`, which needs `gh` auth.
3. Upload the wheels with `twine upload`.

## Curate the changelog

The changelog is hand-written.

1. `mise run changelog:draft` appends draft bullets under `## [Unreleased]` in `CHANGELOG.md`, one per `feat`, `fix`, `perf` and `refactor` commit since the last `v*` tag, each marked `<!-- DRAFT -->`. Other commit types are skipped.
2. Rewrite each bullet in your own words, drop internal-only changes, and group them under the Keep a Changelog sections. **Delete every `<!-- DRAFT -->` marker.** The release driver refuses to ship while any remain.
3. Rename `## [Unreleased]` to `## [X.Y.Z] - YYYY-MM-DD`, add a fresh empty `## [Unreleased]` above it, and add the `[X.Y.Z]: https://github.com/ArenaX-Labs/rlmesh/releases/tag/vX.Y.Z` link reference at the bottom.

A breaking change to a stable symbol gets a `### Breaking` entry with a before/after migration note (see [versions and channels](#versions-and-channels)).

## Versions and channels

RLMesh follows SemVer. Before 1.0, a minor release (`0.1` to `0.2`) may break a Stable API, and a patch release never does. Every breaking change to a Stable symbol gets a migration note in the changelog. The stability labels are described in [API surface tests](testing.md#api-surface-tests).

| Channel | What it allows                                                                        |
| ------- | ------------------------------------------------------------------------------------- |
| alpha   | Any change, the session wire included.                                                |
| beta    | No session wire change. Every later build of the minor speaks the same wire revision. |
| rc      | Fixes only.                                                                           |

Core artifacts release together. A patch release may cover only the artifact it fixes.

Every crate declares a `rust-version` equal to the Rust toolchain pinned in `mise.toml`, and `check:policy` fails when they differ. The minimum Rust version moves with that toolchain.

## Bump the version

`release.py` runs this for you, or run it alone:

```bash
mise run bump X.Y.Z
```

It rewrites every manifest and install snippet, runs `cargo update` and `uv lock`, then runs `check:policy`, which fails loudly if it missed any place that carries the version. A version bump never changes the workflow edition. A stable release seals a provisional current edition in `registry.toml` with `sealed_in` and `spec_sha256`. See [workflow editions](editions/index.md).

**A push that breaks the session wire bumps `WIRE_REVISION`.** 0.2.0 freezes the pair channel only, so this holds for the robot session after it too. A change that stops a build from talking to the previous one, such as an encoding, a key or the transport, bumps `WIRE_REVISION` in `crates/rlmesh-protocol/src/wire/version.rs` in the same push. Add a line to its `REVISIONS` naming what changed. Two builds that cannot talk then refuse each other by name instead of timing out.

`check:policy` holds the rule. Until a stable release has frozen the pair, it asks for a bump on any change to the protos or their vectors, so an alpha may break anything under a new revision. After that, it compares the vectors that are not pinned with the last release and asks for a bump when one changed or is gone. A new vector needs none. It sees only what a vector holds: a change to a key, the transport or a field no vector sets is yours to notice.

The prerelease number (`mise run bump 0.2.0-alpha.N+1`) goes up when the release is cut, together with any wire revision change since the last release, so two releases never share a number across a wire break. A change that keeps the wire compatible needs neither.

## Freeze a wire protocol

The real-time protocol (`rlmesh.session.v2`, `[protocols."rlmesh-realtime-v1"]` in `registry.toml`) is two files in one package. `pair.proto` holds every message that a client and a served env or model send each other, and the types the robot session shares with them. `session.proto` imports it and holds the rest of the robot session. The 0.2.0 release freezes `pair.proto`, the file the entry's `freezes` names. The robot session stays provisional: it may add to a shared type, never break one. Anything in `pair.proto` is permanent once frozen, so delete dead messages and values before.

The pair runs on Zenoh, so the freeze also covers Zenoh's own protocol, its link password included, at the version `Cargo.toml` pins (1.10.1). After 0.2.0, move Zenoh only to a release that still links with that one: a peer it cannot link with fails below our version check, with no message that names the cause.

Freeze in the commit of the stable release itself. A release candidate or a later commit cannot: the check refuses a `frozen_in` that is neither tagged nor the version being released. In that commit:

1. Run `mise run bump 0.2.0`, so the tree is at the version the freeze names.
2. Add `frozen_in = "v0.2.0"` to the entry.
3. Run `python tools/policy/protocol_baseline.py regen rlmesh-realtime-v1` to snapshot `pair.proto` in `crates/rlmesh-protocol/baselines/rlmesh-realtime-v1`.
4. Run `mise run check`, commit, and release with `release.py 0.2.0`, which finds the tree bumped and tags this commit. From then on `check:policy` keeps `pair.proto` byte-identical to the baseline and compares each tree with the last stable release. The release commit itself has none to compare with yet, so there it only checks the baseline.

The entry's `pins` freeze with the file. They hold what the proto cannot show: the pair's byte vectors, its handshake and the table a Gym env's spaces become parts by (`crates/rlmesh-protocol/tests/vectors/gym_parts.txt`; the rule for a later table is in `crates/rlmesh/src/lockstep/part_roles.rs`). Add a new pair vector file to `pins`.

## Change a frozen protocol

One rule holds from the freeze on: **what the last stable release shipped may be added to, never changed or removed.** The last one is the one with the highest version, wherever it was tagged, so a 0.2.1 made after 0.3.0 must hold what 0.3.0 added. That release's own registry says what it froze, so an addition is protected from the first stable release that has it, and a line dropped from `pins`, or the whole entry, fails. An addition that only a prerelease had may still change.

Additive changes are allowed: new fields, new messages, new enum values where an older peer ignores them or safely refuses them (the compatibility table in `crates/rlmesh-protocol/src/wire/version.rs` names which), and new feature strings. Breaking changes are not; a breaking change is a new generation on new keys. `check:policy` runs two checks on a frozen protocol:

- `protocol_baseline.py verify` fails on any difference between `pair.proto` and its stored baseline, so no edit to it lands unseen, additive or not. A change to `session.proto` alone passes; its vectors decide whether it needs a new `WIRE_REVISION`.
- `verify` also compares each of the `pins`, and the entry itself, with the last stable release. A new line, or a new key of a JSON file, passes; a changed, moved or removed one fails, so regenerating a vector cannot hide a changed encoding.
- `protocol_baseline.py breaking` runs `buf breaking` on `pair.proto` (its `FILE` rules) against the same release. It fails on a removed or renumbered field, a changed type or a renamed message.

To land an addition, in one change:

1. Edit the proto.
2. Run `python tools/policy/protocol_baseline.py breaking`. If it fails, the change is not allowed on a frozen protocol.
3. Retake the baseline on purpose: `python tools/policy/protocol_baseline.py regen rlmesh-realtime-v1`.
4. Add byte vectors for what the addition encodes (`RLMESH_REGENERATE_WIRE_VECTORS=1 cargo nextest run -p rlmesh-protocol -E 'test(codec::)'`). No existing line changes.

## Tag scheme

Each release gets one unscoped annotated tag, `vX.Y.Z`. The old `rust/v*` and `python/v*` tags are history. Do not add more.

## Wheels

RLMesh publishes wheels only. Do not build or upload an sdist. Wheel builds depend on the host. `mise run release:python:wheels` builds the half its host can, and CI gives each Linux job one target of it (`mise run release:python:wheels linux-musl-arm`):

- macOS builds the macOS arm64 and x86_64 wheels.
- Linux builds the Linux and Windows wheels. The Windows wheels cross-build through maturin's embedded cargo-xwin. Like the other Windows cross-builds, they archive and link with the pinned Rust toolchain's `llvm-tools` and `rust-lld` (`tools/dev/xwin-env.sh`). The host supplies only `clang`.

The release jobs compile from source, with no compiler cache. They download their few tools anew and check them against `mise.lock` (`tools/release/install-tools.sh`). The one thing they take from a cache is the unpacked Windows SDK that CI on `main` keeps. `tools/release/windows_sdk.py` compares it with `tools/release/windows-sdk.sha256`, and drops one that differs, so that the build downloads it from Microsoft. After such a warning, build the Windows wheels locally, check that `python tools/release/windows_sdk.py --print` gives the digest that the warning names, and commit it.

`python python/tools/check_python_wheels.py python/dist` checks the ABI and platform tags and the payload. Release validation rejects plain `linux_*` tags, since uploadable Linux wheels use `manylinux` or `musllinux`. The publish job validates license payloads (`tools/release/check_release_artifact_licenses.py`) over the merged wheel matrix and freshly packaged crates before anything uploads.

## Publish order

The publish job runs in this order:

1. It uploads the wheels to PyPI.
2. When the repository variable `RLMESH_PUBLISH_CRATES` is `1`, it runs `release.py --publish-crates`. That publishes every workspace crate without `publish = false`, in dependency order, which `python tools/registry.py publish-order` prints. Otherwise it skips the crates with a notice.
3. It cuts the GitHub Release with `release.py --github-release`.

crates.io allows trusted publishing only for a crate that already exists. So publish a new crate once by hand with a token, configure its trusted publisher, and only then set `RLMESH_PUBLISH_CRATES` to `1`. `cargo publish` waits for each crate to appear in the index before the next one builds, so the ordered run is safe to leave unattended.

## What 0.2 publishes

0.2 publishes the Python wheels to PyPI and, once `RLMESH_PUBLISH_CRATES` is `1`, those Rust crates to crates.io. Every release also gets a GitHub Release, built from its tag and curated changelog, with no assets attached.

0.2 does not publish the C and C++ library, the C# and Unity packages, the Unreal plugin, the ESP32 board library or the npm package. CI tests the C# and JavaScript bindings only on pull requests that change their files, and the Unity integration only together with C#. It does not build or test the ESP32 integration unless someone starts the `Boards` workflow.

`release.py --github-release` marks a prerelease (`-alpha.N`, `-beta.N`, `-rc.N`) with `--prerelease`, so it stays out of "Latest". A final `X.Y.Z` becomes Latest.

**Re-run failed jobs only**, so the successful builders keep their artifacts. If a successful builder must be replaced after publishing began, stop and plan a new version instead of rebuilding the release in place.

## Signed macOS CLI in the wheels

On a tag, `wheels-macos` builds a universal `rlmesh` (`mise run release:cli:macos`) and signs it as `dev.rlmesh.cli` with the Developer ID identity and hardened runtime (`tools/release/release-macos-sign.sh`). The macOS wheels then carry its thinned slice as `rlmesh/_bin/rlmesh`, and `rlmesh`, `rlmeshd`, `docker-credential-rlmesh` and `python -m rlmesh` exec it. The CLI then runs as the signed binary rather than as the Python interpreter. Its code identity is that signature's designated requirement (identifier plus team), which stays the same across upgrades.

`docker-credential-rlmesh` and `rlmeshd` are the same binary under another name: `rlmesh` dispatches on `argv[0]`.

Signing needs these repository secrets:

| Secret                            | Contents                                                             |
| --------------------------------- | -------------------------------------------------------------------- |
| `APPLE_DEVELOPER_ID_P12`          | The base64-encoded Developer ID Application `.p12`.                  |
| `APPLE_DEVELOPER_ID_P12_PASSWORD` | Its import password.                                                 |
| `APPLE_TEAM_ID`                   | The team ID in the `Developer ID Application: … (TEAM_ID)` identity. |

The CLI is signed, not notarized. Gatekeeper checks notarization only for quarantined files, pip and uv do not quarantine what they install, and a bare Mach-O cannot carry a stapled ticket.

On a tag, a missing certificate secret fails signing. The repository variable `RLMESH_ALLOW_UNSIGNED_MACOS=true` lets the tag through anyway. The workflow then warns, ad-hoc signs and ships macOS wheels with no binary. Published versions are immutable, so remove the variable before the next release.

The script writes the key file with mode 0600, imports it into a temporary keychain and signs with `codesign --options runtime --timestamp`. A final `always()` step deletes the keychain and the key file. Apple's `security` CLI takes the keychain passwords in argv, which is acceptable only on the ephemeral release runners. Never enable shell tracing, echo a credential, or run this flow on a shared host.

## Post-publish smoke

```bash
python -m venv /tmp/rlmesh-smoke
/tmp/rlmesh-smoke/bin/python -m pip install "rlmesh==VERSION"  # the version just published
/tmp/rlmesh-smoke/bin/python -c "import rlmesh; print(rlmesh.__version__)"
```

## Publish the docs

The published user documentation is at [rlmesh.dev/docs](https://rlmesh.dev/docs/). Generate the Python API reference from the release tag with `uv run rlmesh-api-surface docs-api-surface --output-dir <dir>` so it describes the released package.

The Rust, C, and C++ API references are early access and come from the same extractor: `uv run rlmesh-api-surface docs-api-surface --language rust|c|cpp --output-dir <dir>`. Rust documents the `rlmesh` facade crate from rustdoc JSON, running `cargo rustdoc` itself. C and C++ parse `rlmesh.h` and `rlmesh.hpp` with libclang, one page per `---- section ----` divider. Each snapshot carries the `access` label and summary from `[api.<language>]` in `registry.toml`, and the extractor warns about every undocumented item.

The C++ reference uses C++20. Header extraction finds the system include paths through `CC` or `CXX`, which default to `cc` and `c++`. Pick a compiler whose standard-library headers the pinned libclang can parse.

## Recovery

- A bad crates.io or PyPI publish cannot be deleted, only yanked. Yank it and ship a fixed patch release.
- If the seal gate blocks the release, the edition metadata does not match the version. Rerun `mise run bump X.Y.Z` and review `registry.toml`, or keep the release a pre-release.
