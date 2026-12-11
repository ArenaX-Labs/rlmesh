# Release Process

RLMesh is versioned, gated, and tagged from a maintainer's machine; pushing the tag hands off to CI (`.github/workflows/release.yml`), which builds the wheel matrix on Linux and macOS runners and publishes the Python wheels to PyPI and, when switched on, the Rust crates to crates.io. SemVer is the source of truth (`Cargo.toml [workspace.package].version`); the PEP 440 spelling for PyPI is derived from it. The version rules are in [versions and channels](#versions-and-channels).

The mechanical steps are scripted. You still own the changelog prose and the version number. The one irreversible action, pushing the tag, never runs without you asking.

## One-command flow

```bash
# Curate the changelog first (see below), then:
python scripts/release.py X.Y.Z --dry-run   # bump + full gate; no commit, tag, or publish
python scripts/release.py X.Y.Z             # also commit and tag vX.Y.Z (does NOT push)
git push origin HEAD --tags                 # you push; CI does the rest
```

The gate is `mise run release:check`. Among its steps, `test:sandbox:docker --require` runs `SandboxEnv` and `SandboxModel` against real containers built from the release's wheel (see [testing](testing.md#sandbox-docker-gate)); it is required, so run the release from a machine with a Docker daemon. A failure there blocks the release like any other.

`release.py` refuses to proceed if the working tree is dirty, the `vX.Y.Z` tag already exists, the changelog still has `<!-- DRAFT -->` markers, or there is no `## [X.Y.Z]` changelog section.

The tag push triggers the release workflow: Linux/Windows wheels build on a Linux runner and macOS wheels on a macOS runner (each system-tested against the built artifacts), then a publish job validates the assembled 14-wheel matrix and publishes to PyPI (and to crates.io when switched on, see [publish order](#publish-order)) through trusted publishing, then creates the GitHub Release with the curated release notes. Retry failed jobs only, preserving successful builder artifacts (see [what 0.2 publishes](#what-02-publishes)). Registry pushes skip existing package versions. In 0.2 the GitHub Release has no native distribution assets.

## Prerequisites

- Nothing local: no publish tokens. crates.io and PyPI authenticate via OIDC trusted publishing scoped to `release.yml` and the `release` GitHub environment; the GitHub Release uses the workflow's own token.
- One-time registry setup: a trusted publisher configured on the PyPI `rlmesh` project and on each of the nine published `rlmesh*` crates (repository `ArenaX-Labs/rlmesh`, workflow `release.yml`, environment `release`), plus the `release` environment created in the repository settings (add required reviewers there if you want a manual approval gate before publish).
- Break-glass local publish, from the tagged commit: no single host builds the full wheel matrix anymore, so first assemble `python/rlmesh/dist` from the release run's artifacts (`gh run download <run-id> -p 'wheels-*'`, then move the `.whl` files in) or build each half on its own host without re-running `release:python:prepare` in between (it wipes dist). Then `python scripts/release.py X.Y.Z --publish-crates` (needs `CARGO_REGISTRY_TOKEN`) and `--github-release` (needs `gh` auth); wheels would need a manual `twine upload`.

## Curate the changelog

The changelog is hand-written.

1. `mise run changelog:draft` appends draft bullets under `## [Unreleased]` in `CHANGELOG.md`, one per `feat`, `fix`, `perf` and `refactor` commit since the last `v*` tag, each marked `<!-- DRAFT -->`. Other commit types are skipped.
2. Rewrite each bullet in your own words, drop internal-only changes, and group them under the Keep a Changelog sections. **Delete every `<!-- DRAFT -->` marker** — the release driver refuses to ship while any remain.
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

Every crate declares a `rust-version` equal to the Rust toolchain pinned in `mise.toml`, and `policy:check` fails when they differ. The minimum Rust version moves with that toolchain.

## Bump the version

`release.py` runs this for you, or run it alone:

```bash
mise run bump X.Y.Z
```

It rewrites every manifest and install snippet and the release status, runs `cargo update` and `uv lock`, then `policy:check` — the backstop that fails loudly if any version-bearing spot was missed. A version bump never changes the workflow edition. A stable release seals a provisional current edition in `rlmesh.toml` with `sealed_in` and `spec_sha256`. See [workflow editions](editions/index.md).

**Before 0.2.0, a push that breaks the session wire bumps `WIRE_REVISION`.** Until 0.2.0 freezes the realtime protocol, any change that stops a build from talking to the previous one (an encoding, a key, the transport) bumps `WIRE_REVISION` in `crates/rlmesh-session-core/src/wire/version.rs` in the same push, with a line in its `REVISIONS` naming what changed, so two builds that cannot talk refuse each other by name instead of timing out. The prerelease number (`mise run bump 0.2.0-alpha.N+1`) is bumped when the release is cut, together with any wire revision change since the last release, so two releases never share a number across a wire break. A change that keeps the wire compatible needs neither.

## Freeze a wire protocol

The real-time session protocol (`rlmesh.session.v2`, `[protocols."rlmesh-realtime-v1"]` in `rlmesh.toml`) is provisional until the 0.2.0 release freezes it. Anything in `session.proto` then is permanent, so delete dead messages and values before. In the release commit:

1. Set its `status = "frozen"` and `frozen_in = "v0.2.0"`.
2. Run `mise run protocol:baseline-regen rlmesh-realtime-v1` to snapshot `crates/rlmesh-session-core/baselines/rlmesh-realtime-v1`.
3. Run `mise run check`. From then on `protocol:baseline-verify` keeps the live tree byte-identical to the baseline, and `protocol:breaking` checks it against the tag. The byte goldens (`crates/rlmesh-session-core/tests/vectors/wire`) already catch any change to an encoding.

## Tag scheme

One unscoped annotated tag per release: `vX.Y.Z`. The legacy `rust/v*` and `python/v*` tags are history — do not add more.

## Wheels

RLMesh publishes wheels only; do not build or upload an sdist. Wheel builds are host-specific, and CI runs both halves in parallel:

- macOS (`mise run release:python:wheels:macos`) builds the macOS arm64 and x86_64 wheels.
- Linux (`mise run release:python:wheels:linux`) builds the Linux and Windows subset. The Windows wheels cross-build through maturin's embedded cargo-xwin and, like the other Windows cross-builds, archive and link with the pinned Rust toolchain's `llvm-tools` and `rust-lld` (`scripts/xwin-env.sh`); the host supplies only `clang`.

`python scripts/check_python_wheels.py python/rlmesh/dist` validates ABI/platform tags and payload contents. Release validation rejects plain `linux_*` tags; uploadable Linux wheels use `manylinux` or `musllinux`. The publish job validates license payloads (`release:artifacts:licenses`) over the merged wheel matrix and freshly packaged crates before anything uploads.

## Publish order

The publish job uploads the wheels to PyPI first. When the `RLMESH_PUBLISH_CRATES` repository variable is `1`, it then runs `release.py --publish-crates`, which publishes the crates in dependency order (`rlmesh-spaces`, `rlmesh-proto`, `rlmesh-tether`, `rlmesh-session-core`, `rlmesh-adapters`, `rlmesh-session`, `rlmesh-cockpit`, `rlmesh`, `rlmesh-cli`); otherwise it skips them with a notice. Last, it cuts the GitHub Release via `release.py --github-release`. Trusted publishing on crates.io can be configured only for a crate that already exists, so a crate never published before is published once by hand with a token, its trusted publisher configured, and only then is `RLMESH_PUBLISH_CRATES` set to `1`. `cargo publish` waits for each crate to appear in the index before the next one builds, so the ordered run is safe to leave unattended.

## What 0.2 publishes

0.2 publishes the Python wheels to PyPI and, once `RLMESH_PUBLISH_CRATES` is `1`, the nine Rust crates above to crates.io. Every release also gets a GitHub Release, built from its tag and curated changelog, with no assets attached.

0.2 does not publish the C and C++ library, the C# and Unity packages, the Unreal plugin, the ESP32 board library or the npm package. The C/C++ and ESP32 release steps stay in `release.yml` behind `if: false`. CI does not build or test the C#, Unity, Node or browser bindings.

`release.py --github-release` marks a prerelease (`-alpha.N`, `-beta.N`, `-rc.N`) with `--prerelease`, so it stays out of "Latest". A final `X.Y.Z` becomes Latest.

**Re-run failed jobs only**, so the successful builders keep their artifacts. If a successful builder must be replaced after publishing began, stop and plan a new version instead of rebuilding the release in place.

## Signed macOS CLI in the wheels

On a tag, `wheels-macos` builds a universal `rlmesh` (`mise run release:cli:macos`, with the cockpit) and signs it as `dev.rlmesh.cli` with the Developer ID identity and hardened runtime (`scripts/release-macos-sign.sh`). The macOS wheels then carry its thinned slice as `rlmesh/_bin/rlmesh`, and `rlmesh`, `rlmeshd`, `docker-credential-rlmesh` and `python -m rlmesh` exec it. The process that touches the Keychain is then the signed binary rather than the Python interpreter. Keychain approvals attach to that signature's designated requirement (identifier plus team), so they survive upgrades.

`docker-credential-rlmesh` and `rlmeshd` are the same binary under another name: `rlmesh` dispatches on `argv[0]`.

Signing needs these repository secrets:

| Secret                                          | Contents                                                             |
| ----------------------------------------------- | -------------------------------------------------------------------- |
| `APPLE_DEVELOPER_ID_P12`                        | The base64-encoded Developer ID Application `.p12`.                  |
| `APPLE_DEVELOPER_ID_P12_PASSWORD`               | Its import password.                                                 |
| `APPLE_TEAM_ID`                                 | The team ID in the `Developer ID Application: … (TEAM_ID)` identity. |
| `APPLE_NOTARY_KEY`                              | Optional. The App Store Connect `.p8` contents.                      |
| `APPLE_NOTARY_KEY_ID`, `APPLE_NOTARY_ISSUER_ID` | Optional. The matching API identifiers.                              |

Notarization runs when all three `APPLE_NOTARY_*` secrets are set, and a partial set fails the tag. Gatekeeper checks notarization only for quarantined files, pip and uv do not quarantine what they install, and a bare Mach-O cannot carry a stapled ticket. The notarization result is uploaded as the `macos-cli-notarization` artifact.

On a tag, a missing certificate secret fails signing. The repository variable `RLMESH_ALLOW_UNSIGNED_MACOS=true` lets the tag through: the workflow warns, ad-hoc signs, skips notarization, and the macOS wheels carry no binary. Published versions are immutable, so remove the variable before the next release.

The script writes the key files with mode 0600, imports them into a temporary keychain and signs with `codesign --options runtime --timestamp`. A final `always()` step deletes the keychain and the key files. Apple's `security` CLI takes the keychain passwords in argv, which is acceptable only on the ephemeral release runners. Never enable shell tracing, echo a credential, or run this flow on a shared host.

## Post-publish smoke

```bash
python -m venv /tmp/rlmesh-smoke
/tmp/rlmesh-smoke/bin/python -m pip install "rlmesh==VERSION"  # the version just published
/tmp/rlmesh-smoke/bin/python -c "import rlmesh; print(rlmesh.__version__)"
```

## Publish the docs

The published user documentation is at [rlmesh.dev/docs](https://rlmesh.dev/docs/). Generate the Python API reference from the release tag with `uv run rlmesh-api-surface docs-api-surface --output-dir <dir>` so it describes the released package.

The Rust, C, and C++ API references are early access and come from the same extractor: `uv run rlmesh-api-surface docs-api-surface --language rust|c|cpp --output-dir <dir>`. Rust documents the `rlmesh` facade crate from rustdoc JSON (it runs `cargo rustdoc` itself); C and C++ parse `rlmesh.h` and `rlmesh.hpp` with libclang, one page per `---- section ----` divider. Each snapshot carries the `access` label and summary from `[api_surface.<language>]` in `rlmesh.toml`, and the extractor warns about every undocumented item.

The C++ reference uses C++20. Header extraction discovers system include paths through `CC` or `CXX` (defaulting to `cc` or `c++`); select a compiler whose standard-library headers the pinned libclang can parse.

## Recovery

- A bad crates.io or PyPI publish cannot be deleted, only yanked. Yank it and ship a fixed patch release.
- If the seal gate blocks the release, the edition metadata does not match the version: rerun `mise run bump X.Y.Z` and review `rlmesh.toml`, or keep the release a pre-release.
