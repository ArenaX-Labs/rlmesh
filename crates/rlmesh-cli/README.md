# rlmesh-cli

The `rlmesh` command-line tool for [RLMesh](https://github.com/ArenaX-Labs/rlmesh), a rollout runtime that runs any model against any environment. It signs you in, keeps named profiles, reaches the registry and inspects what you distribute.

This crate publishes the `rlmesh` binary and is also embedded in the Python package as the `python -m rlmesh` entrypoint; macOS wheels run the signed standalone binary they bundle instead. Named profiles keep platform configuration separate, and each profile's credentials are stored in a file only you can read.

## Installation

The Python package includes the `rlmesh` command:

```bash
pip install --pre rlmesh
```

The 0.2 pre-releases do not publish this crate to crates.io. To build the command from a release tag, install `protoc` and run:

```bash
cargo install --git https://github.com/ArenaX-Labs/rlmesh --tag <release tag> rlmesh-cli
```

## Commands

```bash
# Sign in with the browser-based device flow
rlmesh login

# Inspect the current session (exits nonzero unless signed in and verified)
rlmesh whoami

# A fresh access token for scripts
curl -H "Authorization: Bearer $(rlmesh token)" https://api.rlmesh.dev/v1/evaluations

# Register the rlmesh credential helper for the platform registry
rlmesh registry login

# Build each variant declared in ./rlmesh.toml and publish them as one version
rlmesh registry publish ns/pi0:v3 --dry-run

# Or publish per-variant images built elsewhere (CUDA, ROCm, JAX builds)
rlmesh registry publish ns/pi0:v3 ns/pi0:v3-cuda12 ns/pi0:v3-rocm6 ns/pi0:v3-jax --dry-run

# List and switch between platform profiles and organizations
rlmesh profile list
rlmesh profile use <name>
rlmesh org list
rlmesh org switch <org_id>

# Submit and watch evaluations
rlmesh eval submit request.json --wait
rlmesh eval list --status running

# Catch packaging and contract mistakes before building and pushing an image
rlmesh check my_pkg:Policy
docker build -t my-model:latest .
rlmesh check-image my-model:latest

# Custom entrypoint (not `python -m rlmesh.serve`)? Bake the describe label
# from inside the built image, never on the host: the envelope records the
# machine it ran on, and the platform fails one generated off linux.
docker build --label "$(docker run --rm --entrypoint rlmesh my-model:latest describe my_pkg:Policy --label)" -t my-model:latest .

# Inspect the installed CLI distribution
rlmesh version
```

Run `rlmesh --help` or `rlmesh <command> --help` for the complete command reference.

`rlmesh registry login` registers the bundled `docker-credential-rlmesh` helper for the platform's registry host, so docker requests a fresh short-lived token from the CLI on every pull and push instead of storing a static password. `rlmesh registry publish` assembles per-variant images into one OCI image index, a version whose children are compute variants: those declared in `rlmesh.toml`, which it builds with `docker buildx build` and labels from the file, or already-pushed images. It checks each child's `dev.rlmesh.package` variant block by the platform's rules, and that variant and row keys are unique, all children serve the same kind, and each is a linux image. Then it pushes the index with `docker buildx imagetools create`, refusing without `--force` to move an existing version tag to a different index or to push over one it cannot read, and leaving a tag that already holds the same index untouched. See [Compute variants](https://rlmesh.dev/docs/managed/compute-variants/).

`rlmesh check` runs the Python describe on a class and fails on what the platform would refuse (a model without a `spec`, an env without `tags`, a spec that does not resolve); `rlmesh check-image` reads `docker image inspect` and checks the serve command, the exposed port, the platform, the rlmesh labels, the compute variant (declared in the package label, or inferred from the image's CUDA/ROCm markers), and whether the image's rlmesh shares a workflow edition with the target platform. Both print three buckets, failed, warnings, and not checked, and exit 1 only on a failure. `rlmesh describe --label` prints the `dev.rlmesh.describe` label for an image with a custom entrypoint, and is meant to run inside that image (`docker run --rm --entrypoint rlmesh IMAGE describe ... --label`), since the envelope carries the OS, architecture, package versions, editions, and env spaces of wherever it ran and the platform fails a label made on a Mac; a plain `python -m rlmesh.serve` image needs no label.

The access token is reused until it nears expiry and refreshed under a per-profile lock, so scripts and parallel docker pushes never race for the single-use refresh token. `RLMESH_API_KEY` (with `RLMESH_PLATFORM_URL`) drives `token`, `eval`, and `whoami` without a browser sign-in. The [CLI reference](https://github.com/ArenaX-Labs/rlmesh/blob/main/docs/reference/cli.md) lists every command, the files the CLI keeps, and what a platform must serve.

## Status

The crate's Rust API is internal, with no stability promise. The CLI command surface is in beta. See the [compatibility policy](https://rlmesh.dev/docs/releases/compatibility/).

## Links

- Project: https://github.com/ArenaX-Labs/rlmesh
- Documentation: https://rlmesh.dev/docs/
- API docs: https://docs.rs/rlmesh-cli

## License

Licensed under either of Apache License, Version 2.0 or the MIT license, at your option. See [LICENSE-APACHE](https://github.com/ArenaX-Labs/rlmesh/blob/main/LICENSE-APACHE) and [LICENSE-MIT](https://github.com/ArenaX-Labs/rlmesh/blob/main/LICENSE-MIT).
