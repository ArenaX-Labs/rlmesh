# RLMesh library

Unpack an RLMesh C/C++ package here, so this folder holds `include/`, `lib/` and, on Windows, `bin/`:

- Windows: `rlmesh-<version>-x86_64-pc-windows-msvc.tar.gz`
- Linux: `rlmesh-<version>-x86_64-unknown-linux-gnu.tar.gz`

`mise run release:cpp:package` builds them into `target/capi-pkg/` of an RLMesh checkout, with `--target windows` for Windows. Strip the archive's top-level folder, for example `tar -xzf rlmesh-<version>-<platform>.tar.gz --strip-components=1`.
