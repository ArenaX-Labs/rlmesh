# RLMesh C API

RLMesh is a rollout runtime that runs any model against any environment, across processes, languages and machines. `rlmesh.h` is its C API, a C11 header over the `rlmesh_capi` library. For C++, use [`rlmesh.hpp`](../../cpp/README.md).

The C API is **Experimental**, and the 0.2 releases do not publish it, so build it from source.

## Build from source

From a checkout of this repository, with Rust and `protoc` installed:

```bash
cargo build -p rlmesh-capi --release
```

This writes `target/release/librlmesh_capi.so` and `.a`. Include `crates/rlmesh-capi/include` and link `-lrlmesh_capi`. For a package with CMake and pkg-config files, run `mise run release:cpp:package`. It writes the package under `target/capi-pkg/`.

## Examples

| Example                                   | What it shows                                                    |
| ----------------------------------------- | ---------------------------------------------------------------- |
| [`c_env.c`](../../examples/c/c_env.c)     | An environment written in C, bound to a server that describes it |
| [`c_model.c`](../../examples/c/c_model.c) | A model written in C, run against an environment at an address   |

`mise run test:cpp` builds and runs both, compiles the headers as C11, C++98, C++17 and C++20, and runs the Gymnasium gate against Python. `mise run test:cpp:package` builds the package and a consumer against it.

## Links

- C guide: https://rlmesh.dev/docs/languages/c/
- API reference: https://rlmesh.dev/api/c/
- Documentation: https://rlmesh.dev/docs/
- C++ API: [cpp/README.md](../../cpp/README.md)
