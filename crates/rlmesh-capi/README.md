# RLMesh C API

RLMesh connects models to environments and robots, on one machine or over the network. `rlmesh.h` is its C API, a C11 header over the `rlmesh_capi` library. For C++, use [`rlmesh.hpp`](../../cpp/README.md).

The C API is **Experimental**. The 0.2 releases do not publish it, so build it from source. Its ABI generation is 6 in development. The first release that publishes it ships ABI 7.

## Build from source

From a checkout of this repository (needs Rust and `protoc`):

```bash
cargo build -p rlmesh-capi --release   # target/release/librlmesh_capi.{so,a}
cc -std=c11 -I crates/rlmesh-capi/include examples/c/c_env.c \
  -L target/release -lrlmesh_capi -Wl,-rpath,"$PWD/target/release" -lpthread -ldl -lm -o c_env
```

`mise run release:cpp:package` assembles a local package with CMake and pkg-config metadata under `target/capi-pkg/`.

## Example

[`examples/c/c_env.c`](../../examples/c/c_env.c), the program the build above compiles, makes an env with one step per episode. It binds a server for the env, prints the server's describe envelope and exits.

```c
#include <rlmesh.h>
#include <stdio.h>
static RLMeshStatus reset(void* u, const int64_t* seed, const RLMeshValue* options,
                          RLMeshValue** obs, RLMeshValue** info) {
  (void)u;
  (void)seed;
  (void)options;
  (void)info;
  return rlmesh_value_int(0, obs);
}
static RLMeshStatus step(void* u, const RLMeshValue* action, RLMeshValue** obs, double* reward,
                         bool* term, bool* trunc, RLMeshValue** info) {
  (void)u;
  (void)action;
  (void)reward;
  (void)trunc;
  (void)info;
  *term = true;
  return rlmesh_value_int(0, obs);
}
int main(void) {
  RLMeshSpace* space = NULL;
  if (rlmesh_discrete_new(2, NULL, &space) != RLMESH_OK) return 1;
  RLMeshEnvVtable vt = RLMESH_ENV_VTABLE_INIT;
  vt.reset = reset;
  vt.step = step;
  RLMeshEnvAttributes attrs = RLMESH_ENV_ATTRIBUTES_INIT;
  attrs.observation_space = space;
  attrs.action_space = space;
  attrs.id = "CExample-v0";
  RLMeshEnv* env = NULL;
  if (rlmesh_env_new(&vt, NULL, &attrs, &env) != RLMESH_OK) return 1;
  RLMeshExtEnvServerOptions ext = RLMESH_EXT_ENV_SERVER_OPTIONS_INIT;
  RLMeshEnvServerOptions options = RLMESH_ENV_SERVER_OPTIONS_INIT;
  options.ext = &ext;
  RLMeshEnvServer* server = NULL;
  RLMeshStatus status = rlmesh_env_server_new(&env, 1, &options, &server);
  if (status == RLMESH_OK) {
    RLMeshBytes description = {NULL, 0, 0};
    status = rlmesh_ext_env_server_describe_json(server, &description);
    if (status == RLMESH_OK) printf("%.*s\n", (int)description.len, (const char*)description.data);
    rlmesh_bytes_free(description);
  }
  if (status != RLMESH_OK) fprintf(stderr, "%s\n", rlmesh_last_error_message());
  rlmesh_env_server_free(server);
  rlmesh_env_free(env);
  rlmesh_space_free(space);
  return status == RLMESH_OK ? 0 : 1;
}
```

[`examples/c/`](../../examples/c) holds more programs, all built and run by `mise run test:cpp`.

To tag an env for model adapters, parse the tags with `rlmesh_env_tags_from_json` and set the result as `RLMeshEnvServerOptions.tags`, or as `RLMeshEnvFactoryAttributes.tags` for a factory. [Env tags](../../docs/specs/env_tags.v1.md) is the grammar of that JSON.

## Development

- `mise run dev:heavy -- mise run test:cpp` compiles the headers as C11, C++98, C++17 and C++20, builds and runs every example, and runs the Gymnasium gate against Python.
- `mise run test:cpp:package` builds the package, then builds `examples/consumer` against it through pkg-config, `find_package` and FetchContent.
- `mise run fmt:cpp` formats the headers and examples.

## Links

- C guide: https://rlmesh.dev/docs/languages/c/
- API reference: https://rlmesh.dev/api/c/
- Documentation: https://rlmesh.dev/docs/
- C++ API: [cpp/README.md](../../cpp/README.md)
