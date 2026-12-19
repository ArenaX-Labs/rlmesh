# RLMesh C++ API

RLMesh is a rollout runtime that runs any model against any environment, across processes, languages and machines. `rlmesh.hpp` is its C++ API, a header-only C++17 wrapper over the [C API](../crates/rlmesh-capi/README.md) with RAII handles and exceptions. It needs C++17 and exceptions, and is tested at C++17 and C++20.

The C++ API is **Experimental**. It changes together with the C API it wraps. The 0.2 releases do not publish it, so build it from source.

## Build from source

`rlmesh.hpp` includes `rlmesh.h` and links the same library. A release package has both in one `include/`; in this repository they are `cpp/include` and `crates/rlmesh-capi/include`. Build the library as in [the C guide](../crates/rlmesh-capi/README.md#build-from-source), then compile with C++17:

```bash
cargo build -p rlmesh-capi --release
c++ -std=c++17 -I crates/rlmesh-capi/include -I cpp/include examples/cpp/cpp_model.cpp \
  -L target/release -lrlmesh_capi -Wl,-rpath,"$PWD/target/release" -lpthread -ldl -lm -o cpp_model
```

## Example

[`examples/cpp/cpp_model.cpp`](../examples/cpp/cpp_model.cpp) runs a model that samples the env's action space for three seeded episodes. Pass it an env address, such as `./cpp_model 127.0.0.1:7447/env`:

```cpp
#include <cstdio>
#include <cstdlib>
#include <rlmesh.hpp>

int main(int argc, char** argv) try {
  const std::string address = argc > 1 ? argv[1] : "localhost:7447/env";
  const uint64_t episodes = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 3;
  auto action_space =
      rlmesh::RemoteEnv(rlmesh::RemoteEnvOptions{}.with_address(address)).action_space();
  rlmesh::Model model(
      [action_space](const rlmesh::Value&, const rlmesh::PredictContext& context) {
        std::printf("episode %.*s: predict %llu", static_cast<int>(context.episode_id.size()),
                    context.episode_id.data(),
                    static_cast<unsigned long long>(context.predict_index));
        if (context.predict_seed)
          std::printf(" seed %lld", static_cast<long long>(*context.predict_seed));
        std::puts("");
        return action_space.sample();
      },
      rlmesh::ModelOptions{}
          .with_spec(rlmesh::NO_ADAPTER)
          .with_on_episode_end([](std::string_view id) {
            std::printf("episode end: %.*s\n", static_cast<int>(id.size()), id.data());
          }));
  std::vector<int64_t> seeds;
  for (uint64_t i = 0; i < episodes; ++i) seeds.push_back(static_cast<int64_t>(7 + i));
  auto result =
      model.run(address, rlmesh::RunOptions{}.with_episodes(episodes).with_seeds(std::move(seeds)));
  std::printf("run report: episodes=%zu steps=%lld mean=%.1f\n", result.num_episodes(),
              static_cast<long long>(result.total_steps()), result.mean_reward());
  return 0;
} catch (const rlmesh::ext::CancelledError&) {
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
```

[`examples/cpp/`](../examples/cpp) holds more programs, all built and run by `mise run test:cpp`.

## Links

- C++ guide: https://rlmesh.dev/docs/languages/cpp/
- API reference: https://rlmesh.dev/api/cpp/
- Documentation: https://rlmesh.dev/docs/
- C API: [crates/rlmesh-capi/README.md](../crates/rlmesh-capi/README.md)
