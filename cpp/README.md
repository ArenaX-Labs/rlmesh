# RLMesh C++ API

RLMesh is a rollout runtime that runs any model against any environment, across processes, languages and machines. `rlmesh.hpp` is its C++ API, a header-only C++17 wrapper over the [C API](../crates/rlmesh-capi/README.md) with RAII handles and exceptions. It needs C++17 and exceptions. The examples use C++20, which lets you name the fields of an options struct.

The C++ API is **Experimental**. It changes together with the C API it wraps. The 0.2 releases do not publish it, so build it from source.

## Build from source

`rlmesh.hpp` includes `rlmesh.h` and links the same library. A release package has both in one `include/`; in this repository they are `cpp/include` and `crates/rlmesh-capi/include`. Build the library as in [the C guide](../crates/rlmesh-capi/README.md#build-from-source), then compile:

```bash
cargo build -p rlmesh-capi --release
c++ -std=c++20 -I crates/rlmesh-capi/include -I cpp/include examples/cpp/cpp_model.cpp \
  -L target/release -lrlmesh_capi -Wl,-rpath,"$PWD/target/release" -lpthread -ldl -lm -o cpp_model
```

## Serve an environment

An environment is a class with two spaces, `reset` and `step`. [`cpp_env.cpp`](../examples/cpp/cpp_env.cpp) serves a point that must reach the origin:

```cpp
// A point that must reach the origin, served to models at an address.
#include <cmath>
#include <iostream>
#include <random>
#include <rlmesh.hpp>

using namespace rlmesh;

class PointReach {
  std::mt19937 random_;
  std::vector<float> position_;
  int steps_ = 0;

 public:
  spaces::Space observation_space() const { return spaces::Box(-INFINITY, INFINITY, {3}); }
  spaces::Space action_space() const { return spaces::Box(-1, 1, {3}); }

  ResetResult reset(std::optional<int64_t> seed, const InfoDict&) {
    if (seed) random_.seed(static_cast<uint32_t>(*seed));
    std::uniform_real_distribution<float> start(-1, 1);
    position_ = {start(random_), start(random_), start(random_)};
    steps_ = 0;
    return {Tensor(position_)};
  }

  StepResult step(const Value& action) {
    const auto move = action.to_vector<float>();
    for (size_t i = 0; i < 3; ++i) position_[i] += 0.1f * move[i];
    const float distance = std::hypot(position_[0], position_[1], position_[2]);
    return {.observation = Tensor(position_),
            .reward = -distance,
            .terminated = distance < 0.01f,
            .truncated = ++steps_ == 100};
  }
};

int main(int argc, char** argv) try {
  EnvServer server(PointReach{}, {.address = argc > 1 ? argv[1] : "localhost:7447/env"});
  std::cout << "serving " << server.address() << std::endl;
  server.serve();
} catch (const std::exception& error) {
  std::cerr << error.what() << "\n";
  return 1;
}
```

`reset` and `step` run one at a time. An environment can also define `id()`, `metadata()`, `render_mode()`, `render()` and `close()`. RLMesh finds them by name, so there is no base class.

An observation of several parts is a dict space and a dict value:

```cpp
spaces::Dict({{"position", spaces::Box(-1, 1, {3})}, {"holding", spaces::Discrete(2)}});
Value::dict({{"position", Tensor(position_)}, {"holding", 1}});
```

Read one back with `observation["position"]`, and print one with `std::cout << observation`.

To serve several copies at one address, each stepped on its own thread, pass a function that makes one and how many you want:

```cpp
EnvServer server([] { return PointReach{}; }, 8, {.address = "localhost:7447/env"});
```

Two things an environment can tell RLMesh about itself:

| What                 | How                                                                                                           |
| -------------------- | ------------------------------------------------------------------------------------------------------------- |
| An episode succeeded | Put a bool under `"success"` in the info of its last step. `RunResult::success_rate()` counts them.           |
| Its step rate        | Return `{{ENV_TICK_HZ_KEY, 20}}` from `metadata()`. A run's clock then turns times such as 100 ms into steps. |

## Run a model

A model is a callable from an observation to an action. [`cpp_model.cpp`](../examples/cpp/cpp_model.cpp) runs one for three seeded episodes:

```cpp
// A model that moves a point to the origin, run against an env at an address.
#include <algorithm>
#include <iostream>
#include <rlmesh.hpp>

using namespace rlmesh;

int main(int argc, char** argv) try {
  Model model([](const Value& position) {
    auto move = position.to_vector<float>();
    for (float& x : move) x = std::clamp(-10 * x, -1.0f, 1.0f);
    return Tensor(move);
  });

  const RunResult result =
      model.run(argc > 1 ? argv[1] : "localhost:7447/env", {.seeds = {7, 8, 9}});
  for (const auto& episode : result.episodes)
    std::cout << "seed " << *episode.seed << ": " << episode.steps << " steps, reward "
              << episode.reward << "\n";
} catch (const std::exception& error) {
  std::cerr << error.what() << "\n";
  return 1;
}
```

A class with a `predict` method works too. Give it `predict_chunk(const Value&, uint32_t horizon)`, alone or beside `predict`, to return several actions at once, as a list or as a tensor with one row for each action. A run can replan less often than every step only for a model that has it. Either method can take a `const PredictContext&` last, with the episode's id and seed.

`model.serve("localhost:7448/reach")` serves the model instead, and `Model::from_address("localhost:7448/reach")` runs it from another program.

## Set options

Options are plain structs. In C++20, name the fields. In C++17, assign them:

```cpp
// C++20
auto result = model.run(address, {.episodes = 10, .clock = {.replan_every = 4}});

// C++17
rlmesh::RunOptions options;
options.episodes = 10;
options.clock.replan_every = 4;
auto result = model.run(address, options);
```

Times take `std::chrono` durations, such as `.max_episode = std::chrono::seconds(30)`.

## Watch a run

Override what you need of `RunHooks`. A hook ends an episode by throwing `EndEpisode`, and the whole run by throwing `StopRun`:

```cpp
struct Watch : rlmesh::RunHooks {
  void on_step(const rlmesh::StepEvent& event) override {
    if (event.reward < -10) throw rlmesh::EndEpisode("too far away");
  }
  void on_episode_end(const rlmesh::EpisodeResult& episode) override {
    std::cout << episode << "\n";
  }
};

Watch watch;
auto result = model.run(address, {.episodes = 10, .hooks = &watch});
```

An episode ended this way counts as truncated, and its `end_reason` holds the text.

## Step an environment yourself

`RemoteEnv` connects to a served environment, whatever language it is written in:

```cpp
rlmesh::RemoteEnv env({.address = "localhost:7447/env"});
auto [observation, info] = env.reset(7);
auto [next, reward, terminated, truncated, step_info] = env.step(env.action_space().sample());
```

## Connect any model to any environment

Tags say what each part of an environment's observation and action means. A spec says what a model reads and writes. RLMesh compares the two and converts images, rotations and ranges between them:

```cpp
using namespace rlmesh::adapters;

const EnvTags tags({{"camera", ImageTag{.role = IMAGE_PRIMARY}},
                    {"eef_pos", StateTag{.role = EEF_POS, .frame = Frame::RobotBase}},
                    {"task", TextTag{.role = INSTRUCTION}}},
                   {.components = {{.role = ACTION_DELTA_POS, .dim = 3},
                                   {.role = ACTION_GRIPPER, .dim = 1, .range = Range{-1, 1}}}});
rlmesh::EnvServer server(MyEnv{}, {.address = "localhost:7447/env", .tags = tags});

const ModelSpec spec({{"image", Image{.role = IMAGE_PRIMARY, .height = 224, .width = 224, .fit = {FitMode::Pad}}},
                      {"state", State{.components = {{.role = EEF_POS}}, .pad_to = 8}},
                      {"prompt", Text{.role = INSTRUCTION}}},
                     {.components = {{.role = ACTION_DELTA_POS, .dim = 3},
                                     {.role = ACTION_GRIPPER, .dim = 1, .range = Range{0, 1}}}});
rlmesh::Model model(my_policy, {.spec = spec});
```

A mistake throws `ValueError` and names the field, such as ``observation.eef_pos: missing field `role` ``. In C++17, write the first fields in order and assign the rest: `Actuator gripper{ACTION_GRIPPER, 1}; gripper.range = Range{-1, 1};`.

## Errors

| Exception                         | When it is thrown                                                                            |
| --------------------------------- | -------------------------------------------------------------------------------------------- |
| `ValueError`                      | A value is wrong, such as an option out of range.                                            |
| `TypeError`                       | A value has the wrong type, such as an `int32` action read as `float`.                       |
| `ConnectionError`, `TimeoutError` | The other side cannot be reached, or does not answer in time.                                |
| `EnvironmentException`            | The environment's own code failed.                                                           |
| `ModelException`                  | The model's own code failed.                                                                 |
| `ext::CancelledError`             | You pressed Ctrl-C during a run. A program with its own `SIGINT` handler keeps that instead. |

An exception from your environment reaches the program that steps it, with its message. Throw `RecoverableEnvironmentException` to fail one request and keep the environment usable. `serve()` returns when you press Ctrl-C.

## Links

- C++ guide: https://rlmesh.dev/docs/languages/cpp/
- API reference: https://rlmesh.dev/api/cpp/
- Documentation: https://rlmesh.dev/docs/
- C API: [crates/rlmesh-capi/README.md](../crates/rlmesh-capi/README.md)
