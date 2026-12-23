# RLMesh C API

RLMesh is a rollout runtime that runs any model against any environment, across processes, languages and machines. `rlmesh.h` is its C API, a C11 header over the `rlmesh_capi` library. For C++, use [`rlmesh.hpp`](../../cpp/README.md).

The C API is **Experimental**, and the 0.2 releases do not publish it, so build it from source.

## Build from source

From a checkout of this repository, with Rust and `protoc` installed:

```bash
cargo build -p rlmesh-capi --release
```

This writes `target/release/librlmesh_capi.so` and `.a`. Then compile:

```bash
cc -std=c11 -I crates/rlmesh-capi/include examples/c/c_model.c \
  -L target/release -lrlmesh_capi -Wl,-rpath,"$PWD/target/release" -lm -o c_model
```

For a package with CMake and pkg-config files, run `mise run release:cpp:package`. It writes the package under `target/capi-pkg/`.

## Serve an environment

An environment is a table of callbacks and a pointer to your state. [`c_env.c`](../../examples/c/c_env.c) serves a point that must reach the origin:

```c
/* A point that must reach the origin, served to models at an address. */
#include <math.h>
#include <rlmesh.h>
#include <stdio.h>
#include <stdlib.h>

static const int64_t SHAPE[] = {3};

typedef struct PointReach {
  float position[3];
  int steps;
} PointReach;

static RLMeshStatus reset(void* self, const int64_t* seed, const RLMeshValue* options,
                          RLMeshValue** observation, RLMeshValue** info) {
  PointReach* env = self;
  (void)options, (void)info;
  if (seed) srand((unsigned)*seed);
  for (int i = 0; i < 3; ++i) env->position[i] = 2 * (rand() / (double)RAND_MAX) - 1;
  env->steps = 0;
  return rlmesh_value_array(env->position, RLMESH_DTYPE_FLOAT32, SHAPE, 1, observation);
}

static RLMeshStatus step(void* self, const RLMeshValue* action, RLMeshValue** observation,
                         double* reward, bool* terminated, bool* truncated, RLMeshValue** info) {
  PointReach* env = self;
  (void)info;
  float move[3];
  RLMeshStatus status = rlmesh_value_read_array(action, RLMESH_DTYPE_FLOAT32, move, 3);
  if (status) return status;

  double squared = 0;
  for (int i = 0; i < 3; ++i) {
    env->position[i] += 0.1f * move[i];
    squared += env->position[i] * env->position[i];
  }
  *reward = -sqrt(squared);
  *terminated = *reward > -0.01;
  *truncated = ++env->steps == 100;
  return rlmesh_value_array(env->position, RLMESH_DTYPE_FLOAT32, SHAPE, 1, observation);
}

int main(int argc, char** argv) {
  PointReach point = {0};
  RLMeshSpace *position = NULL, *move = NULL;
  RLMeshEnv* env = NULL;
  RLMeshEnvServer* server = NULL;

  RLMeshEnvVtable callbacks = RLMESH_ENV_VTABLE_INIT;
  callbacks.reset = reset;
  callbacks.step = step;
  RLMeshEnvAttributes attributes = RLMESH_ENV_ATTRIBUTES_INIT;
  RLMeshEnvServerOptions options = RLMESH_ENV_SERVER_OPTIONS_INIT;
  options.address = argc > 1 ? argv[1] : "localhost:7447/env";

  RLMeshStatus status = rlmesh_box_new(rlmesh_bound_float(-INFINITY), rlmesh_bound_float(INFINITY),
                                       SHAPE, 1, NULL, &position);
  if (!status)
    status = rlmesh_box_new(rlmesh_bound_float(-1), rlmesh_bound_float(1), SHAPE, 1, NULL, &move);
  attributes.observation_space = position;
  attributes.action_space = move;
  if (!status) status = rlmesh_env_new(&callbacks, &point, &attributes, &env);
  if (!status) status = rlmesh_env_server_new(&env, 1, &options, &server);
  if (!status) status = rlmesh_env_server_serve(server);
  if (status && status != RLMESH_ERR_CANCELLED)
    fprintf(stderr, "%s\n", rlmesh_last_error_message());

  rlmesh_env_server_free(server);
  rlmesh_env_free(env);
  rlmesh_space_free(move);
  rlmesh_space_free(position);
  return status && status != RLMESH_ERR_CANCELLED;
}
```

An observation of several parts is a dict space and a dict value. The dict copies its parts, so free them:

```c
static RLMeshStatus observe(const Robot* robot, RLMeshValue** observation) {
  const RLMeshStr keys[] = {rlmesh_str("position"), rlmesh_str("holding")};
  RLMeshValue* parts[2] = {NULL};
  RLMeshStatus status = rlmesh_value_array(robot->position, RLMESH_DTYPE_FLOAT32, SHAPE, 1, &parts[0]);
  if (!status) status = rlmesh_value_int(robot->holding, &parts[1]);
  if (!status) status = rlmesh_value_dict(keys, parts, 2, observation);
  for (int i = 0; i < 2; ++i) rlmesh_value_free(parts[i]);
  return status;
}
```

## Run a model

A model is a `predict` callback. [`c_model.c`](../../examples/c/c_model.c) runs one for three seeded episodes:

```c
/* A model that moves a point to the origin, run against an env at an address. */
#include <math.h>
#include <rlmesh.h>
#include <stdio.h>

static RLMeshStatus predict(void* self, const RLMeshValue* position,
                            const RLMeshPredictContext* context, RLMeshValue** action) {
  (void)self, (void)context;
  const int64_t shape[] = {3};
  float move[3];
  RLMeshStatus status = rlmesh_value_read_array(position, RLMESH_DTYPE_FLOAT32, move, 3);
  if (status) return status;
  for (int i = 0; i < 3; ++i) move[i] = fminf(fmaxf(-10 * move[i], -1), 1);
  return rlmesh_value_array(move, RLMESH_DTYPE_FLOAT32, shape, 1, action);
}

int main(int argc, char** argv) {
  const char* address = argc > 1 ? argv[1] : "localhost:7447/env";
  const int64_t seeds[] = {7, 8, 9};
  RLMeshModel* model = NULL;
  RLMeshRunResult* result = NULL;

  RLMeshModelVtable callbacks = RLMESH_MODEL_VTABLE_INIT;
  callbacks.predict = predict;
  RLMeshRunOptions options = RLMESH_RUN_OPTIONS_INIT;
  options.seeds = seeds;
  options.seeds_len = 3;

  RLMeshStatus status = rlmesh_model_new(&callbacks, NULL, NULL, &model);
  if (!status)
    status =
        rlmesh_run(rlmesh_model_target(model), rlmesh_address_target(address), &options, &result);
  if (status) fprintf(stderr, "%s\n", rlmesh_last_error_message());

  for (size_t i = 0; i < rlmesh_run_result_episodes_len(result); ++i) {
    RLMeshEpisodeResult episode = RLMESH_EPISODE_RESULT_INIT;
    rlmesh_run_result_episodes_get(result, i, &episode);
    printf("seed %lld: %lld steps, reward %g\n", (long long)episode.seed, (long long)episode.steps,
           episode.reward);
  }
  rlmesh_run_result_free(result);
  rlmesh_model_free(model);
  return status != RLMESH_OK;
}
```

## Say more about an environment

| What                    | How                                                                                                                                                                                                  |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| An episode succeeded    | Write a dict to `info` with a bool under `"success"`. `rlmesh_run_result_success_rate` counts them.                                                                                                  |
| Its step rate           | Set `attributes.metadata` to a dict with `RLMESH_ENV_TICK_HZ_KEY`. A run's clock then turns seconds into steps.                                                                                      |
| Several actions at once | Set the model's `predict_chunk`, alone or beside `predict`, and write a list of actions or a tensor with one row for each. A run can replan less often than every step only for a model that has it. |

## Rules

| Rule      | What to do                                                                                                                                                                                                                                                                                  |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Structs   | Start every options struct and vtable from its `_INIT` macro, then set fields. A number other than 0 needs no `has_` flag. Pass `NULL` for options you do not need.                                                                                                                         |
| Handles   | Free what a function writes to an `out` pointer, unless its type is `const`: then it is borrowed. Every `_free` accepts `NULL`.                                                                                                                                                             |
| Callbacks | Write an owned value to each `out` pointer. RLMesh frees it. The values passed in are borrowed for the call.                                                                                                                                                                                |
| Errors    | A function that returns nonzero left a message in `rlmesh_last_error_message()`. In a callback, return the status of the call that failed and its message goes along. For an error of your own, call `rlmesh_callback_set_error` and return `RLMESH_ERR_ENVIRONMENT` or `RLMESH_ERR_MODEL`. |
| Threads   | A served environment runs on a library thread, or on yours in `rlmesh_env_server_serve`. An environment that you pass to a run directly also runs on your thread. A model always runs on a library thread.                                                                                  |

## Connect any model to any environment

Tags say what each part of an environment's observation and action means. A spec says what a model reads and writes. RLMesh compares the two and converts images, rotations and ranges between them:

```c
/* at file scope */
static const RLMeshEnvTagsDesc TAGS = {
    .struct_size = sizeof(RLMeshEnvTagsDesc),
    .observation = RLMESH_DICT(
        {"camera", RLMESH_IMAGE_TAG(.role = RLMESH_ADAPTERS_IMAGE_PRIMARY)},
        {"eef_pos", RLMESH_STATE_TAG(.role = RLMESH_ADAPTERS_EEF_POS, .frame = RLMESH_FRAME_ROBOT_BASE)},
        {"task", RLMESH_TEXT_TAG(.role = RLMESH_ADAPTERS_INSTRUCTION)}),
    .action = RLMESH_ACTUATORS(
        RLMESH_ACTUATOR(.role = RLMESH_ADAPTERS_ACTION_DELTA_POS, .dim = 3),
        RLMESH_ACTUATOR(.role = RLMESH_ADAPTERS_ACTION_GRIPPER, .dim = 1, .range = RLMESH_RANGE(-1, 1))),
};
static const RLMeshModelSpecDesc SPEC = {
    .struct_size = sizeof(RLMeshModelSpecDesc),
    .input = RLMESH_DICT(
        {"image", RLMESH_IMAGE(.role = RLMESH_ADAPTERS_IMAGE_PRIMARY, .height = 224, .width = 224,
                               .fit = {RLMESH_FIT_PAD})},
        {"state", RLMESH_STATE(.components = RLMESH_STATE_PARTS(
                                   RLMESH_STATE_PART(.role = RLMESH_ADAPTERS_EEF_POS)),
                               .pad_to = 8)},
        {"prompt", RLMESH_TEXT(.role = RLMESH_ADAPTERS_INSTRUCTION)}),
    .output = RLMESH_ACTUATORS(
        RLMESH_ACTUATOR(.role = RLMESH_ADAPTERS_ACTION_DELTA_POS, .dim = 3),
        RLMESH_ACTUATOR(.role = RLMESH_ADAPTERS_ACTION_GRIPPER, .dim = 1, .range = RLMESH_RANGE(0, 1))),
};

/* in a function */
RLMeshEnvTags* tags = NULL;
RLMeshModelSpec* spec = NULL;
rlmesh_env_tags_new(&TAGS, &tags);    /* set as the env server's options.tags */
rlmesh_model_spec_new(&SPEC, &spec);  /* set as the model's vtable.spec */
```

A mistake is named by its path, such as ``observation.eef_pos: missing field `role` ``.

## Links

- C guide: https://rlmesh.dev/docs/languages/c/
- API reference: https://rlmesh.dev/api/c/
- Documentation: https://rlmesh.dev/docs/
- C++ API: [cpp/README.md](../../cpp/README.md)
