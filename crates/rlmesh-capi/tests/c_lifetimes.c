/* Objects freed where a program may well free them: in their own callback, and at exit. */
#include <rlmesh.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition)                                                                      \
  do {                                                                                        \
    if (!(condition)) {                                                                       \
      const char* error = rlmesh_last_error_message();                                        \
      fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #condition, error ? error : ""); \
      _Exit(1);                                                                               \
    }                                                                                         \
  } while (0)

typedef struct World {
  RLMeshEnv* env;
  RLMeshVectorEnv* vector_env;
  RLMeshEnvServer* server;
  RLMeshBinding* binding;
  RLMeshModel* model;
  RLMeshRunHooks* hooks;
  bool free_in_step, read_wrong_type;
  int closes, frees;
} World;

static RLMeshStatus reset(void* self, const int64_t* seed, const RLMeshValue* options,
                          RLMeshValue** observation, RLMeshValue** info) {
  (void)self, (void)seed, (void)options, (void)info;
  return rlmesh_value_int(0, observation);
}
static RLMeshStatus step(void* self, const RLMeshValue* action, RLMeshValue** observation,
                         double* reward, bool* terminated, bool* truncated, RLMeshValue** info) {
  World* world = self;
  (void)reward, (void)terminated, (void)info;
  if (world->free_in_step) {
    rlmesh_env_server_free(world->server);
    world->server = NULL;
    rlmesh_binding_free(world->binding);
    world->binding = NULL;
  }
  if (world->read_wrong_type) {
    bool flag;
    const RLMeshStatus failed = rlmesh_value_as_bool(action, &flag);
    CHECK(rlmesh_value_int(0, observation) == RLMESH_OK); /* cleanup keeps the message */
    return failed;
  }
  *truncated = true;
  return rlmesh_value_int(0, observation);
}
static RLMeshStatus close_and_free(void* self) {
  World* world = self;
  ++world->closes;
  rlmesh_env_free(world->env);
  world->env = NULL;
  rlmesh_vector_env_free(world->vector_env);
  world->vector_env = NULL;
  return RLMESH_OK;
}
static void count_free(void* self) { ++((World*)self)->frees; }
static RLMeshStatus vector_reset(void* self, const int64_t* seed, size_t seed_len,
                                 const RLMeshValue* options, RLMeshValue** observation,
                                 RLMeshValue** info) {
  (void)seed_len;
  return reset(self, seed, options, observation, info);
}

static RLMeshSpace* two(void) {
  RLMeshSpace* space = NULL;
  CHECK(rlmesh_discrete_new(2, NULL, &space) == RLMESH_OK);
  return space;
}
static RLMeshEnv* make_env(World* world, bool closes) {
  RLMeshSpace* space = two();
  RLMeshEnvVtable callbacks = RLMESH_ENV_VTABLE_INIT;
  callbacks.reset = reset;
  callbacks.step = step;
  if (closes) callbacks.close = close_and_free;
  callbacks.free_user_data = count_free;
  RLMeshEnvAttributes attributes = RLMESH_ENV_ATTRIBUTES_INIT;
  attributes.observation_space = space;
  attributes.action_space = space;
  RLMeshEnv* env = NULL;
  CHECK(rlmesh_env_new(&callbacks, world, &attributes, &env) == RLMESH_OK);
  rlmesh_space_free(space);
  return env;
}
static RLMeshEnvServer* serve(RLMeshEnv* env) {
  RLMeshEnvServerOptions options = RLMESH_ENV_SERVER_OPTIONS_INIT;
  options.address = "127.0.0.1:0/env";
  RLMeshEnvServer* server = NULL;
  CHECK(rlmesh_env_server_new(&env, 1, &options, &server) == RLMESH_OK);
  CHECK(rlmesh_env_server_start(server) == RLMESH_OK);
  return server;
}

static void envs_freed_by_their_close(void) {
  World world = {0};
  world.env = make_env(&world, true);
  CHECK(rlmesh_env_close(world.env) == RLMESH_OK);
  CHECK(world.closes == 1 && world.frees == 1);

  RLMeshSpace* space = two();
  RLMeshVectorEnvVtable callbacks = RLMESH_VECTOR_ENV_VTABLE_INIT;
  callbacks.reset = vector_reset;
  callbacks.step = step;
  callbacks.close = close_and_free;
  callbacks.free_user_data = count_free;
  RLMeshVectorEnvAttributes attributes = RLMESH_VECTOR_ENV_ATTRIBUTES_INIT;
  attributes.single_observation_space = space;
  attributes.single_action_space = space;
  attributes.num_envs = 2;
  CHECK(rlmesh_vector_env_new(&callbacks, &world, &attributes, &world.vector_env) == RLMESH_OK);
  rlmesh_space_free(space);
  CHECK(rlmesh_vector_env_close(world.vector_env) == RLMESH_OK);
  CHECK(world.closes == 2 && world.frees == 2);
}

static void a_binding_freed_by_its_step(void) {
  World world = {0};
  world.env = make_env(&world, false);
  world.free_in_step = true;
  CHECK(rlmesh_bind(RLMESH_RANDOM_SAMPLE, rlmesh_env_target(world.env), NULL, &world.binding) ==
        RLMESH_OK);
  RLMeshValue *observation = NULL, *info = NULL;
  CHECK(rlmesh_binding_reset(world.binding, NULL, NULL, &observation, &info) == RLMESH_OK);
  rlmesh_value_free(observation);
  rlmesh_value_free(info);
  double reward;
  bool terminated, truncated;
  CHECK(rlmesh_binding_step(world.binding, NULL, &observation, &reward, &terminated, &truncated,
                            &info) == RLMESH_OK);
  CHECK(!world.binding && truncated);
  rlmesh_value_free(observation);
  rlmesh_value_free(info);
  rlmesh_env_free(world.env);
  CHECK(world.frees == 1);
}

static RLMeshStatus predict(void* self, const RLMeshValue* observation,
                            const RLMeshPredictContext* context, RLMeshValue** action) {
  World* world = self;
  (void)observation, (void)context;
  rlmesh_model_free(world->model);
  world->model = NULL;
  return rlmesh_value_int(0, action);
}
static RLMeshStatus on_step(void* self, const RLMeshStepEvent* event, RLMeshFlow* flow) {
  World* world = self;
  (void)event, (void)flow;
  rlmesh_run_hooks_free(world->hooks);
  world->hooks = NULL;
  rlmesh_env_free(world->env);
  world->env = NULL;
  rlmesh_env_server_free(world->server);
  world->server = NULL;
  return RLMESH_OK;
}

/* A run and a binding go on with a model, hooks and an env that their callbacks free. */
static void everything_freed_by_its_callbacks(void) {
  for (int how = 0; how < 4; ++how) {
    static World worlds[4];
    World* world = &worlds[how];
    RLMeshModelVtable policy = RLMESH_MODEL_VTABLE_INIT;
    policy.predict = predict;
    policy.free_user_data = count_free;
    CHECK(rlmesh_model_new(&policy, world, NULL, &world->model) == RLMESH_OK);
    RLMeshRunHooksVtable watch = RLMESH_RUN_HOOKS_VTABLE_INIT;
    watch.on_step = on_step;
    watch.free_user_data = count_free;
    CHECK(rlmesh_run_hooks_new(&watch, world, &world->hooks) == RLMESH_OK);
    world->env = make_env(world, false);
    if (how / 2) world->server = serve(world->env);
    const RLMeshEnvTarget env =
        how / 2 ? rlmesh_env_server_target(world->server) : rlmesh_env_target(world->env);
    if (how % 2) {
      RLMeshRunOptions options = RLMESH_RUN_OPTIONS_INIT;
      options.hooks = world->hooks;
      RLMeshRunResult* result = NULL;
      CHECK(rlmesh_run(rlmesh_model_target(world->model), env, &options, &result) == RLMESH_OK);
      CHECK(rlmesh_run_result_total_steps(result) == 1);
      rlmesh_run_result_free(result);
    } else {
      RLMeshBindOptions options = RLMESH_BIND_OPTIONS_INIT;
      options.hooks = world->hooks;
      RLMeshBinding* binding = NULL;
      CHECK(rlmesh_bind(rlmesh_model_target(world->model), env, &options, &binding) == RLMESH_OK);
      RLMeshValue *observation = NULL, *info = NULL;
      CHECK(rlmesh_binding_reset(binding, NULL, NULL, &observation, &info) == RLMESH_OK);
      rlmesh_value_free(observation);
      rlmesh_value_free(info);
      double reward;
      bool terminated, truncated;
      CHECK(rlmesh_binding_step(binding, NULL, &observation, &reward, &terminated, &truncated,
                                &info) == RLMESH_OK);
      rlmesh_value_free(observation);
      rlmesh_value_free(info);
      rlmesh_binding_free(binding);
    }
    CHECK(!world->model && !world->hooks && !world->env && !world->server);
    CHECK(world->frees == 3);
  }
}

static void a_server_freed_by_its_step(void) {
  static World world; /* the release may still be under way when this returns */
  RLMeshEnv* env = make_env(&world, false);
  world.server = serve(env);
  RLMeshRemoteEnvOptions options = RLMESH_REMOTE_ENV_OPTIONS_INIT;
  RLMeshBytes address = {0};
  CHECK(rlmesh_env_server_address(world.server, &address) == RLMESH_OK);
  char text[256];
  snprintf(text, sizeof text, "%.*s", (int)address.len, (const char*)address.data);
  rlmesh_bytes_free(address);
  options.address = text;
  RLMeshRemoteEnv* remote = NULL;
  CHECK(rlmesh_remote_env_new(&options, &remote) == RLMESH_OK);
  RLMeshValue *observation = NULL, *info = NULL, *action = NULL;
  CHECK(rlmesh_remote_env_reset(remote, NULL, NULL, &observation, &info) == RLMESH_OK);
  rlmesh_value_free(observation);
  rlmesh_value_free(info);
  world.free_in_step = true;
  CHECK(rlmesh_value_int(0, &action) == RLMESH_OK);
  double reward;
  bool terminated, truncated;
  /* The step may answer or be cut off: it must return. */
  if (rlmesh_remote_env_step(remote, action, &observation, &reward, &terminated, &truncated,
                             &info) == RLMESH_OK) {
    rlmesh_value_free(observation);
    rlmesh_value_free(info);
  }
  CHECK(!world.server);
  rlmesh_value_free(action);
  rlmesh_remote_env_free(remote);
  rlmesh_env_free(env);
}

static void a_failed_calls_message_survives_cleanup(void) {
  World world = {0};
  world.env = make_env(&world, false);
  world.read_wrong_type = true;
  RLMeshRunResult* result = NULL;
  CHECK(rlmesh_run(RLMESH_RANDOM_SAMPLE, rlmesh_env_target(world.env), NULL, &result) ==
        RLMESH_ERR_ENVIRONMENT);
  CHECK(strstr(rlmesh_last_error_message(), "expected a bool value, got int"));
  rlmesh_env_free(world.env);
}

static World exiting;
static void release_at_exit(void) {
  RLMeshValue* text = NULL;
  bool flag;
  CHECK(rlmesh_value_text(rlmesh_str("late"), &text) == RLMESH_OK);
  CHECK(rlmesh_value_as_bool(text, &flag) == RLMESH_ERR_TYPE);
  CHECK(strcmp(rlmesh_last_error_message(), "expected a bool value, got str") == 0);
  rlmesh_value_free(text);
  rlmesh_env_server_free(exiting.server);
  rlmesh_env_free(exiting.env);
  CHECK(exiting.frees == 1);
  puts("c_lifetimes OK");
  fflush(stdout);
}

int main(void) {
  envs_freed_by_their_close();
  a_binding_freed_by_its_step();
  everything_freed_by_its_callbacks();
  a_server_freed_by_its_step();
  a_failed_calls_message_survives_cleanup();
  CHECK(atexit(release_at_exit) == 0);
  exiting.env = make_env(&exiting, false);
  exiting.server = serve(exiting.env);
  return 0;
}
