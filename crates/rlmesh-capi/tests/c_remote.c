#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <rlmesh.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
static atomic_int failures;
#define CHECK(x)                                                                                \
  do {                                                                                          \
    if (!(x)) {                                                                                 \
      fprintf(stderr, "%s:%d: %s (%s)\n", __FILE__, __LINE__, #x, rlmesh_last_error_message()); \
      atomic_fetch_add(&failures, 1);                                                           \
    }                                                                                           \
  } while (0)
typedef struct State {
  atomic_int steps;
  RLMeshRemoteEnv* remote;
} State;
static RLMeshStatus reset(void* ud, const int64_t* seed, const RLMeshValue* options,
                          RLMeshValue** obs, RLMeshValue** info) {
  State* s = (State*)ud;
  (void)seed;
  (void)options;
  (void)info;
  if (s->remote) {
    CHECK(rlmesh_remote_env_close(s->remote) == RLMESH_ERR_RUNTIME);
    CHECK(rlmesh_value_kind(rlmesh_remote_env_metadata(s->remote)) == RLMESH_VALUE_DICT);
  }
  return rlmesh_value_int(0, obs);
}
static RLMeshStatus step(void* ud, const RLMeshValue* action, RLMeshValue** obs, double* reward,
                         bool* terminated, bool* truncated, RLMeshValue** info) {
  atomic_fetch_add(&((State*)ud)->steps, 1);
  (void)action;
  (void)info;
  *reward = 2;
  *terminated = true;
  *truncated = false;
  return rlmesh_value_int(1, obs);
}
static RLMeshStatus predict(void* ud, const RLMeshValue* obs, const RLMeshPredictContext* context,
                            RLMeshValue** out) {
  (void)ud;
  (void)obs;
  CHECK(context != NULL);
  return rlmesh_value_int(0, out);
}
typedef struct Serving {
  RLMeshModel* model;
  RLMeshExtCancelToken* cancel;
  char address[256];
  RLMeshStatus status;
} Serving;
static void* serve_model(void* arg) {
  Serving* s = (Serving*)arg;
  RLMeshModelServeOptions o = RLMESH_MODEL_SERVE_OPTIONS_INIT;
  o.cancel = s->cancel;
  s->status = rlmesh_model_serve(s->model, s->address, &o);
  return NULL;
}
static int ready_port(const char* path) {
  struct timespec poll = {0, 10000000};
  for (int tries = 0; tries < 3000; ++tries) {
    FILE* file = fopen(path, "r");
    if (file) {
      char body[1024];
      size_t got = fread(body, 1, sizeof(body) - 1, file);
      fclose(file);
      body[got] = '\0';
      const char* port = strstr(body, "\"port\":");
      if (port) return atoi(port + strlen("\"port\":"));
    }
    nanosleep(&poll, NULL);
  }
  return 0;
}
static char* text(RLMeshBytes bytes) {
  char* s = (char*)malloc(bytes.len + 1);
  memcpy(s, bytes.data, bytes.len);
  s[bytes.len] = 0;
  rlmesh_bytes_free(bytes);
  return s;
}
static void protection_reaches_the_connection(RLMeshEnv* env) {
  CHECK(setenv("RLMESH_PAIR_MIN_PROTECTION", "encrypted", 1) == 0);
  for (int encrypted = 0; encrypted < 2; ++encrypted) {
    RLMeshServeOptions serve = RLMESH_SERVE_OPTIONS_INIT;
    serve.has_protection = true;
    serve.protection = encrypted ? RLMESH_PROTECTION_ENCRYPTED : RLMESH_PROTECTION_INTEGRITY;
    RLMeshEnvServerOptions options = RLMESH_ENV_SERVER_OPTIONS_INIT;
    options.options = &serve;
    options.close_env_on_shutdown = false;
    RLMeshEnvServer* server = NULL;
    CHECK(rlmesh_env_server_new(&env, 1, &options, &server) == RLMESH_OK);
    CHECK(rlmesh_env_server_start(server) == RLMESH_OK);
    RLMeshBytes bytes = {NULL, 0, 0};
    CHECK(rlmesh_env_server_address(server, &bytes) == RLMESH_OK);
    char* address = text(bytes);
    const char* unknown[] = {"no-such-suite"};
    const char* classical[] = {"classical"};
    RLMeshRemoteEnvOptions dial = RLMESH_REMOTE_ENV_OPTIONS_INIT;
    dial.address = address;
    dial.suites = unknown;
    dial.suites_len = 1;
    RLMeshRemoteEnv* remote = NULL;
    CHECK(rlmesh_remote_env_new(&dial, &remote) == RLMESH_ERR_INVALID_ARGUMENT && !remote);
    dial.suites = classical;
    CHECK((rlmesh_remote_env_new(&dial, &remote) == RLMESH_OK) == (encrypted == 1));
    rlmesh_remote_env_free(remote);
    free(address);
    rlmesh_env_server_free(server);
  }
  CHECK(unsetenv("RLMESH_PAIR_MIN_PROTECTION") == 0);
  CHECK(strcmp(rlmesh_protection_str(RLMESH_PROTECTION_INTEGRITY), "integrity") == 0);
  CHECK(strcmp(rlmesh_protection_str(RLMESH_PROTECTION_ENCRYPTED), "encrypted") == 0);
  CHECK(rlmesh_protection_str(RLMESH_PROTECTION_INVALID) == NULL);
}
int main(void) {
  RLMeshRemoteEnv* remote = NULL;
  RLMeshRemoteVectorEnv* vector = NULL;
  RLMeshModel* served = NULL;
  CHECK(rlmesh_remote_env_new(NULL, &remote) == RLMESH_ERR_INVALID_ARGUMENT && remote == NULL);
  CHECK(rlmesh_model_from_address(NULL, NULL, &served) == RLMESH_ERR_INVALID_ARGUMENT && !served);
  CHECK(rlmesh_model_from_address("127.0.0.1:1", NULL, &served) == RLMESH_ERR_INVALID_ARGUMENT &&
        !served && strstr(rlmesh_last_error_message(), "participant address") != NULL);
  RLMeshRemoteEnvOptions eo = RLMESH_REMOTE_ENV_OPTIONS_INIT;
  eo.address = "tcp://127.0.0.1:1";
  eo.has_connect_timeout_seconds = true;
  eo.connect_timeout_seconds = NAN;
  CHECK(rlmesh_remote_env_new(&eo, &remote) == RLMESH_ERR_INVALID_ARGUMENT && remote == NULL);
  eo.connect_timeout_seconds = 0;
  CHECK(rlmesh_remote_env_new(&eo, &remote) == RLMESH_ERR_INVALID_ARGUMENT);
  RLMeshBytes bytes = {NULL, 0, 0};
  char* address = NULL;
  RLMeshDiscrete* space = NULL;
  CHECK(rlmesh_discrete_new(3, NULL, &space) == RLMESH_OK);
  RLMeshEnvVtable ev = RLMESH_ENV_VTABLE_INIT;
  ev.reset = reset;
  ev.step = step;
  RLMeshEnvAttributes attrs = RLMESH_ENV_ATTRIBUTES_INIT;
  attrs.observation_space = space;
  attrs.action_space = space;
  attrs.id = "C-Remote-v1";
  State state = {0, NULL};
  RLMeshEnv* env = NULL;
  CHECK(rlmesh_env_new(&ev, &state, &attrs, &env) == RLMESH_OK);
  RLMeshEnvServerOptions so = RLMESH_ENV_SERVER_OPTIONS_INIT;
  so.address = ":0/env";
  so.close_env_on_shutdown = false;
  RLMeshServeOptions serve = RLMESH_SERVE_OPTIONS_INIT;
  so.options = &serve;
  RLMeshEnvServer* server = NULL;
  CHECK(rlmesh_env_server_new(&env, 1, &so, &server) == RLMESH_OK);
  CHECK(rlmesh_env_server_start(server) == RLMESH_OK);
  CHECK(rlmesh_env_server_address(server, &bytes) == RLMESH_OK);
  address = text(bytes);
  eo.address = address;
  CHECK(rlmesh_remote_vector_env_new(&eo, &vector) == RLMESH_ERR_INVALID_ARGUMENT &&
        vector == NULL);
  CHECK(rlmesh_remote_env_new(&eo, &remote) == RLMESH_OK);
  state.remote = remote;
  const RLMeshSpace* cached = rlmesh_remote_env_observation_space(remote);
  CHECK(cached == rlmesh_remote_env_observation_space(remote));
  CHECK(rlmesh_env_contract_num_envs(rlmesh_remote_env_env_contract(remote)) == 1);
  bool has = true;
  RLMeshBytes untouched = {NULL, 43, 0};
  CHECK(rlmesh_remote_env_render_mode(remote, &has, &untouched) == RLMESH_OK && !has &&
        untouched.len == 43);
  RLMeshExtCancelToken* token = NULL;
  CHECK(rlmesh_remote_env_cancel_handle(remote, &token) == RLMESH_OK);
  rlmesh_ext_cancel_token_free(token);
  RLMeshValue *obs = NULL, *info = NULL, *action = NULL;
  CHECK(rlmesh_remote_env_reset(remote, NULL, NULL, &obs, &info) == RLMESH_OK);
  const RLMeshValue* ids = NULL;
  CHECK(rlmesh_value_dict_get(info, rlmesh_str("episode_ids"), &ids) == RLMESH_OK && ids);
  rlmesh_value_free(obs);
  rlmesh_value_free(info);
  CHECK(rlmesh_value_int(0, &action) == RLMESH_OK);
  double reward = 0;
  bool terminated = false, truncated = true;
  CHECK(rlmesh_remote_env_step(remote, action, &obs, &reward, &terminated, &truncated, &info) ==
            RLMESH_OK &&
        reward == 2 && terminated && !truncated);
  rlmesh_value_free(obs);
  rlmesh_value_free(info);
  CHECK(rlmesh_ext_cancel_token_new(&token) == RLMESH_OK);
  CHECK(rlmesh_ext_remote_env_reset(remote, NULL, NULL, token, &obs, &info) == RLMESH_OK);
  rlmesh_value_free(obs);
  rlmesh_value_free(info);
  CHECK(rlmesh_ext_cancel_token_cancel(token) == RLMESH_OK);
  CHECK(rlmesh_ext_remote_env_step(remote, action, NULL, &obs, &reward, &terminated, &truncated,
                                   &info) == RLMESH_OK);
  rlmesh_value_free(obs);
  rlmesh_value_free(info);
  CHECK(rlmesh_ext_remote_env_step(remote, action, token, &obs, &reward, &terminated, &truncated,
                                   &info) == RLMESH_ERR_CANCELLED);
  CHECK(rlmesh_ext_remote_env_step(remote, action, token, &obs, &reward, &terminated, &truncated,
                                   &info) == RLMESH_OK);
  rlmesh_value_free(obs);
  rlmesh_value_free(info);
  rlmesh_ext_cancel_token_free(token);
  CHECK(rlmesh_remote_env_render(remote, UINT64_MAX, &obs) == RLMESH_ERR_INVALID_ARGUMENT &&
        obs == NULL);
  CHECK(rlmesh_remote_env_reset(remote, NULL, NULL, &obs, &info) == RLMESH_OK);
  rlmesh_value_free(obs);
  rlmesh_value_free(info);
  CHECK(rlmesh_remote_env_close(remote) == RLMESH_OK);
  CHECK(rlmesh_remote_env_close(remote) == RLMESH_OK);
  CHECK(rlmesh_remote_env_reset(remote, NULL, NULL, &obs, &info) == RLMESH_ERR_RUNTIME &&
        obs == NULL && info == NULL);
  CHECK(cached == rlmesh_remote_env_observation_space(remote));
  state.remote = NULL;
  rlmesh_remote_env_free(remote);
  for (int i = 0; i < 100; ++i) {
    CHECK(rlmesh_remote_env_new(&eo, &remote) == RLMESH_OK);
    CHECK(rlmesh_remote_env_reset(remote, NULL, NULL, &obs, &info) == RLMESH_OK);
    rlmesh_value_free(obs);
    rlmesh_value_free(info);
    if (i % 2 == 0) CHECK(rlmesh_remote_env_close(remote) == RLMESH_OK);
    rlmesh_remote_env_free(remote);
  }
  RLMeshModelVtable mv = RLMESH_MODEL_VTABLE_INIT;
  mv.predict = predict;
  mv.context_corners = RLMESH_CORNER_PREDICT;
  mv.workflow_edition = rlmesh_current_workflow_edition();
  RLMeshModel* model = NULL;
  CHECK(rlmesh_model_new(&mv, NULL, NULL, &model) == RLMESH_OK);
  Serving work = {model, NULL, "127.0.0.1:0/policy", RLMESH_OK};
  CHECK(rlmesh_ext_cancel_token_new(&work.cancel) == RLMESH_OK);
  char ready[256];
  snprintf(ready, sizeof(ready), "%s/rlmesh-c-remote-%d.json",
           getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp", (int)getpid());
  CHECK(setenv("RLMESH_READY_FILE", ready, 1) == 0);
  pthread_t thread;
  CHECK(pthread_create(&thread, NULL, serve_model, &work) == 0);
  int port = ready_port(ready);
  CHECK(port > 0);
  CHECK(unsetenv("RLMESH_READY_FILE") == 0);
  char served_at[64];
  snprintf(served_at, sizeof(served_at), "127.0.0.1:%d/policy", port);
  const char* unknown[] = {"no-such-suite"};
  RLMeshRemoteModelOptions mo = RLMESH_REMOTE_MODEL_OPTIONS_INIT;
  mo.suites = unknown;
  mo.suites_len = 1;
  CHECK(rlmesh_model_from_address(served_at, &mo, &served) == RLMESH_ERR_INVALID_ARGUMENT &&
        !served);
  const char* classical[] = {"classical"};
  mo.suites = classical;
  CHECK(rlmesh_model_from_address(served_at, &mo, &served) == RLMESH_OK);
  RLMeshModel* clone = NULL;
  CHECK(rlmesh_model_clone(served, &clone) == RLMESH_OK);
  rlmesh_model_free(served);
  served = clone;
  CHECK(rlmesh_model_serve(served, ":0/again", NULL) == RLMESH_ERR_TYPE);
  RLMeshEnv* local = NULL;
  CHECK(rlmesh_env_new(&ev, &state, &attrs, &local) == RLMESH_OK);
  RLMeshRunResult* result = NULL;
  CHECK(rlmesh_model_run(served, rlmesh_env_target(local), NULL, &result) == RLMESH_OK);
  CHECK(rlmesh_run_result_num_episodes(result) == 1 && rlmesh_run_result_total_steps(result) == 1);
  rlmesh_run_result_free(result);
  result = NULL;
  RLMeshBinding* binding = NULL;
  CHECK(rlmesh_model_bind(served, rlmesh_env_target(local), NULL, &binding) == RLMESH_OK);
  CHECK(rlmesh_binding_reset(binding, NULL, NULL, &obs, &info) == RLMESH_OK);
  rlmesh_value_free(obs);
  rlmesh_value_free(info);
  CHECK(rlmesh_binding_step(binding, NULL, &obs, &reward, &terminated, &truncated, &info) ==
            RLMESH_OK &&
        reward == 2 && terminated);
  rlmesh_value_free(obs);
  rlmesh_value_free(info);
  CHECK(rlmesh_binding_close(binding) == RLMESH_OK);
  rlmesh_binding_free(binding);
  protection_reaches_the_connection(local);
  rlmesh_env_free(local);
  rlmesh_model_free(served);
  CHECK(rlmesh_ext_cancel_token_cancel(work.cancel) == RLMESH_OK);
  CHECK(pthread_join(thread, NULL) == 0);
  CHECK(work.status == RLMESH_ERR_CANCELLED);
  rlmesh_ext_cancel_token_free(work.cancel);
  rlmesh_model_free(model);
  free(address);
  CHECK(rlmesh_env_server_shutdown(server) == RLMESH_OK);
  rlmesh_env_server_free(server);
  State second = {0, NULL};
  RLMeshEnv* env2 = NULL;
  CHECK(rlmesh_env_new(&ev, &second, &attrs, &env2) == RLMESH_OK);
  RLMeshEnv* lanes[] = {env, env2};
  CHECK(rlmesh_env_server_new(lanes, 2, &so, &server) == RLMESH_OK);
  CHECK(rlmesh_env_server_start(server) == RLMESH_OK);
  CHECK(rlmesh_env_server_address(server, &bytes) == RLMESH_OK);
  address = text(bytes);
  eo.address = address;
  CHECK(rlmesh_remote_env_new(&eo, &remote) == RLMESH_ERR_INVALID_ARGUMENT && remote == NULL);
  CHECK(rlmesh_remote_vector_env_new(&eo, &vector) == RLMESH_OK);
  CHECK(rlmesh_remote_vector_env_num_envs(vector) == 2);
  CHECK(rlmesh_remote_vector_env_single_action_space(vector) ==
        rlmesh_remote_vector_env_action_space(vector));
  CHECK(rlmesh_remote_vector_env_reset(vector, NULL, 0, NULL, &obs, &info) == RLMESH_OK);
  rlmesh_value_free(obs);
  rlmesh_value_free(info);
  int64_t data[] = {0, 1};
  size_t shape[] = {2};
  RLMeshTensor* tensor = NULL;
  RLMeshValue* actions = NULL;
  CHECK(rlmesh_tensor_new(data, sizeof(data), shape, 1, RLMESH_DTYPE_INT64, &tensor) == RLMESH_OK);
  CHECK(rlmesh_value_tensor(tensor, &actions) == RLMESH_OK);
  rlmesh_tensor_free(tensor);
  double rewards[] = {-1, -1};
  bool terms[] = {false, false}, truncs[] = {true, true};
  size_t len = 99;
  obs = action;
  info = action;
  int before = atomic_load(&state.steps) + atomic_load(&second.steps);
  CHECK(rlmesh_remote_vector_env_step(vector, actions, &obs, rewards, terms, truncs, 1, &len,
                                      &info) == RLMESH_ERR_INVALID_ARGUMENT);
  CHECK(obs == action && info == action && len == 99 && rewards[0] == -1 &&
        before == atomic_load(&state.steps) + atomic_load(&second.steps));
  CHECK(rlmesh_remote_vector_env_step(vector, actions, &obs, rewards, terms, truncs, 2, &len,
                                      &info) == RLMESH_OK &&
        len == 2 && rewards[0] == 2 && rewards[1] == 2 && terms[0] && terms[1]);
  rlmesh_value_free(obs);
  rlmesh_value_free(info);
  CHECK(rlmesh_ext_cancel_token_new(&token) == RLMESH_OK);
  CHECK(rlmesh_ext_remote_vector_env_reset(vector, NULL, 0, NULL, token, &obs, &info) == RLMESH_OK);
  rlmesh_value_free(obs);
  rlmesh_value_free(info);
  CHECK(rlmesh_ext_cancel_token_cancel(token) == RLMESH_OK);
  obs = action;
  info = action;
  len = 77;
  CHECK(rlmesh_ext_remote_vector_env_step(vector, actions, token, &obs, rewards, terms, truncs, 1,
                                          &len, &info) == RLMESH_ERR_INVALID_ARGUMENT);
  CHECK(obs == action && info == action && len == 77);
  CHECK(rlmesh_ext_remote_vector_env_step(vector, actions, token, &obs, rewards, terms, truncs, 2,
                                          &len, &info) == RLMESH_ERR_CANCELLED);
  CHECK(rlmesh_ext_remote_vector_env_step(vector, actions, token, &obs, rewards, terms, truncs, 2,
                                          &len, &info) == RLMESH_OK);
  rlmesh_value_free(obs);
  rlmesh_value_free(info);
  RLMeshTensor* malformed_tensor = NULL;
  RLMeshValue* malformed = NULL;
  const size_t wrong_shape[] = {1};
  CHECK(rlmesh_tensor_new(data, sizeof(data[0]), wrong_shape, 1, RLMESH_DTYPE_INT64,
                          &malformed_tensor) == RLMESH_OK);
  CHECK(rlmesh_value_tensor(malformed_tensor, &malformed) == RLMESH_OK);
  rlmesh_tensor_free(malformed_tensor);
  RLMeshValue* wrong_width = malformed;
  RLMeshValue* fractional = NULL;
  CHECK(rlmesh_value_float(0.5, &fractional) == RLMESH_OK);
  const RLMeshValue* fractional_lanes[] = {fractional, fractional};
  CHECK(rlmesh_value_list(fractional_lanes, 2, &malformed) == RLMESH_OK);
  rlmesh_value_free(fractional);
  CHECK(rlmesh_ext_cancel_token_cancel(token) == RLMESH_OK);
  CHECK(rlmesh_ext_remote_vector_env_step(vector, wrong_width, token, &obs, rewards, terms, truncs,
                                          2, &len, &info) == RLMESH_ERR_TYPE);
  CHECK(rlmesh_ext_remote_vector_env_step(vector, malformed, token, &obs, rewards, terms, truncs, 2,
                                          &len, &info) == RLMESH_ERR_INVALID_ARGUMENT);
  CHECK(rlmesh_ext_remote_vector_env_step(vector, actions, token, &obs, rewards, terms, truncs, 2,
                                          &len, &info) == RLMESH_ERR_CANCELLED);
  CHECK(rlmesh_ext_remote_vector_env_step(vector, actions, token, &obs, rewards, terms, truncs, 2,
                                          &len, &info) == RLMESH_OK);
  rlmesh_value_free(obs);
  rlmesh_value_free(info);
  RLMeshExtCancelToken* handle_token = NULL;
  CHECK(rlmesh_remote_vector_env_cancel_handle(vector, &handle_token) == RLMESH_OK);
  CHECK(rlmesh_ext_cancel_token_cancel(handle_token) == RLMESH_OK);
  CHECK(rlmesh_remote_vector_env_step(vector, wrong_width, &obs, rewards, terms, truncs, 2, &len,
                                      &info) == RLMESH_ERR_TYPE);
  CHECK(rlmesh_remote_vector_env_step(vector, malformed, &obs, rewards, terms, truncs, 2, &len,
                                      &info) == RLMESH_ERR_INVALID_ARGUMENT);
  CHECK(rlmesh_remote_vector_env_step(vector, actions, &obs, rewards, terms, truncs, 2, &len,
                                      &info) == RLMESH_ERR_CANCELLED);
  CHECK(rlmesh_remote_vector_env_step(vector, actions, &obs, rewards, terms, truncs, 2, &len,
                                      &info) == RLMESH_OK);
  rlmesh_value_free(obs);
  rlmesh_value_free(info);
  rlmesh_ext_cancel_token_free(handle_token);
  rlmesh_value_free(malformed);
  rlmesh_value_free(wrong_width);
  rlmesh_ext_cancel_token_free(token);
  rlmesh_value_free(actions);
  rlmesh_value_free(action);
  CHECK(rlmesh_remote_vector_env_close(vector) == RLMESH_OK);
  rlmesh_remote_vector_env_free(vector);
  rlmesh_env_server_free(server);
  free(address);
  rlmesh_env_free(env2);
  rlmesh_env_free(env);
  rlmesh_space_free(space);
  if (atomic_load(&failures) == 0) puts("C remote facade OK");
  return atomic_load(&failures) ? 1 : 0;
}
