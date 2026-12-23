#include <string.h>

#include "check.h"

static RLMeshStatus reset(void* u, const int64_t* seed, const RLMeshValue* options,
                          RLMeshValue** obs, RLMeshValue** info) {
  (void)u;
  (void)seed;
  (void)options;
  (void)obs;
  (void)info;
  return RLMESH_OK;
}
static RLMeshStatus step(void* u, const RLMeshValue* action, RLMeshValue** obs, double* reward,
                         bool* terminated, bool* truncated, RLMeshValue** info) {
  (void)u;
  (void)action;
  (void)obs;
  (void)reward;
  (void)terminated;
  (void)truncated;
  (void)info;
  return RLMESH_OK;
}
static RLMeshStatus predict(void* u, const RLMeshValue* o, const RLMeshPredictContext* context,
                            RLMeshValue** out) {
  (void)context;
  (void)u;
  (void)o;
  (void)out;
  return RLMESH_OK;
}
#define READ_BY_SIZE(Type, call)                                        \
  do {                                                                  \
    const Type options = {0};                                           \
    CHECK((call) == RLMESH_ERR_INVALID_ARGUMENT);                       \
    CHECK(strstr(rlmesh_last_error_message(), #Type ".struct_size 0")); \
  } while (0)
static void options_are_read_by_their_size(void) {
  RLMeshRecorder *recorder = NULL, *unused = NULL;
  RLMeshRunHooks* hooks = NULL;
  RLMeshValue* dict = NULL;
  RLMeshBytes text = {0};
  RLMeshEnv* env = NULL;
  RLMeshModelVtable policy = RLMESH_MODEL_VTABLE_INIT;
  policy.predict = predict;
  RLMeshEnvVtable stepped = RLMESH_ENV_VTABLE_INIT;
  stepped.reset = reset;
  stepped.step = step;
  CHECK(rlmesh_recorder_new(NULL, &recorder) == RLMESH_OK);
  READ_BY_SIZE(RLMeshRecorderOptions, rlmesh_recorder_new(&options, &unused));
  READ_BY_SIZE(RLMeshRecorderCaptureOptions,
               rlmesh_recorder_capture(recorder, "m", "e", &options, &hooks));
  READ_BY_SIZE(RLMeshRecorderToDictOptions, rlmesh_recorder_to_dict(recorder, &options, &dict));
  READ_BY_SIZE(RLMeshRecorderExportOptions,
               rlmesh_recorder_export(recorder, "never-written", &options, &text));
  READ_BY_SIZE(RLMeshDescribeJsonOptions,
               rlmesh_model_vtable_describe_json(&policy, &options, &text));
  READ_BY_SIZE(RLMeshEnvAttributes, rlmesh_env_new(&stepped, NULL, &options, &env));
  rlmesh_recorder_free(recorder);
}
static void invalid_bool_inputs(void) {
  RLMeshToDlpackOptions dlpack = RLMESH_TO_DLPACK_OPTIONS_INIT;
  ((unsigned char*)&dlpack)[offsetof(RLMeshToDlpackOptions, copy)] = 2;
  struct DLManagedTensorVersioned* exported = NULL;
  CHECK(rlmesh_tensor_to_dlpack(NULL, &dlpack, &exported) == RLMESH_ERR_INVALID_ARGUMENT);
  CHECK(strstr(rlmesh_last_error_message(), "invalid bool byte") != NULL && !exported);
  RLMeshEpisodeResult episode = RLMESH_EPISODE_RESULT_INIT;
  const size_t flags[] = {
      offsetof(RLMeshEpisodeResult, has_seed),    offsetof(RLMeshEpisodeResult, terminated),
      offsetof(RLMeshEpisodeResult, truncated),   offsetof(RLMeshEpisodeResult, has_success),
      offsetof(RLMeshEpisodeResult, success),     offsetof(RLMeshEpisodeResult, has_predict_ms),
      offsetof(RLMeshEpisodeResult, has_step_ms), offsetof(RLMeshEpisodeResult, has_trial)};
  const RLMeshEpisodeResult* episodes[] = {&episode};
  RLMeshRunResultOptions options = RLMESH_RUN_RESULT_OPTIONS_INIT;
  options.episodes = episodes;
  options.episodes_len = 1;
  RLMeshRunResult* result = NULL;
  for (size_t i = 0; i < sizeof(flags) / sizeof(flags[0]); ++i) {
    ((unsigned char*)&episode)[flags[i]] = 2;
    CHECK(rlmesh_run_result_new(&options, &result) == RLMESH_ERR_INVALID_ARGUMENT && !result);
    CHECK(strstr(rlmesh_last_error_message(), "invalid bool byte") != NULL);
    ((unsigned char*)&episode)[flags[i]] = 0;
  }
}
int main(void) {
  invalid_bool_inputs();
  options_are_read_by_their_size();
  RLMeshValue* scalar;
  CHECK(rlmesh_value_int(42, &scalar) == RLMESH_OK);
  int64_t number;
  CHECK(rlmesh_value_as_int(scalar, &number) == RLMESH_OK && number == 42);
  rlmesh_value_free(scalar);
  CHECK(rlmesh_abi_check() && RLMESH_ABI_VERSION == 7);
  RLMeshModelVtable zero = {0};
  RLMeshModel* model = NULL;
  CHECK(rlmesh_model_new(&zero, NULL, NULL, &model) == RLMESH_ERR_INVALID_ARGUMENT &&
        model == NULL);
  struct VtableTail {
    RLMeshModelVtable vt;
    size_t tail;
  } vt = {RLMESH_MODEL_VTABLE_INIT, 0};
  vt.vt.struct_size = sizeof(vt);
  vt.vt.predict = predict;
  vt.tail = 1;
  CHECK(rlmesh_model_new(&vt.vt, NULL, NULL, &model) == RLMESH_ERR_TYPE && model == NULL);
  vt.tail = 0;
  CHECK(rlmesh_model_new(&vt.vt, NULL, NULL, &model) == RLMESH_OK);
  RLMeshRunResult* report = NULL;
  RLMeshRunOptions run = {0};
  CHECK(rlmesh_run(rlmesh_model_target(model), rlmesh_address_target("tcp://127.0.0.1:1"), &run,
                   &report) == RLMESH_ERR_INVALID_ARGUMENT);
  struct RunTail {
    RLMeshRunOptions options;
    size_t tail;
  } rt = {RLMESH_RUN_OPTIONS_INIT, 1};
  rt.options.struct_size = sizeof(rt);
  CHECK(rlmesh_run(rlmesh_model_target(model), rlmesh_address_target("tcp://127.0.0.1:1"),
                   &rt.options, &report) == RLMESH_ERR_TYPE);
  RLMeshModelServeOptions serve = {0};
  CHECK(rlmesh_model_serve(model, ":0/env", &serve) == RLMESH_ERR_INVALID_ARGUMENT);
  rlmesh_model_free(model);
  RLMeshEpisodeResult episode = RLMESH_EPISODE_RESULT_INIT;
  episode.steps = 4;
  episode.reward = 2;
  const RLMeshEpisodeResult* episodes[] = {&episode};
  RLMeshRunResultOptions options = RLMESH_RUN_RESULT_OPTIONS_INIT;
  options.episodes = episodes;
  options.episodes_len = 1;
  RLMeshRunResult* result = NULL;
  CHECK(rlmesh_run_result_new(&options, &result) == RLMESH_OK);
  struct EpisodeTail {
    RLMeshEpisodeResult episode;
    size_t tail;
  } filled = {RLMESH_EPISODE_RESULT_INIT, 0};
  filled.episode.struct_size = sizeof(filled);
  CHECK(rlmesh_run_result_episodes_get(result, 0, &filled.episode) == RLMESH_OK);
  CHECK(filled.episode.struct_size == sizeof(filled) && filled.episode.steps == 4 &&
        filled.tail == 0);
  memset(&filled, 0xff, sizeof(filled));
  filled.episode.struct_size = sizeof(filled);
  CHECK(rlmesh_run_result_episodes_get(result, 0, &filled.episode) == RLMESH_OK &&
        filled.episode.steps == 4 && filled.tail == SIZE_MAX);
  filled.episode.steps = 77;
  filled.episode.struct_size = RLMESH_EPISODE_RESULT_MIN_SIZE - 1;
  CHECK(rlmesh_run_result_episodes_get(result, 0, &filled.episode) == RLMESH_ERR_INVALID_ARGUMENT &&
        filled.episode.steps == 77);
  rlmesh_run_result_free(result);
  if (!failures) puts("C ABI sizing OK");
  return failures ? 1 : 0;
}
