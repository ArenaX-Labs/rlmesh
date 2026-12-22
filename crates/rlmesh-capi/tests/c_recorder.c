#include <assert.h>
#include <float.h>
#include <math.h>
#include <rlmesh.h>
#include <stdio.h>
#include <string.h>

_Static_assert(sizeof(RLMeshRecorderOptions) == 2 * sizeof(size_t) + 16, "Recorder options layout");
_Static_assert(sizeof(RLMeshRecorderCaptureOptions) == 8 * sizeof(size_t),
               "Capture options layout");

#define OK(call)                                                                                  \
  do {                                                                                            \
    RLMeshStatus s_ = (call);                                                                     \
    if (s_ != RLMESH_OK) {                                                                        \
      fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #call, rlmesh_last_error_message()); \
      assert(s_ == RLMESH_OK);                                                                    \
    }                                                                                             \
  } while (0)
static void bytes_equal(RLMeshBytes bytes, const char* text) {
  assert(bytes.len == strlen(text) && memcmp(bytes.data, text, bytes.len) == 0);
  rlmesh_bytes_free(bytes);
}
static const RLMeshValue* field(const RLMeshValue* dict, const char* key) {
  const RLMeshValue* value = NULL;
  OK(rlmesh_value_dict_get(dict, rlmesh_str(key), &value));
  assert(value);
  return value;
}
static const RLMeshValue* item(const RLMeshValue* list, size_t i) {
  const RLMeshValue* value = NULL;
  OK(rlmesh_value_get(list, i, &value));
  assert(value);
  return value;
}
static void text_equal(const RLMeshValue* value, const char* text) {
  RLMeshStr str = {NULL, 0};
  OK(rlmesh_value_as_text(value, &str));
  assert(str.len == strlen(text) && memcmp(str.data, text, str.len) == 0);
}
static size_t workloads(const RLMeshRecorder* recorder) {
  RLMeshValue* document = NULL;
  size_t len = 0;
  OK(rlmesh_recorder_to_dict(recorder, NULL, &document));
  OK(rlmesh_value_len(field(document, "workloads"), &len));
  rlmesh_value_free(document);
  return len;
}

typedef struct State {
  int renders;
} State;
static RLMeshStatus reset(void* user, const int64_t* seed, const RLMeshValue* options,
                          RLMeshValue** obs, RLMeshValue** info) {
  (void)user;
  (void)seed;
  (void)options;
  (void)info;
  return rlmesh_value_int(0, obs);
}
static RLMeshStatus step(void* user, const RLMeshValue* action, RLMeshValue** obs, double* reward,
                         bool* term, bool* trunc, RLMeshValue** info) {
  (void)user;
  (void)action;
  (void)info;
  *reward = 2;
  *term = true;
  *trunc = false;
  return rlmesh_value_int(0, obs);
}
static RLMeshStatus render(void* user, RLMeshValue** out) {
  ++((State*)user)->renders;
  unsigned char pixels[16 * 16 * 3];
  memset(pixels, 128, sizeof(pixels));
  size_t shape[] = {16, 16, 3};
  RLMeshTensor* tensor = NULL;
  RLMeshStatus status =
      rlmesh_tensor_new(pixels, sizeof(pixels), shape, 3, RLMESH_DTYPE_UINT8, &tensor);
  if (status == RLMESH_OK) status = rlmesh_value_tensor(tensor, out);
  rlmesh_tensor_free(tensor);
  return status;
}
static RLMeshStatus predict(void* user, const RLMeshValue* obs, const RLMeshPredictContext* context,
                            RLMeshValue** out) {
  (void)user;
  (void)obs;
  (void)context;
  return rlmesh_value_int(0, out);
}
static RLMeshStatus warning_error(void* user, RLMeshWarningCategory category, const char* message) {
  (void)category;
  if (!strstr(message, "recorder:")) return RLMESH_OK;
  ++*(int*)user;
  rlmesh_callback_set_error_class(RLMESH_ERROR_CLASS_RUNTIME_ERROR, "warnings are errors");
  return RLMESH_ERR_RUNTIME;
}

#define SIZED_INPUT(Type, Init, Handle, call, release)     \
  do {                                                     \
    struct {                                               \
      Type known;                                          \
      unsigned char tail[8];                               \
    } future_ = {Init, {0}};                               \
    Type* opts = &future_.known;                           \
    Handle* out = NULL;                                    \
    opts->struct_size = 0;                                 \
    assert((call) == RLMESH_ERR_INVALID_ARGUMENT && !out); \
    opts->struct_size = sizeof(Type) - 1;                  \
    assert((call) == RLMESH_ERR_INVALID_ARGUMENT && !out); \
    opts->struct_size = sizeof(future_);                   \
    OK(call);                                              \
    release(out);                                          \
    out = NULL;                                            \
    for (size_t i_ = 0; i_ < sizeof(future_.tail); ++i_) { \
      future_.tail[i_] = 1;                                \
      assert((call) == RLMESH_ERR_TYPE && !out);           \
      future_.tail[i_] = 0;                                \
    }                                                      \
  } while (0)

static void option_boundaries(const char* root) {
  SIZED_INPUT(RLMeshRecorderOptions, RLMESH_RECORDER_OPTIONS_INIT, RLMeshRecorder,
              rlmesh_recorder_new(opts, &out), rlmesh_recorder_free);
  RLMeshRecorder* rec = NULL;
  OK(rlmesh_recorder_new(NULL, &rec));
  RLMeshRunResult* result = NULL;
  OK(rlmesh_run_result_new(NULL, &result));
  SIZED_INPUT(RLMeshRecorderCaptureOptions, RLMESH_RECORDER_CAPTURE_OPTIONS_INIT, RLMeshRunHooks,
              rlmesh_recorder_capture(rec, "m", "e", opts, &out), rlmesh_run_hooks_free);
  SIZED_INPUT(RLMeshRecorderToDictOptions, RLMESH_RECORDER_TO_DICT_OPTIONS_INIT, RLMeshValue,
              rlmesh_recorder_to_dict(rec, opts, &out), rlmesh_value_free);
  char path[1024];
  snprintf(path, sizeof(path), "%s/option-bundle", root);
  RLMeshBytes bytes = {0};
  struct {
    RLMeshRecorderExportOptions known;
    unsigned char tail[8];
  } future = {RLMESH_RECORDER_EXPORT_OPTIONS_INIT, {0}};
  future.known.struct_size = 0;
  assert(rlmesh_recorder_export(rec, path, &future.known, &bytes) == RLMESH_ERR_INVALID_ARGUMENT);
  future.known.struct_size = sizeof(RLMeshRecorderExportOptions) - 1;
  assert(rlmesh_recorder_export(rec, path, &future.known, &bytes) == RLMESH_ERR_INVALID_ARGUMENT);
  future.known.struct_size = sizeof(future);
  for (size_t i = 0; i < sizeof(future.tail); ++i) {
    future.tail[i] = 1;
    assert(rlmesh_recorder_export(rec, path, &future.known, &bytes) == RLMESH_ERR_TYPE);
    future.tail[i] = 0;
  }
  assert(rlmesh_recorder_export(rec, path, &future.known, NULL) == RLMESH_ERR_INVALID_ARGUMENT);
  OK(rlmesh_recorder_export(rec, path, &future.known, &bytes));
  bytes_equal(bytes, path);
  RLMeshRecorderOptions ctor = RLMESH_RECORDER_OPTIONS_INIT;
  RLMeshRecorder* bad = NULL;
  ctor.fps = 0;
  assert(rlmesh_recorder_new(&ctor, &bad) == RLMESH_ERR_INVALID_ARGUMENT && !bad);
  ctor.fps = 30;
  ctor.quality = 0;
  assert(rlmesh_recorder_new(&ctor, &bad) == RLMESH_ERR_INVALID_ARGUMENT);
  ctor.quality = 60;
  ctor._reserved[6] = 1;
  assert(rlmesh_recorder_new(&ctor, &bad) == RLMESH_ERR_TYPE);
  RLMeshValue* scalar = NULL;
  OK(rlmesh_value_int(1, &scalar));
  RLMeshRecorderAddOptions add = RLMESH_RECORDER_ADD_OPTIONS_INIT;
  add.config = scalar;
  assert(rlmesh_recorder_add(rec, result, "m", "e", &add) == RLMESH_ERR_TYPE);
  add.config = NULL;
  add._reserved[0] = 1;
  assert(rlmesh_recorder_add(rec, result, "m", "e", &add) == RLMESH_ERR_TYPE);
  RLMeshRecorderCaptureOptions cap = RLMESH_RECORDER_CAPTURE_OPTIONS_INIT;
  cap.config = scalar;
  RLMeshRunHooks* hooks = NULL;
  assert(rlmesh_recorder_capture(rec, "m", "e", &cap, &hooks) == RLMESH_ERR_TYPE && !hooks);
  cap.config = NULL;
  cap.cameras_len = 1;
  assert(rlmesh_recorder_capture(rec, "m", "e", &cap, &hooks) == RLMESH_ERR_INVALID_ARGUMENT);
  const char* null_string = NULL;
  cap.cameras = &null_string;
  assert(rlmesh_recorder_capture(rec, "m", "e", &cap, &hooks) == RLMESH_ERR_INVALID_ARGUMENT);
  cap.cameras_len = 0;
  cap.video_info_keys_len = 1;
  assert(rlmesh_recorder_capture(rec, "m", "e", &cap, &hooks) == RLMESH_ERR_INVALID_ARGUMENT);
  cap.video_info_keys = &null_string;
  assert(rlmesh_recorder_capture(rec, "m", "e", &cap, &hooks) == RLMESH_ERR_INVALID_ARGUMENT);
  cap.video_info_keys_len = 0;
  cap._reserved[0] = 1;
  assert(rlmesh_recorder_capture(rec, "m", "e", &cap, &hooks) == RLMESH_ERR_TYPE);
  future.known._reserved[0] = 1;
  assert(rlmesh_recorder_export(rec, path, &future.known, &bytes) == RLMESH_ERR_TYPE);
  size_t before = workloads(rec);
  assert(rlmesh_recorder_capture(rec, "m", "e", NULL, NULL) == RLMESH_ERR_INVALID_ARGUMENT);
  assert(workloads(rec) == before);
  rlmesh_value_free(scalar);
  rlmesh_run_result_free(result);
  rlmesh_recorder_free(rec);
  rlmesh_recorder_free(NULL);
}

static void recorder_and_runs(const char* root) {
  State state = {0};
  RLMeshDiscrete* space = NULL;
  OK(rlmesh_discrete_new(2, NULL, &space));
  RLMeshEnvVtable ev = RLMESH_ENV_VTABLE_INIT;
  ev.reset = reset;
  ev.step = step;
  ev.render = render;
  RLMeshEnvAttributes attrs = RLMESH_ENV_ATTRIBUTES_INIT;
  attrs.observation_space = space;
  attrs.action_space = space;
  attrs.render_mode = "rgb_array";
  RLMeshEnv* env = NULL;
  OK(rlmesh_env_new(&ev, &state, &attrs, &env));
  rlmesh_space_free(space);
  RLMeshModelVtable mv = RLMESH_MODEL_VTABLE_INIT;
  mv.predict = predict;
  RLMeshModel* model = NULL;
  OK(rlmesh_model_new(&mv, NULL, NULL, &model));
  RLMeshRunOptions ro = RLMESH_RUN_OPTIONS_INIT;
  ro.has_episodes = true;
  ro.episodes = 1;
  RLMeshRunResult* result = NULL;
  OK(rlmesh_run(RLMESH_RANDOM_SAMPLE, rlmesh_env_target(env), &ro, &result));
  RLMeshRecorderOptions options = RLMESH_RECORDER_OPTIONS_INIT;
  options.result_set_id = "fixed";
  RLMeshRecorder* recorder = NULL;
  OK(rlmesh_recorder_new(&options, &recorder));
  RLMeshBytes bytes = {0};
  OK(rlmesh_recorder_add(recorder, result, "model", "env", NULL));
  rlmesh_run_result_free(result);
  RLMeshRunHooks* capture = NULL;
  OK(rlmesh_recorder_capture(recorder, "live", "env", NULL, &capture));
  ro.hooks = capture;
  OK(rlmesh_run(RLMESH_RANDOM_SAMPLE, rlmesh_env_target(env), &ro, &result));
  assert(state.renders > 0);
  rlmesh_run_result_free(result);
  rlmesh_run_hooks_free(capture);
  char folder[1024], zip[1024], closed[1024];
  snprintf(folder, sizeof(folder), "%s/recorded", root);
  snprintf(zip, sizeof(zip), "%s/recorded.zip", root);
  snprintf(closed, sizeof(closed), "%s/closed", root);
  RLMeshRecorderExportOptions ex = RLMESH_RECORDER_EXPORT_OPTIONS_INIT;
  ex.recorded_at = "stamp";
  OK(rlmesh_recorder_export(recorder, folder, &ex, &bytes));
  bytes_equal(bytes, folder);
  OK(rlmesh_recorder_export(recorder, folder, &ex, &bytes));
  bytes_equal(bytes, folder);
  char refused[1024];
  snprintf(refused, sizeof(refused), "%s/not-a-directory", root);
  FILE* refused_file = fopen(refused, "wb");
  assert(refused_file);
  fputs("keep", refused_file);
  fclose(refused_file);
  assert(rlmesh_recorder_export(recorder, refused, &ex, &bytes) == RLMESH_ERR_OS);
  refused_file = fopen(refused, "rb");
  assert(refused_file && fgetc(refused_file) == 'k');
  fclose(refused_file);
  OK(rlmesh_recorder_export(recorder, zip, &ex, &bytes));
  bytes_equal(bytes, zip);
  FILE* f = fopen(zip, "rb");
  assert(f);
  assert(fgetc(f) == 'P' && fgetc(f) == 'K');
  fclose(f);
  RLMeshRecorderToDictOptions td = RLMESH_RECORDER_TO_DICT_OPTIONS_INIT;
  td.recorded_at = "stamp";
  RLMeshValue* dict = NULL;
  OK(rlmesh_recorder_to_dict(recorder, &td, &dict));
  text_equal(field(dict, "schema"), RLMESH_RECORDER_SCHEMA);
  text_equal(field(dict, "recordedAt"), "stamp");
  text_equal(field(dict, "resultSetId"), "fixed");
  const RLMeshValue* recorded = field(dict, "workloads");
  text_equal(field(item(recorded, 0), "model"), "model");
  const RLMeshValue* media = field(item(field(item(recorded, 1), "episodes"), 0), "media");
  int64_t frames = 0;
  OK(rlmesh_value_as_int(field(item(media, 0), "frameCount"), &frames));
  assert(frames == 1);
  rlmesh_value_free(dict);
  OK(rlmesh_recorder_close(recorder));
  OK(rlmesh_recorder_close(recorder));
  assert(rlmesh_recorder_export(recorder, closed, NULL, &bytes) == RLMESH_ERR_RUNTIME);
  f = fopen(closed, "rb");
  assert(!f);
  rlmesh_recorder_free(recorder);

  /* No cameras: the metrics alone, and the hooks outlive the recorder. */
  RLMeshRecorderCaptureOptions co = RLMESH_RECORDER_CAPTURE_OPTIONS_INIT;
  const char* empty = NULL;
  co.cameras = &empty;
  OK(rlmesh_recorder_new(NULL, &recorder));
  OK(rlmesh_recorder_capture(recorder, "metrics", "env", &co, &capture));
  rlmesh_recorder_free(recorder);
  const int rendered = state.renders;
  ro.hooks = capture;
  OK(rlmesh_run(RLMESH_RANDOM_SAMPLE, rlmesh_env_target(env), &ro, &result));
  assert(state.renders == rendered);
  rlmesh_run_result_free(result);
  rlmesh_run_hooks_free(capture);

  OK(rlmesh_recorder_new(NULL, &recorder));
  const char* missing = "absent";
  co.cameras = &missing;
  co.cameras_len = 1;
  OK(rlmesh_recorder_capture(recorder, "warning", "env", &co, &capture));
  int warnings = 0;
  OK(rlmesh_set_warning_handler(warning_error, &warnings, NULL));
  ro.hooks = capture;
  OK(rlmesh_run(RLMESH_RANDOM_SAMPLE, rlmesh_env_target(env), &ro, &result));
  assert(warnings == 1);
  OK(rlmesh_set_warning_handler(NULL, NULL, NULL));
  rlmesh_run_result_free(result);
  rlmesh_run_hooks_free(capture);
  rlmesh_recorder_free(recorder);
  OK(rlmesh_recorder_new(NULL, &recorder));
  OK(rlmesh_recorder_close(recorder));
  OK(rlmesh_recorder_export(recorder, closed, NULL, &bytes));
  bytes_equal(bytes, closed);
  rlmesh_recorder_free(recorder);
  rlmesh_model_free(model);
  rlmesh_env_free(env);
}

int main(int argc, char** argv) {
  assert(argc == 2 && rlmesh_abi_check());
  option_boundaries(argv[1]);
  recorder_and_runs(argv[1]);
  puts("C Recorder OK");
  return 0;
}
