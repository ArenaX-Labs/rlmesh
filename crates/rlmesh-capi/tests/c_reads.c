#include <rlmesh.h>
#include <stdio.h>
#include <string.h>
static int failures;
#define CHECK(x)                                                                                \
  do {                                                                                          \
    if (!(x)) {                                                                                 \
      fprintf(stderr, "%s:%d: %s (%s)\n", __FILE__, __LINE__, #x, rlmesh_last_error_message()); \
      ++failures;                                                                               \
    }                                                                                           \
  } while (0)
typedef struct State {
  int step, predicts, reads;
  bool render_fail;
  RLMeshRunContext* kept;
  RLMeshFrameSources* kept_sources;
} State;
static RLMeshValue* vector(float n) {
  const size_t shape[] = {1};
  RLMeshTensor* t = NULL;
  RLMeshValue* v = NULL;
  CHECK(rlmesh_tensor_new(&n, sizeof(n), shape, 1, RLMESH_DTYPE_FLOAT32, &t) == RLMESH_OK);
  CHECK(rlmesh_value_tensor(t, &v) == RLMESH_OK);
  rlmesh_tensor_free(t);
  return v;
}
static RLMeshStatus reset(void* user, const int64_t* seed, const RLMeshValue* options,
                          RLMeshValue** obs, RLMeshValue** info) {
  (void)seed;
  (void)options;
  (void)info;
  ((State*)user)->step = 0;
  *obs = vector(2);
  return RLMESH_OK;
}
static RLMeshStatus step(void* user, const RLMeshValue* action, RLMeshValue** obs, double* reward,
                         bool* term, bool* trunc, RLMeshValue** info) {
  (void)action;
  (void)info;
  ++((State*)user)->step;
  *obs = vector(3);
  *reward = 1;
  *term = true;
  *trunc = false;
  return RLMESH_OK;
}
static RLMeshStatus render(void* user, RLMeshValue** out) {
  if (((State*)user)->render_fail) {
    rlmesh_callback_set_error_class(RLMESH_ERROR_CLASS_ENVIRONMENT_EXCEPTION, "render failed");
    return RLMESH_ERR_ENVIRONMENT;
  }
  return rlmesh_value_int(((State*)user)->step, out);
}
static RLMeshStatus predict(void* user, const RLMeshValue* obs, const RLMeshPredictContext* context,
                            RLMeshValue** out) {
  (void)context;
  State* s = (State*)user;
  ++s->predicts;
  const RLMeshValue* v = NULL;
  CHECK(rlmesh_value_dict_get(obs, rlmesh_str("instruction"), &v) == RLMESH_OK);
  RLMeshStr text = {NULL, 0};
  CHECK(rlmesh_value_as_text(v, &text) == RLMESH_OK && text.len == 8 &&
        memcmp(text.data, "override", 8) == 0);
  *out = vector(0);
  return RLMESH_OK;
}
static RLMeshStatus start(void* user, const RLMeshRunContext* ctx, RLMeshFlow* flow) {
  (void)flow;
  State* s = (State*)user;
  rlmesh_run_context_free(s->kept);
  s->kept = rlmesh_run_context_clone(ctx);
  return RLMESH_OK;
}
static RLMeshStatus on_step(void* user, const RLMeshStepEvent* event, RLMeshFlow* flow) {
  (void)flow;
  State* s = (State*)user;
  RLMeshValue* out = NULL;
  CHECK(rlmesh_run_context_read(event->context, event->observation, RLMESH_ADAPTERS_GRIPPER_POS,
                                &out) == RLMESH_OK &&
        rlmesh_value_kind(out) == RLMESH_VALUE_TENSOR);
  rlmesh_value_free(out);
  ++s->reads;
  RLMeshFrameSources* sources = NULL;
  CHECK(rlmesh_run_context_frame_sources(event->context, &sources) == RLMESH_OK);
  bool has = false;
  out = NULL;
  CHECK(rlmesh_frame_sources_render(sources, &out, &has) == RLMESH_OK && has);
  int64_t n = -1;
  CHECK(rlmesh_value_as_int(out, &n) == RLMESH_OK && n == 1);
  rlmesh_value_free(out);
  rlmesh_frame_sources_free(s->kept_sources);
  s->kept_sources = sources;
  return RLMESH_OK;
}
int main(void) {
  State state = {0};
  RLMeshValue* raw = vector(2);
  RLMeshValue* out = NULL;
  bool has = false;
  char message[] = "copied";
  RLMeshAdvisory note = RLMESH_ADVISORY_INIT;
  note.severity = RLMESH_ADVISORY_SEVERITY_INFO;
  note.message = message;
  const RLMeshAdvisory* notes[] = {&note};
  RLMeshRunResultOptions ro = RLMESH_RUN_RESULT_OPTIONS_INIT;
  ro.advisories = notes;
  ro.advisories_len = 1;
  RLMeshRunResult* result = NULL;
  CHECK(rlmesh_run_result_new(&ro, &result) == RLMESH_OK);
  message[0] = 'X';
  RLMeshAdvisory copied = RLMESH_ADVISORY_INIT;
  CHECK(rlmesh_run_result_advisories_get(result, 0, &copied) == RLMESH_OK &&
        strcmp(copied.message, "copied") == 0);
  CHECK(rlmesh_run_result_advisories_len(result) == 1);
  struct FutureAdvisory {
    RLMeshAdvisory head;
    uint64_t tail;
  } future_note = {RLMESH_ADVISORY_INIT, 123};
  future_note.head.struct_size = sizeof(future_note);
  CHECK(rlmesh_run_result_advisories_get(result, 0, &future_note.head) == RLMESH_OK &&
        future_note.tail == 123 && future_note.head.struct_size == sizeof(future_note));
  rlmesh_run_result_free(result);
  const int64_t shape[] = {1};
  RLMeshBox* space = NULL;
  CHECK(rlmesh_box_new(rlmesh_bound_float(-10), rlmesh_bound_float(10), shape, 1, NULL, &space) ==
        RLMESH_OK);
  RLMeshEnvTags* tags = NULL;
  CHECK(rlmesh_env_tags_from_json(
            "{\"observation\":{\"type\":\"state\",\"role\":\"proprio/gripper\"},"
            "\"action\":{\"components\":[{\"role\":\"action/gripper\",\"dim\":1}]}}",
            &tags) == RLMESH_OK);
  RLMeshModelSpec* spec = NULL;
  CHECK(rlmesh_model_spec_from_json(
            "{\"input\":{"
            "\"state\":{\"type\":\"state\",\"components\":[\"proprio/gripper\"]},"
            "\"instruction\":{\"type\":\"text\",\"role\":\"text/instruction\","
            "\"fill\":\"fallback\"},"
            "\"camera\":{\"type\":\"image\",\"role\":\"image/primary\",\"optional\":true,"
            "\"height\":1,\"width\":1,\"channels\":3}},"
            "\"output\":{\"components\":[{\"role\":\"action/gripper\",\"dim\":1}]}}",
            &spec) == RLMESH_OK);
  RLMeshEnvVtable ev = RLMESH_ENV_VTABLE_INIT;
  ev.reset = reset;
  ev.step = step;
  ev.render = render;
  RLMeshEnvAttributes attrs = RLMESH_ENV_ATTRIBUTES_INIT;
  attrs.observation_space = space;
  attrs.action_space = space;
  attrs.render_mode = "rgb_array";
  RLMeshEnv* env = NULL;
  CHECK(rlmesh_env_new(&ev, &state, &attrs, &env) == RLMESH_OK &&
        rlmesh_adapters_tag(env, tags, NULL) == RLMESH_OK);
  RLMeshModelVtable policy = RLMESH_MODEL_VTABLE_INIT;
  policy.predict = predict;
  policy.workflow_edition = rlmesh_current_workflow_edition();
  RLMeshModelOptions mo = RLMESH_MODEL_OPTIONS_INIT;
  mo.spec = (RLMeshSpecArg){RLMESH_SPEC_KIND_MODEL_SPEC, spec};
  RLMeshModel* model = NULL;
  CHECK(rlmesh_model_new(&policy, &state, &mo, &model) == RLMESH_OK);
  RLMeshRunHooksVtable hv = RLMESH_RUN_HOOKS_VTABLE_INIT;
  hv.on_run_start = start;
  hv.on_step = on_step;
  RLMeshRunHooks* hooks = NULL;
  CHECK(rlmesh_run_hooks_new(&hv, &state, &hooks) == RLMESH_OK);
  RLMeshRunOptions run = RLMESH_RUN_OPTIONS_INIT;
  run.hooks = hooks;
  run.instruction = "override";
  run.close_env = false;
  CHECK(rlmesh_run(rlmesh_model_target(model), rlmesh_env_target(env), &run, &result) == RLMESH_OK);
  CHECK(state.reads == 1 && state.predicts == 1 && rlmesh_run_result_advisories_len(result) > 0);
  copied = (RLMeshAdvisory)RLMESH_ADVISORY_INIT;
  CHECK(rlmesh_run_result_advisories_get(result, 0, &copied) == RLMESH_OK && copied.message);
  rlmesh_run_result_free(result);
  out = NULL;
  CHECK(rlmesh_run_context_read(state.kept, raw, RLMESH_ADAPTERS_GRIPPER_POS, &out) == RLMESH_OK);
  rlmesh_value_free(out);
  out = NULL;
  CHECK(rlmesh_frame_sources_render(state.kept_sources, &out, &has) == RLMESH_ERR_RUNTIME && !out);
  rlmesh_frame_sources_free(state.kept_sources);
  state.kept_sources = NULL;
  /* Once its run is over, a context has no cameras. */
  RLMeshFrameSources* empty = NULL;
  CHECK(rlmesh_run_context_frame_sources(state.kept, &empty) == RLMESH_OK &&
        rlmesh_frame_sources_roles_len(empty) == 0);
  CHECK(rlmesh_frame_sources_render(empty, &out, &has) == RLMESH_OK && !has && !out);
  rlmesh_frame_sources_free(empty);
  RLMeshBindOptions bind_options = RLMESH_BIND_OPTIONS_INIT;
  RLMeshBinding* binding = NULL;
  CHECK(rlmesh_bind(rlmesh_model_target(model), rlmesh_env_target(env), &bind_options, &binding) ==
        RLMESH_OK);
  RLMeshValue* observation = NULL;
  RLMeshValue* info = NULL;
  CHECK(rlmesh_binding_reset(binding, NULL, NULL, &observation, &info) == RLMESH_OK);
  rlmesh_value_free(info);
  RLMeshEnvContract* contract = NULL;
  CHECK(rlmesh_binding_contract(binding, &contract) == RLMESH_OK);
  RLMeshAdapter* resolved = NULL;
  CHECK(rlmesh_adapters_resolve_from_contract(contract, spec, NULL, &resolved) == RLMESH_OK);
  rlmesh_env_contract_free(contract);
  rlmesh_adapter_free(resolved);
  out = NULL;
  CHECK(rlmesh_binding_read(binding, observation, RLMESH_ADAPTERS_GRIPPER_POS, &out) == RLMESH_OK &&
        rlmesh_value_kind(out) == RLMESH_VALUE_TENSOR);
  rlmesh_value_free(out);
  CHECK(rlmesh_binding_read(binding, observation, NULL, &out) == RLMESH_ERR_TYPE && !out);
  RLMeshFrameSources* direct = NULL;
  CHECK(rlmesh_binding_frame_sources(binding, &direct) == RLMESH_OK);
  out = NULL;
  CHECK(rlmesh_frame_sources_render(direct, &out, &has) == RLMESH_OK && has);
  rlmesh_value_free(out);
  state.render_fail = true;
  out = NULL;
  CHECK(rlmesh_frame_sources_render(direct, &out, &has) == RLMESH_ERR_ENVIRONMENT && !out &&
        strcmp(rlmesh_last_error_message(), "[INTERNAL] render failed") == 0);
  state.render_fail = false;
  CHECK(rlmesh_binding_close(binding) == RLMESH_OK);
  out = NULL;
  CHECK(rlmesh_frame_sources_render(direct, &out, &has) == RLMESH_ERR_RUNTIME && !out);
  rlmesh_value_free(observation);
  rlmesh_frame_sources_free(state.kept_sources);
  rlmesh_run_context_free(state.kept);
  rlmesh_binding_free(binding);
  out = NULL;
  CHECK(rlmesh_frame_sources_render(direct, &out, &has) == RLMESH_ERR_RUNTIME && !out);
  CHECK(strstr(rlmesh_last_error_message(), "binding has been freed") != NULL);
  rlmesh_frame_sources_free(direct);
  rlmesh_run_hooks_free(hooks);
  rlmesh_model_free(model);
  rlmesh_env_free(env);
  rlmesh_env_tags_free(tags);
  rlmesh_model_spec_free(spec);
  rlmesh_space_free(space);
  rlmesh_value_free(raw);
  if (failures) return 1;
  puts("c_reads OK");
  return 0;
}
