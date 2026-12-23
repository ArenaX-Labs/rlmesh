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
static RLMeshValue* vector(double number) {
  const size_t shape[] = {1};
  RLMeshTensor* tensor = NULL;
  RLMeshValue* value = NULL;
  CHECK(rlmesh_tensor_new(&number, sizeof(number), shape, 1, RLMESH_DTYPE_FLOAT64, &tensor) ==
        RLMESH_OK);
  CHECK(rlmesh_value_tensor(tensor, &value) == RLMESH_OK);
  rlmesh_tensor_free(tensor);
  return value;
}
static RLMeshStatus identity(void* user, const RLMeshValue* value, RLMeshValue** out) {
  if (user) ++*(int*)user;
  *out = rlmesh_value_clone(value);
  return *out ? RLMESH_OK : RLMESH_ERR_TYPE;
}
static void counted_free(void* user) { ++*(int*)user; }
static RLMeshStatus copy_transform(void* user, const RLMeshValue* value, RLMeshValue** out) {
  (void)user;
  return identity(NULL, value, out);
}
static void reentrant_free(void* user) {
  ++*(int*)user;
  RLMeshObsTransform* nested = NULL;
  bool removed = false;
  CHECK(rlmesh_obs_transform_new(copy_transform, NULL, NULL, &nested) == RLMESH_OK);
  CHECK(rlmesh_ext_register_entrypoint("abi5:reentrant:nested", nested) == RLMESH_OK);
  rlmesh_obs_transform_free(nested);
  CHECK(rlmesh_ext_unregister_entrypoint("abi5:reentrant:nested", NULL, &removed) == RLMESH_OK &&
        removed);
}
static RLMeshStatus reset(void* user, const int64_t* seed, const RLMeshValue* options,
                          RLMeshValue** obs, RLMeshValue** info) {
  (void)user;
  (void)seed;
  (void)options;
  (void)info;
  *obs = vector(2.5);
  return RLMESH_OK;
}
static RLMeshStatus step(void* user, const RLMeshValue* action, RLMeshValue** obs, double* reward,
                         bool* terminated, bool* truncated, RLMeshValue** info) {
  (void)user;
  (void)action;
  (void)info;
  *obs = vector(3.5);
  *reward = 1.;
  *terminated = true;
  *truncated = false;
  return RLMESH_OK;
}
static RLMeshStatus predict(void* user, const RLMeshValue* obs, const RLMeshPredictContext* context,
                            RLMeshValue** out) {
  (void)context;
  return identity(user, obs, out);
}
#define ACTION "\"output\":{\"components\":[{\"role\":\"action/joint_pos\",\"dim\":1}]}"
static RLMeshModelSpec* custom_spec(const char* entrypoint) {
  char json[256];
  snprintf(json, sizeof(json), "{\"input\":{\"type\":\"custom\",\"transform\":\"%s\"}," ACTION "}",
           entrypoint);
  RLMeshModelSpec* spec = NULL;
  CHECK(rlmesh_model_spec_from_json(json, &spec) == RLMESH_OK && spec);
  return spec;
}
static RLMeshValue* frame(const size_t* shape) {
  unsigned char bytes[18];
  for (size_t i = 0; i < sizeof(bytes); ++i) bytes[i] = (unsigned char)i;
  RLMeshTensor* tensor = NULL;
  RLMeshValue* value = NULL;
  CHECK(rlmesh_tensor_new(bytes, sizeof(bytes), shape, 3, RLMESH_DTYPE_UINT8, &tensor) ==
        RLMESH_OK);
  CHECK(rlmesh_value_tensor(tensor, &value) == RLMESH_OK);
  rlmesh_tensor_free(tensor);
  return value;
}
static RLMeshStatus camera_reset(void* shape, const int64_t* seed, const RLMeshValue* options,
                                 RLMeshValue** obs, RLMeshValue** info) {
  (void)seed;
  (void)options;
  (void)info;
  *obs = frame(shape);
  return RLMESH_OK;
}
static RLMeshStatus camera_step(void* shape, const RLMeshValue* action, RLMeshValue** obs,
                                double* reward, bool* terminated, bool* truncated,
                                RLMeshValue** info) {
  RLMeshStatus status = step(NULL, action, obs, reward, terminated, truncated, info);
  rlmesh_value_free(*obs);
  *obs = frame(shape);
  return status;
}
static RLMeshStatus see_hwc(void* seen, const RLMeshValue* obs, const RLMeshPredictContext* context,
                            RLMeshValue** out) {
  (void)context;
  RLMeshTensor* image = NULL;
  RLMeshBytes bytes = {0};
  size_t shape[3] = {0}, dims = 0;
  CHECK(rlmesh_value_as_tensor(obs, &image) == RLMESH_OK);
  CHECK(rlmesh_tensor_shape(image, shape, 3, &dims) == RLMESH_OK && dims == 3);
  CHECK(shape[0] == 2 && shape[1] == 3 && shape[2] == 3);
  CHECK(rlmesh_tensor_tobytes(image, &bytes) == RLMESH_OK && bytes.len == 18);
  CHECK(bytes.data[0] == 0 && bytes.data[1] == 6 && bytes.data[2] == 12 && bytes.data[3] == 1);
  rlmesh_bytes_free(bytes);
  rlmesh_tensor_free(image);
  ++*(int*)seen;
  *out = vector(0.);
  return RLMESH_OK;
}
static void image_shapes(void) {
  RLMeshBox *image = NULL, *action = NULL;
  RLMeshBoxOptions options = RLMESH_BOX_OPTIONS_INIT;
  const int64_t declared[] = {2, 3, 3}, one[] = {1};
  options.dtype = RLMESH_DTYPE_UINT8;
  CHECK(rlmesh_box_new(rlmesh_bound_int(0), rlmesh_bound_int(255), declared, 3, &options, &image) ==
        RLMESH_OK);
  options.dtype = RLMESH_DTYPE_FLOAT64;
  CHECK(rlmesh_box_new(rlmesh_bound_float(-1.), rlmesh_bound_float(1.), one, 1, &options,
                       &action) == RLMESH_OK);
  RLMeshEnvTags* tags = NULL;
  CHECK(rlmesh_env_tags_from_json(
            "{\"observation\":{\"type\":\"image\",\"role\":\"image/primary\",\"layout\":\"hwc\"},"
            "\"action\":{\"components\":[{\"role\":\"action/joint_pos\",\"dim\":1}]}}",
            &tags) == RLMESH_OK);
  RLMeshEnvVtable vtable = RLMESH_ENV_VTABLE_INIT;
  vtable.reset = camera_reset;
  vtable.step = camera_step;
  RLMeshEnvAttributes attributes = RLMESH_ENV_ATTRIBUTES_INIT;
  attributes.observation_space = image;
  attributes.action_space = action;
  int seen = 0;
  RLMeshModelVtable policy = RLMESH_MODEL_VTABLE_INIT;
  policy.predict = see_hwc;
  policy.workflow_edition = rlmesh_current_workflow_edition();
  RLMeshModelOptions mo = RLMESH_MODEL_OPTIONS_INIT;
  mo.spec = (RLMeshSpecArg){RLMESH_SPEC_KIND_NO_ADAPTER, NULL};
  RLMeshModel* model = NULL;
  CHECK(rlmesh_model_new(&policy, &seen, &mo, &model) == RLMESH_OK);
  size_t chw[] = {3, 2, 3}, turned[] = {3, 3, 2};
  size_t* sent[] = {chw, turned};
  for (int refused = 0; refused < 2; ++refused) {
    RLMeshEnv* env = NULL;
    CHECK(rlmesh_env_new(&vtable, sent[refused], &attributes, &env) == RLMESH_OK);
    CHECK(rlmesh_adapters_tag(env, tags, NULL) == RLMESH_OK);
    RLMeshRunResult* result = NULL;
    RLMeshStatus status =
        rlmesh_run(rlmesh_model_target(model), rlmesh_env_target(env), NULL, &result);
    if (refused) {
      CHECK(status != RLMESH_OK &&
            strstr(rlmesh_last_error_message(),
                   "$: the value's shape is (3, 3, 2), and the space's is (2, 3, 3)"));
    } else {
      CHECK(status == RLMESH_OK && seen == 1);
      rlmesh_run_result_free(result);
    }
    rlmesh_env_free(env);
  }
  rlmesh_model_free(model);
  rlmesh_env_tags_free(tags);
  rlmesh_space_free(image);
  rlmesh_space_free(action);
}
static void layouts(void);
int main(void) {
  layouts();
  image_shapes();
  RLMeshModelSpec* spec = NULL;
  CHECK(rlmesh_model_spec_from_json(
            "{\"input\":{\"type\":\"state\",\"components\":[{\"role\":\"proprio/joint_pos\","
            "\"dim\":1}]}," ACTION "}",
            &spec) == RLMESH_OK &&
        spec);
  RLMeshModelSpec* same = rlmesh_model_spec_clone(spec);
  CHECK(rlmesh_model_spec_equals(spec, same));
  rlmesh_model_spec_free(same);
  RLMeshBytes json = {0};
  CHECK(rlmesh_model_spec_to_json(spec, &json) == RLMESH_OK);
  char text[4096];
  CHECK(json.len < sizeof(text));
  memcpy(text, json.data, json.len);
  text[json.len] = 0;
  rlmesh_bytes_free(json);
  CHECK(strstr(text, "\"dtype\":\"float32\"") != NULL && !strstr(text, ": "));
  RLMeshModelSpec* parsed = NULL;
  CHECK(rlmesh_model_spec_from_json(text, &parsed) == RLMESH_OK &&
        rlmesh_model_spec_equals(spec, parsed));
  rlmesh_model_spec_free(parsed);
  RLMeshAdvisory advisory = RLMESH_ADVISORY_INIT;
  advisory.severity = RLMESH_ADVISORY_SEVERITY_CAUTION;
  advisory.message = "note";
  CHECK(rlmesh_advisory_repr(&advisory, &json) == RLMESH_OK);
  rlmesh_bytes_free(json);
  advisory.message = NULL;
  CHECK(rlmesh_advisory_repr(&advisory, &json) == RLMESH_ERR_TYPE);
  RLMeshEnvTags* tags = NULL;
  CHECK(rlmesh_env_tags_from_json(
            "{\"observation\":{\"type\":\"state\",\"role\":\"proprio/joint_pos\"},"
            "\"action\":{\"components\":[{\"role\":\"action/joint_pos\",\"dim\":1}]}}",
            &tags) == RLMESH_OK &&
        tags);
  RLMeshBoxOptions box_options = RLMESH_BOX_OPTIONS_INIT;
  box_options.dtype = RLMESH_DTYPE_FLOAT64;
  const int64_t shape[] = {1};
  RLMeshBox* space = NULL;
  CHECK(rlmesh_box_new(rlmesh_bound_float(-10.), rlmesh_bound_float(10.), shape, 1, &box_options,
                       &space) == RLMESH_OK);
  RLMeshAdapter* adapter = NULL;
  CHECK(rlmesh_adapters_resolve(tags, rlmesh_space_spec(space), rlmesh_space_spec(space), spec,
                                NULL, &adapter) == RLMESH_OK);
  RLMeshValue* raw = vector(2.5);
  RLMeshValue* converted = NULL;
  CHECK(rlmesh_adapter_transform_obs(adapter, raw, &converted) == RLMESH_OK &&
        rlmesh_value_kind(converted) == RLMESH_VALUE_TENSOR);
  rlmesh_value_free(converted);
  CHECK(rlmesh_adapter_observe(adapter, raw) == RLMESH_OK &&
        rlmesh_adapter_reset(adapter) == RLMESH_OK);
  CHECK(rlmesh_adapter_transform_action(adapter, raw, &converted) == RLMESH_OK);
  rlmesh_value_free(converted);
  CHECK(rlmesh_adapter_explain(adapter, &json) == RLMESH_OK);
  rlmesh_bytes_free(json);
  rlmesh_adapter_free(adapter);
  int transform_frees = 0;
  RLMeshObsTransform* transform = NULL;
  RLMeshAdapter* alias = NULL;
  CHECK(rlmesh_obs_transform_new(NULL, &transform_frees, counted_free, &transform) ==
            RLMESH_ERR_TYPE &&
        transform_frees == 0);
  CHECK(rlmesh_obs_transform_new(copy_transform, &transform_frees, counted_free, &transform) ==
        RLMESH_OK);
  CHECK(rlmesh_ext_register_entrypoint("abi5:identity", transform) == RLMESH_OK);
  rlmesh_obs_transform_free(transform);
  CHECK(transform_frees == 0);
  RLMeshModelSpec* custom = custom_spec("abi5:identity");
  CHECK(rlmesh_model_spec_to_dict(custom, &converted) == RLMESH_ERR_INVALID_ARGUMENT && !converted);
  CHECK(rlmesh_adapters_resolve(tags, rlmesh_space_spec(space), rlmesh_space_spec(space), custom,
                                NULL, &alias) == RLMESH_OK);
  CHECK(rlmesh_adapter_transform_obs(alias, raw, &converted) == RLMESH_OK);
  CHECK(rlmesh_value_kind(converted) == RLMESH_VALUE_DICT);
  rlmesh_value_free(converted);
  rlmesh_adapter_free(alias);
  rlmesh_model_spec_free(custom);
  CHECK(transform_frees == 0);
  custom = custom_spec("abi5:unregistered:input");
  CHECK(rlmesh_adapters_resolve(tags, rlmesh_space_spec(space), rlmesh_space_spec(space), custom,
                                NULL, &alias) == RLMESH_ERR_INVALID_ARGUMENT &&
        !alias && rlmesh_last_error_class() == RLMESH_ERROR_CLASS_ADAPTER_RESOLUTION_ERROR);
  CHECK(strstr(rlmesh_last_error_message(), "trust_entrypoints") != NULL);
  RLMeshResolveOptions trusted = RLMESH_RESOLVE_OPTIONS_INIT;
  trusted.trust_entrypoints = true;
  CHECK(rlmesh_adapters_resolve(tags, rlmesh_space_spec(space), rlmesh_space_spec(space), custom,
                                &trusted, &alias) == RLMESH_ERR_INVALID_ARGUMENT &&
        !alias && rlmesh_last_error_class() == RLMESH_ERROR_CLASS_ADAPTER_RESOLUTION_ERROR);
  CHECK(strstr(rlmesh_last_error_message(), "unregistered custom input entrypoint") != NULL);
  rlmesh_model_spec_free(custom);
  RLMeshObsTransform* replacement = NULL;
  CHECK(rlmesh_obs_transform_new(identity, NULL, NULL, &replacement) == RLMESH_OK);
  CHECK(rlmesh_ext_register_entrypoint("abi5:identity", replacement) == RLMESH_OK &&
        transform_frees == 1);
  bool removed = true;
  CHECK(rlmesh_ext_unregister_entrypoint(NULL, NULL, &removed) == RLMESH_ERR_INVALID_ARGUMENT &&
        !removed);
  removed = true;
  CHECK(rlmesh_ext_unregister_entrypoint("", NULL, &removed) == RLMESH_ERR_INVALID_ARGUMENT &&
        !removed);
  CHECK(rlmesh_ext_unregister_entrypoint("abi5:identity", NULL, NULL) ==
        RLMESH_ERR_INVALID_ARGUMENT);
  CHECK(rlmesh_ext_unregister_entrypoint("abi5:unknown", NULL, &removed) == RLMESH_OK && !removed);
  RLMeshObsTransform* wrong = NULL;
  CHECK(rlmesh_obs_transform_new(copy_transform, NULL, NULL, &wrong) == RLMESH_OK);
  CHECK(rlmesh_ext_unregister_entrypoint("abi5:identity", wrong, &removed) == RLMESH_OK &&
        !removed);
  rlmesh_obs_transform_free(wrong);
  CHECK(rlmesh_ext_unregister_entrypoint("abi5:identity", replacement, &removed) == RLMESH_OK &&
        removed);
  CHECK(rlmesh_ext_unregister_entrypoint("abi5:identity", replacement, &removed) == RLMESH_OK &&
        !removed);
  rlmesh_obs_transform_free(replacement);

  int route_frees = 0;
  CHECK(rlmesh_obs_transform_new(copy_transform, &route_frees, counted_free, &transform) ==
        RLMESH_OK);
  CHECK(rlmesh_ext_register_entrypoint("abi5:route", transform) == RLMESH_OK);
  rlmesh_obs_transform_free(transform);
  custom = custom_spec("abi5:route");
  CHECK(rlmesh_adapters_resolve(tags, rlmesh_space_spec(space), rlmesh_space_spec(space), custom,
                                &trusted, &alias) == RLMESH_OK);
  CHECK(rlmesh_ext_unregister_entrypoint("abi5:route", NULL, &removed) == RLMESH_OK && removed);
  CHECK(route_frees == 0);
  RLMeshAdapter* absent = NULL;
  CHECK(rlmesh_adapters_resolve(tags, rlmesh_space_spec(space), rlmesh_space_spec(space), custom,
                                &trusted, &absent) == RLMESH_ERR_INVALID_ARGUMENT &&
        !absent && rlmesh_last_error_class() == RLMESH_ERROR_CLASS_ADAPTER_RESOLUTION_ERROR);
  CHECK(rlmesh_adapter_transform_obs(alias, raw, &converted) == RLMESH_OK);
  rlmesh_value_free(converted);
  rlmesh_adapter_free(alias);
  rlmesh_model_spec_free(custom);
  CHECK(route_frees == 1);
  int reentrant_frees = 0;
  for (int replace = 0; replace < 2; ++replace) {
    CHECK(rlmesh_obs_transform_new(copy_transform, &reentrant_frees, reentrant_free, &transform) ==
          RLMESH_OK);
    CHECK(rlmesh_ext_register_entrypoint("abi5:reentrant", transform) == RLMESH_OK);
    rlmesh_obs_transform_free(transform);
    if (replace) {
      CHECK(rlmesh_obs_transform_new(copy_transform, NULL, NULL, &transform) == RLMESH_OK);
      CHECK(rlmesh_ext_register_entrypoint("abi5:reentrant", transform) == RLMESH_OK);
      rlmesh_obs_transform_free(transform);
    } else {
      CHECK(rlmesh_ext_unregister_entrypoint("abi5:reentrant", NULL, &removed) == RLMESH_OK &&
            removed);
    }
  }
  CHECK(reentrant_frees == 2);
  CHECK(rlmesh_ext_unregister_entrypoint("abi5:reentrant", NULL, &removed) == RLMESH_OK && removed);

  RLMeshEnvVtable ev = RLMESH_ENV_VTABLE_INIT;
  ev.reset = reset;
  ev.step = step;
  RLMeshEnvAttributes attributes = RLMESH_ENV_ATTRIBUTES_INIT;
  attributes.observation_space = space;
  attributes.action_space = space;
  RLMeshEnv* env = NULL;
  CHECK(rlmesh_env_new(&ev, NULL, &attributes, &env) == RLMESH_OK);
  CHECK(rlmesh_adapters_tag(env, tags, NULL) == RLMESH_OK);
  RLMeshModelVtable policy = RLMESH_MODEL_VTABLE_INIT;
  policy.predict = predict;
  policy.workflow_edition = rlmesh_current_workflow_edition();
  RLMeshModelOptions mo = RLMESH_MODEL_OPTIONS_INIT;
  mo.spec = (RLMeshSpecArg){RLMESH_SPEC_KIND_MODEL_SPEC, spec};
  RLMeshModel* model = NULL;
  CHECK(rlmesh_model_new(&policy, NULL, &mo, &model) == RLMESH_OK);
  RLMeshRunResult* result = NULL;
  RLMeshRunOptions run = RLMESH_RUN_OPTIONS_INIT;
  run.close_env = false;
  CHECK(rlmesh_run(rlmesh_model_target(model), rlmesh_env_target(env), &run, &result) == RLMESH_OK);
  rlmesh_run_result_free(result);
  rlmesh_model_free(model);
  mo.spec = (RLMeshSpecArg){RLMESH_SPEC_KIND_NONE, NULL};
  CHECK(rlmesh_model_new(&policy, NULL, &mo, &model) == RLMESH_OK);
  CHECK(rlmesh_run(rlmesh_model_target(model), rlmesh_env_target(env), &run, &result) ==
            RLMESH_ERR_INVALID_ARGUMENT &&
        rlmesh_last_error_class() == RLMESH_ERROR_CLASS_ADAPTER_RESOLUTION_ERROR);
  rlmesh_model_free(model);
  mo.spec = (RLMeshSpecArg){RLMESH_SPEC_KIND_NO_ADAPTER, NULL};
  CHECK(rlmesh_model_new(&policy, NULL, &mo, &model) == RLMESH_OK);
  CHECK(rlmesh_run(rlmesh_model_target(model), rlmesh_env_target(env), &run, &result) == RLMESH_OK);
  rlmesh_run_result_free(result);
  rlmesh_model_free(model);
  rlmesh_env_free(env);
  rlmesh_space_free(space);
  rlmesh_env_tags_free(tags);
  rlmesh_model_spec_free(spec);
  rlmesh_value_free(raw);
  if (failures) return 1;
  puts("c_adapters OK");
  return 0;
}

static void layouts(void) {
  _Static_assert(sizeof(RLMeshAdvisory) == sizeof(((RLMeshAdvisory*)0)->struct_size) +
                                               sizeof(((RLMeshAdvisory*)0)->severity) +
                                               sizeof(((RLMeshAdvisory*)0)->_reserved) +
                                               sizeof(((RLMeshAdvisory*)0)->message),
                 "RLMeshAdvisory must have no implicit padding");
  _Static_assert(sizeof(RLMeshTagOptions) == sizeof(((RLMeshTagOptions*)0)->struct_size) +
                                                 sizeof(((RLMeshTagOptions*)0)->validate) +
                                                 sizeof(((RLMeshTagOptions*)0)->_reserved0) +
                                                 sizeof(((RLMeshTagOptions*)0)->_reserved1) +
                                                 sizeof(((RLMeshTagOptions*)0)->_reserved2),
                 "RLMeshTagOptions must have no implicit padding");
  _Static_assert(
      sizeof(RLMeshResolveOptions) == sizeof(((RLMeshResolveOptions*)0)->struct_size) +
                                          sizeof(((RLMeshResolveOptions*)0)->trust_entrypoints) +
                                          sizeof(((RLMeshResolveOptions*)0)->check_inverse) +
                                          sizeof(((RLMeshResolveOptions*)0)->_reserved0) +
                                          sizeof(((RLMeshResolveOptions*)0)->_reserved1),
      "RLMeshResolveOptions must have no implicit padding");
}
