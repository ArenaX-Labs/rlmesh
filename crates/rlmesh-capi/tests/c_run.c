#include <math.h>
#include <rlmesh.h>
#include <stdio.h>
#include <stdlib.h>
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
  int resets, steps, closes, starts, ends, episode_ends, hook_steps, frees, levels;
  bool abort_step;
  RLMeshRunHooks* hooks;
  RLMeshRunContext* context;
  RLMeshRunResult* retained;
} State;
static RLMeshStatus reset(void* ud, const int64_t* seed, const RLMeshValue* options,
                          RLMeshValue** obs, RLMeshValue** info) {
  State* s = (State*)ud;
  ++s->resets;
  (void)seed;
  (void)info;
  bool has = false;
  int64_t trial = 0;
  CHECK(rlmesh_trial_index(options, NULL, &has, &trial) == RLMESH_OK && has);
  CHECK(rlmesh_value_dict_contains_key(options, rlmesh_str("level"), &has) == RLMESH_OK);
  if (has) {
    const RLMeshValue* level = NULL;
    int64_t value = 0;
    CHECK(rlmesh_value_dict_get(options, rlmesh_str("level"), &level) == RLMESH_OK);
    CHECK(rlmesh_value_as_int(level, &value) == RLMESH_OK && value == 9);
    ++s->levels;
  }
  return rlmesh_value_int(0, obs);
}
static RLMeshStatus step(void* ud, const RLMeshValue* action, RLMeshValue** obs, double* reward,
                         bool* terminated, bool* truncated, RLMeshValue** info) {
  ++((State*)ud)->steps;
  (void)action;
  *reward = 3.0;
  *terminated = true;
  *truncated = false;
  RLMeshValue* success = NULL;
  CHECK(rlmesh_value_bool(true, &success) == RLMESH_OK);
  const RLMeshValue* vals[] = {success};
  RLMeshStr key = rlmesh_str("success");
  CHECK(rlmesh_value_dict(&key, vals, 1, info) == RLMESH_OK);
  rlmesh_value_free(success);
  return rlmesh_value_int(1, obs);
}
static RLMeshStatus add_level(void* ud, const RLMeshValue* episode, RLMeshValue** out) {
  (void)ud;
  bool has = false;
  CHECK(rlmesh_value_dict_contains_key(episode, rlmesh_str("episode_id"), &has) == RLMESH_OK &&
        has);
  RLMeshValue* nine = NULL;
  CHECK(rlmesh_value_int(9, &nine) == RLMESH_OK);
  RLMeshStr key = rlmesh_str("level");
  const RLMeshValue* vals[] = {nine};
  CHECK(rlmesh_value_dict(&key, vals, 1, out) == RLMESH_OK);
  rlmesh_value_free(nine);
  return RLMESH_OK;
}
static RLMeshStatus close_env(void* ud) {
  ++((State*)ud)->closes;
  return RLMESH_OK;
}
static int state_frees, replaced_state_frees;
static void old_state_free(void* value) {
  ++replaced_state_frees;
  free(value);
}
static void new_state_free(void* value) {
  ++state_frees;
  free(value);
}
static RLMeshStatus predict(void* ud, const RLMeshValue* obs, const RLMeshPredictContext* ctx,
                            RLMeshValue** action) {
  (void)ud;
  (void)obs;
  CHECK(ctx != NULL && ctx->predict_index == 0);
  int* value = malloc(sizeof(*value));
  CHECK(value != NULL);
  *value = 42;
  int before = state_frees;
  CHECK(rlmesh_episode_state_set(ctx->state, "owned", value, old_state_free) == RLMESH_OK);
  CHECK(rlmesh_episode_state_set(ctx->state, "owned", value, new_state_free) == RLMESH_OK);
  CHECK(replaced_state_frees == 0 && state_frees == before);
  void* read = NULL;
  CHECK(rlmesh_episode_state_get(ctx->state, "owned", &read) && read == value);
  CHECK(*(int*)read == 42);
  CHECK(rlmesh_episode_state_remove(ctx->state, "owned"));
  CHECK(replaced_state_frees == 0 && state_frees == before + 1);
  return rlmesh_value_int(0, action);
}
static RLMeshStatus start(void* ud, const RLMeshRunContext* ctx, RLMeshFlow* flow) {
  State* s = (State*)ud;
  ++s->starts;
  rlmesh_run_context_free(s->context);
  s->context = rlmesh_run_context_clone(ctx);
  uint64_t n = 0;
  CHECK(rlmesh_run_context_num_envs(ctx, &n) == RLMESH_OK && n == 1);
  CHECK(rlmesh_run_hooks_on_run_start(s->hooks, ctx, flow) == RLMESH_ERR_RUNTIME);
  return RLMESH_OK;
}
static RLMeshStatus on_step(void* ud, const RLMeshStepEvent* event, RLMeshFlow* flow) {
  (void)flow;
  State* s = (State*)ud;
  ++s->hook_steps;
  CHECK(event->struct_size == sizeof(*event) && event->step == 0 && event->terminated);
  CHECK(rlmesh_value_kind(event->action) == RLMESH_VALUE_INT);
  CHECK(rlmesh_value_kind(event->info) == RLMESH_VALUE_DICT);
  CHECK(event->context != NULL);
  CHECK(event->final_observation != NULL);
  bool equal = false;
  CHECK(rlmesh_step_event_equals(event, event, &equal) == RLMESH_OK && equal);
  if (s->abort_step) {
    rlmesh_callback_set_error_class(RLMESH_ERROR_CLASS_TYPE_ERROR, "hook abort");
    return RLMESH_ERR_TYPE;
  }
  return RLMESH_OK;
}
static RLMeshStatus episode_end(void* ud, const RLMeshEpisodeResult* e, RLMeshFlow* flow) {
  (void)flow;
  State* s = (State*)ud;
  ++s->episode_ends;
  CHECK(e->struct_size == sizeof(*e) && e->steps == 1 && e->reward == 3.0);
  return RLMESH_OK;
}
static RLMeshStatus end(void* ud, const RLMeshRunResult* r) {
  State* s = (State*)ud;
  ++s->ends;
  rlmesh_run_result_free(s->retained);
  s->retained = rlmesh_run_result_clone(r);
  if (s->abort_step) {
    rlmesh_callback_set_error_class(RLMESH_ERROR_CLASS_RUNTIME_ERROR, "end error loses");
    return RLMESH_ERR_RUNTIME;
  }
  return RLMESH_OK;
}
static void free_hooks(void* ud) { ++((State*)ud)->frees; }
static RLMeshStatus poison_error(void* user, const RLMeshRunContext* context, RLMeshFlow* flow) {
  (void)flow;
  (void)user;
  (void)context;
  rlmesh_callback_set_error_class(RLMESH_ERROR_CLASS_OS_ERROR, "unrelated stale error");
  return RLMESH_OK;
}
static RLMeshStatus silent_hook_failure(void* user, int64_t episode, const int64_t* seed,
                                        RLMeshFlow* flow) {
  (void)flow;
  (void)user;
  (void)episode;
  (void)seed;
  CHECK(rlmesh_last_error_message() == NULL);
  return RLMESH_ERR_MODEL;
}
typedef enum Ask { ASK_NOTHING, ASK_END, ASK_STOP } Ask;
/* An env that runs for six steps, a model that answers chunks, and hooks that ask for flows. */
typedef struct Script {
  int steps, resets, plans, chunks;
  size_t planned;
  Ask at_start, at_episode, at_step, at_end;
  const char* reason;
} Script;
static RLMeshStatus script_reset(void* ud, const int64_t* seed, const RLMeshValue* options,
                                 RLMeshValue** obs, RLMeshValue** info) {
  Script* s = (Script*)ud;
  (void)seed;
  (void)options;
  (void)info;
  ++s->resets;
  s->steps = 0;
  return rlmesh_value_int(0, obs);
}
static RLMeshStatus script_step(void* ud, const RLMeshValue* action, RLMeshValue** obs,
                                double* reward, bool* terminated, bool* truncated,
                                RLMeshValue** info) {
  Script* s = (Script*)ud;
  (void)action;
  (void)info;
  *reward = 1.0;
  *terminated = ++s->steps == 6;
  *truncated = false;
  return rlmesh_value_int(0, obs);
}
static RLMeshStatus script_plan(void* ud, const RLMeshValue* const* actions, size_t actions_len) {
  Script* s = (Script*)ud;
  ++s->plans;
  s->planned = actions_len;
  int64_t action = -1;
  for (size_t i = 0; i < actions_len; ++i)
    CHECK(rlmesh_value_as_int(actions[i], &action) == RLMESH_OK && action == (int64_t)i % 2);
  return RLMESH_OK;
}
static RLMeshStatus script_chunk(void* ud, const RLMeshValue* obs, uint32_t horizon,
                                 const RLMeshPredictContext* ctx, RLMeshValue** out) {
  (void)obs;
  (void)ctx;
  (void)horizon;
  ++((Script*)ud)->chunks;
  const int64_t data[] = {0, 1, 0, 1};
  const size_t shape[] = {4};
  RLMeshTensor* tensor = NULL;
  CHECK(rlmesh_tensor_new(data, sizeof(data), shape, 1, RLMESH_DTYPE_INT64, &tensor) == RLMESH_OK);
  RLMeshStatus status = rlmesh_value_tensor(tensor, out);
  rlmesh_tensor_free(tensor);
  return status;
}
static RLMeshStatus script_predict(void* ud, const RLMeshValue* obs,
                                   const RLMeshPredictContext* ctx, RLMeshValue** out) {
  (void)ud;
  (void)obs;
  (void)ctx;
  return rlmesh_value_int(0, out);
}
static RLMeshStatus ask(Ask what, const char* reason, RLMeshFlow* flow) {
  CHECK(rlmesh_flow_kind(flow) == RLMESH_FLOW_KIND_CONTINUE);
  if (what == ASK_END) return rlmesh_flow_end_episode(flow, reason);
  if (what == ASK_STOP) return rlmesh_flow_stop(flow, reason);
  return RLMESH_OK;
}
static RLMeshStatus script_start(void* ud, const RLMeshRunContext* ctx, RLMeshFlow* flow) {
  (void)ctx;
  return ask(((Script*)ud)->at_start, ((Script*)ud)->reason, flow);
}
static RLMeshStatus script_episode(void* ud, int64_t episode, const int64_t* seed,
                                   RLMeshFlow* flow) {
  (void)episode;
  (void)seed;
  return ask(((Script*)ud)->at_episode, ((Script*)ud)->reason, flow);
}
static RLMeshStatus script_on_step(void* ud, const RLMeshStepEvent* event, RLMeshFlow* flow) {
  return ask(event->step == 1 ? ((Script*)ud)->at_step : ASK_NOTHING, ((Script*)ud)->reason, flow);
}
static RLMeshStatus script_end(void* ud, const RLMeshEpisodeResult* result, RLMeshFlow* flow) {
  CHECK((result->end_reason != NULL) == (((Script*)ud)->at_step == ASK_END));
  return ask(((Script*)ud)->at_end, ((Script*)ud)->reason, flow);
}
static RLMeshEnv* script_env(Script* s, const char* key, double number) {
  RLMeshDiscrete* space = NULL;
  CHECK(rlmesh_discrete_new(2, NULL, &space) == RLMESH_OK);
  RLMeshEnvAttributes attrs = RLMESH_ENV_ATTRIBUTES_INIT;
  attrs.observation_space = space;
  attrs.action_space = space;
  RLMeshValue *value = NULL, *metadata = NULL;
  if (key) {
    CHECK((number == (double)(int64_t)number ? rlmesh_value_int((int64_t)number, &value)
                                             : rlmesh_value_float(number, &value)) == RLMESH_OK);
    RLMeshStr name = rlmesh_str(key);
    const RLMeshValue* values[] = {value};
    CHECK(rlmesh_value_dict(&name, values, 1, &metadata) == RLMESH_OK);
    attrs.metadata = metadata;
  }
  RLMeshEnvVtable vt = RLMESH_ENV_VTABLE_INIT;
  vt.reset = script_reset;
  vt.step = script_step;
  vt.plan = script_plan;
  RLMeshEnv* env = NULL;
  CHECK(rlmesh_env_new(&vt, s, &attrs, &env) == RLMESH_OK);
  rlmesh_value_free(metadata);
  rlmesh_value_free(value);
  rlmesh_space_free(space);
  return env;
}
static RLMeshModel* script_model(Script* s) {
  RLMeshModelVtable vt = RLMESH_MODEL_VTABLE_INIT;
  vt.predict = script_predict;
  vt.predict_chunk = script_chunk;
  vt.has_native_chunk = true;
  vt.native_chunk = 4;
  RLMeshModel* model = NULL;
  CHECK(rlmesh_model_new(&vt, s, NULL, &model) == RLMESH_OK);
  return model;
}
static void stop_reason_is(const RLMeshRunResult* result, const char* expected) {
  bool has = false;
  RLMeshBytes text = {NULL, 0, 0};
  CHECK(rlmesh_run_result_stop_reason(result, &has, &text) == RLMESH_OK);
  CHECK(has == (expected != NULL));
  if (has && expected)
    CHECK(text.len == strlen(expected) && memcmp(text.data, expected, text.len) == 0);
  rlmesh_bytes_free(text);
}
static void hooks_end_episodes_and_stop_runs(void) {
  static const struct {
    Script script;
    size_t episodes;
    const char *end_reason, *stop_reason;
  } cases[] = {
      {{.at_step = ASK_END, .reason = "far enough"}, 2, "far enough", NULL},
      {{.at_step = ASK_END}, 2, "ended by a run hook", NULL},
      {{.at_episode = ASK_STOP, .reason = "no"}, 1, "no", "no"},
      {{.at_step = ASK_STOP, .reason = "seen it"}, 1, "seen it", "seen it"},
      {{.at_end = ASK_STOP, .reason = "one is enough"}, 1, NULL, "one is enough"},
      {{.at_start = ASK_STOP}, 0, NULL, "stopped by a run hook"},
  };
  RLMeshRunHooksVtable hv = RLMESH_RUN_HOOKS_VTABLE_INIT;
  hv.on_run_start = script_start;
  hv.on_episode_start = script_episode;
  hv.on_step = script_on_step;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    Script s = cases[i].script;
    hv.on_episode_end = s.at_episode || s.at_step == ASK_STOP ? NULL : script_end;
    RLMeshEnv* env = script_env(&s, NULL, 0);
    RLMeshRunHooks* hooks = NULL;
    CHECK(rlmesh_run_hooks_new(&hv, &s, &hooks) == RLMESH_OK);
    RLMeshRunOptions o = RLMESH_RUN_OPTIONS_INIT;
    o.episodes = 2; /* a number other than 0 needs no flag */
    o.hooks = hooks;
    RLMeshRunResult* result = NULL;
    CHECK(rlmesh_run(RLMESH_RANDOM_SAMPLE, rlmesh_env_target(env), &o, &result) == RLMESH_OK);
    CHECK(rlmesh_run_result_num_episodes(result) == cases[i].episodes);
    stop_reason_is(result, cases[i].stop_reason);
    for (size_t e = 0; e < cases[i].episodes; ++e) {
      RLMeshEpisodeResult episode = RLMESH_EPISODE_RESULT_INIT;
      CHECK(rlmesh_run_result_episodes_get(result, e, &episode) == RLMESH_OK);
      CHECK(cases[i].end_reason ? episode.end_reason && episode.truncated &&
                                      strcmp(episode.end_reason, cases[i].end_reason) == 0
                                : !episode.end_reason && episode.terminated);
    }
    rlmesh_run_result_free(result);
    rlmesh_run_hooks_free(hooks);
    rlmesh_env_free(env);
  }
  for (int at_end = 0; at_end < 2; ++at_end) {
    Script s = {.at_start = at_end ? ASK_NOTHING : ASK_END,
                .at_end = at_end ? ASK_END : ASK_NOTHING};
    hv.on_episode_end = script_end;
    RLMeshEnv* env = script_env(&s, NULL, 0);
    RLMeshRunHooks* hooks = NULL;
    CHECK(rlmesh_run_hooks_new(&hv, &s, &hooks) == RLMESH_OK);
    RLMeshRunOptions o = RLMESH_RUN_OPTIONS_INIT;
    o.hooks = hooks;
    RLMeshRunResult* result = NULL;
    CHECK(rlmesh_run(RLMESH_RANDOM_SAMPLE, rlmesh_env_target(env), &o, &result) ==
          RLMESH_ERR_RUNTIME);
    CHECK(strstr(rlmesh_last_error_message(), "cannot end an episode") != NULL);
    rlmesh_run_hooks_free(hooks);
    rlmesh_env_free(env);
  }
  Script s = {.at_episode = ASK_END, .reason = "by hand"};
  RLMeshRunHooks* hooks = NULL;
  CHECK(rlmesh_run_hooks_new(&hv, &s, &hooks) == RLMESH_OK);
  RLMeshFlow* flow = NULL;
  CHECK(rlmesh_flow_new(&flow) == RLMESH_OK && rlmesh_flow_kind(flow) == RLMESH_FLOW_KIND_CONTINUE);
  CHECK(rlmesh_run_hooks_on_episode_start(hooks, 0, NULL, flow) == RLMESH_OK);
  CHECK(rlmesh_flow_kind(flow) == RLMESH_FLOW_KIND_END_EPISODE);
  bool has = false;
  RLMeshBytes text = {NULL, 0, 0};
  CHECK(rlmesh_flow_reason(flow, &has, &text) == RLMESH_OK && has && text.len == 7);
  rlmesh_bytes_free(text);
  s.at_episode = ASK_NOTHING;
  CHECK(rlmesh_run_hooks_on_episode_start(hooks, 0, NULL, flow) == RLMESH_OK);
  CHECK(rlmesh_flow_kind(flow) == RLMESH_FLOW_KIND_CONTINUE);
  s.at_end = ASK_STOP;
  RLMeshEpisodeResult episode = RLMESH_EPISODE_RESULT_INIT;
  CHECK(rlmesh_run_hooks_on_episode_end(hooks, &episode, flow) == RLMESH_OK);
  CHECK(rlmesh_flow_kind(flow) == RLMESH_FLOW_KIND_STOP);
  rlmesh_flow_free(flow);
  rlmesh_run_hooks_free(hooks);
}
static void a_clock_sets_the_cadence_and_the_result_says_so(void) {
  Script s = {0};
  RLMeshModel* model = script_model(&s);
  RLMeshEnv* env = script_env(&s, NULL, 0);
  RLMeshClock clock = RLMESH_CLOCK_INIT;
  clock.replan_every = rlmesh_clock_span_ticks(3);
  clock.latency = rlmesh_clock_span_seconds(0.1);
  RLMeshRunOptions o = RLMESH_RUN_OPTIONS_INIT;
  o.clock = &clock;
  RLMeshRunResult* result = NULL;
  CHECK(rlmesh_model_run(model, rlmesh_env_target(env), &o, &result) ==
        RLMESH_ERR_INVALID_ARGUMENT);
  CHECK(strstr(rlmesh_last_error_message(), "declares no tick rate") != NULL && s.resets == 0);
  clock.has_tick_hz = true;
  clock.tick_hz = 20.0;
  CHECK(rlmesh_model_run(model, rlmesh_env_target(env), &o, &result) == RLMESH_OK);
  bool has = false;
  RLMeshClockSummary summary = RLMESH_CLOCK_SUMMARY_INIT;
  CHECK(rlmesh_run_result_clock(result, &has, &summary) == RLMESH_OK && has);
  CHECK(summary.kind == RLMESH_CLOCK_KIND_STEPPED && summary.replan_every == 3 &&
        summary.latency == 2 && summary.env_chunk == 1);
  CHECK(summary.has_model_chunk && summary.model_chunk == 4 && !summary.note);
  CHECK(summary.has_tick_hz && summary.tick_hz == 20.0 && summary.tick_hz_given);
  CHECK(summary.transport && summary.transport->plays + summary.transport->stepped_ticks > 0);
  CHECK(summary.transport->played_ticks + summary.transport->stepped_ticks == 6);
  RLMeshBytes text = {NULL, 0, 0};
  CHECK(rlmesh_clock_summary_str(&summary, &text) == RLMESH_OK && text.len > 0 &&
        memcmp(text.data, "clock     stepped", 17) == 0);
  rlmesh_bytes_free(text);
  CHECK(rlmesh_env_transport_str(summary.transport, &text) == RLMESH_OK && text.len > 0);
  rlmesh_bytes_free(text);
  bool equal = false;
  RLMeshClockSummary other = summary;
  CHECK(rlmesh_clock_summary_equals(&summary, &other, &equal) == RLMESH_OK && equal);
  other.note = "changed";
  CHECK(rlmesh_clock_summary_equals(&summary, &other, &equal) == RLMESH_OK && !equal);
  /* A result built from the lent parts is the result they came from. */
  RLMeshEpisodeResult episode = RLMESH_EPISODE_RESULT_INIT;
  CHECK(rlmesh_run_result_episodes_get(result, 0, &episode) == RLMESH_OK);
  episode.end_reason = "authored";
  const RLMeshEpisodeResult* episodes[] = {&episode};
  RLMeshRunResultOptions ro = RLMESH_RUN_RESULT_OPTIONS_INIT;
  ro.episodes = episodes;
  ro.episodes_len = 1;
  ro.stop_reason = "copied";
  ro.clock = &summary;
  RLMeshRunResult* built = NULL;
  CHECK(rlmesh_run_result_new(&ro, &built) == RLMESH_OK);
  rlmesh_run_result_free(result);
  stop_reason_is(built, "copied");
  RLMeshClockSummary kept = RLMESH_CLOCK_SUMMARY_INIT;
  CHECK(rlmesh_run_result_clock(built, &has, &kept) == RLMESH_OK && has);
  CHECK(kept.latency == 2 && kept.transport &&
        kept.transport->played_ticks + kept.transport->stepped_ticks == 6);
  CHECK(rlmesh_run_result_episodes_get(built, 0, &episode) == RLMESH_OK &&
        strcmp(episode.end_reason, "authored") == 0);
  rlmesh_run_result_free(built);

  Script quiet = {0};
  RLMeshRunHooksVtable hv = RLMESH_RUN_HOOKS_VTABLE_INIT;
  hv.on_step = script_on_step;
  RLMeshRunHooks* hooks = NULL;
  CHECK(rlmesh_run_hooks_new(&hv, &quiet, &hooks) == RLMESH_OK);
  o.hooks = hooks;
  CHECK(rlmesh_model_run(model, rlmesh_env_target(env), &o, &result) == RLMESH_OK);
  CHECK(rlmesh_run_result_clock(result, &has, &summary) == RLMESH_OK && has);
  CHECK(summary.transport->kind == RLMESH_TRANSPORT_KIND_PER_TICK &&
        summary.transport->has_reason &&
        summary.transport->reason == RLMESH_PER_TICK_REASON_REACHES_ENV);
  rlmesh_run_result_free(result);
  rlmesh_run_hooks_free(hooks);

  RLMeshClock same = clock;
  CHECK(rlmesh_clock_equals(&clock, &same, &equal) == RLMESH_OK && equal);
  same.latency = rlmesh_clock_span_ticks(1);
  CHECK(rlmesh_clock_equals(&clock, &same, &equal) == RLMESH_OK && !equal);
  CHECK(rlmesh_clock_repr(&same, &text) == RLMESH_OK && text.len > 0);
  rlmesh_bytes_free(text);
  clock.kind = RLMESH_CLOCK_KIND_INVALID;
  CHECK(rlmesh_clock_repr(&clock, &text) == RLMESH_ERR_INVALID_ARGUMENT);
  same.replan_every.kind = RLMESH_CLOCK_SPAN_KIND_INVALID;
  CHECK(rlmesh_clock_repr(&same, &text) == RLMESH_ERR_INVALID_ARGUMENT);
  CHECK(strcmp(rlmesh_clock_kind_str(RLMESH_CLOCK_KIND_STEPPED), "stepped") == 0);
  CHECK(strcmp(rlmesh_transport_kind_str(RLMESH_TRANSPORT_KIND_PER_TICK), "per_tick") == 0);
  rlmesh_env_free(env);
  rlmesh_model_free(model);
}
static void an_env_that_declares_a_chunk_takes_plans(void) {
  Script s = {0};
  RLMeshModel* model = script_model(&s);
  RLMeshEnv* env = script_env(&s, RLMESH_ENV_CHUNK_KEY, 2);
  RLMeshRunResult* result = NULL;
  CHECK(rlmesh_model_run(model, rlmesh_env_target(env), NULL, &result) == RLMESH_OK);
  CHECK(s.plans == 3 && s.planned == 2);
  rlmesh_run_result_free(result);
  RLMeshBindOptions bo = RLMESH_BIND_OPTIONS_INIT;
  bo.has_replan_every = true;
  bo.replan_every = 4;
  RLMeshBinding* binding = NULL;
  const char* unknown[] = {"no-such-suite"};
  bo.suites = unknown;
  bo.suites_len = 1;
  CHECK(rlmesh_model_bind(model, rlmesh_env_target(env), &bo, &binding) ==
        RLMESH_ERR_INVALID_ARGUMENT);
  bo.suites = NULL;
  bo.suites_len = 0;
  CHECK(rlmesh_model_bind(model, rlmesh_env_target(env), &bo, &binding) == RLMESH_OK);
  s.chunks = 0;
  RLMeshValue *obs = NULL, *info = NULL;
  CHECK(rlmesh_binding_reset(binding, NULL, NULL, &obs, &info) == RLMESH_OK);
  rlmesh_value_free(obs);
  rlmesh_value_free(info);
  for (int i = 0; i < 6; ++i) {
    double reward = 0;
    bool terminated = false, truncated = false;
    CHECK(rlmesh_binding_step(binding, NULL, &obs, &reward, &terminated, &truncated, &info) ==
          RLMESH_OK);
    rlmesh_value_free(obs);
    rlmesh_value_free(info);
  }
  CHECK(s.chunks == 2);
  rlmesh_binding_free(binding);
  RLMeshRunOptions o = RLMESH_RUN_OPTIONS_INIT;
  o.suites = unknown;
  o.suites_len = 1;
  CHECK(rlmesh_model_run(model, rlmesh_env_target(env), &o, &result) ==
        RLMESH_ERR_INVALID_ARGUMENT);
  rlmesh_env_free(env);
  env = script_env(&s, RLMESH_ENV_TICK_HZ_KEY, 12.5);
  RLMeshClock clock = RLMESH_CLOCK_INIT;
  clock.replan_every = rlmesh_clock_span_seconds(0.16);
  o = (RLMeshRunOptions)RLMESH_RUN_OPTIONS_INIT;
  o.clock = &clock;
  CHECK(rlmesh_model_run(model, rlmesh_env_target(env), &o, &result) == RLMESH_OK);
  bool has = false;
  RLMeshClockSummary summary = RLMESH_CLOCK_SUMMARY_INIT;
  CHECK(rlmesh_run_result_clock(result, &has, &summary) == RLMESH_OK && has);
  CHECK(summary.replan_every == 2 && summary.tick_hz == 12.5 && !summary.tick_hz_given);
  rlmesh_run_result_free(result);
  rlmesh_env_free(env);
  rlmesh_model_free(model);
}
int main(void) {
  hooks_end_episodes_and_stop_runs();
  a_clock_sets_the_cadence_and_the_result_says_so();
  an_env_that_declares_a_chunk_takes_plans();
  State s = {0};
  RLMeshDiscrete* space = NULL;
  CHECK(rlmesh_discrete_new(2, NULL, &space) == RLMESH_OK);
  RLMeshEnvVtable ev = RLMESH_ENV_VTABLE_INIT;
  ev.reset = reset;
  ev.step = step;
  ev.close = close_env;
  RLMeshEnvAttributes attrs = RLMESH_ENV_ATTRIBUTES_INIT;
  attrs.observation_space = space;
  attrs.action_space = space;
  attrs.id = "C-Run-v1";
  RLMeshValue* reset_option = NULL;
  RLMeshValue* metadata = NULL;
  CHECK(rlmesh_value_text(rlmesh_str("trial_index"), &reset_option) == RLMESH_OK);
  RLMeshStr reset_key = rlmesh_str(RLMESH_ENV_RESET_OPTIONS_KEY);
  const RLMeshValue* reset_vals[] = {reset_option};
  CHECK(rlmesh_value_dict(&reset_key, reset_vals, 1, &metadata) == RLMESH_OK);
  attrs.metadata = metadata;
  RLMeshEnv* env = NULL;
  CHECK(rlmesh_env_new(&ev, &s, &attrs, &env) == RLMESH_OK);
  rlmesh_space_free(space);
  rlmesh_value_free(metadata);
  rlmesh_value_free(reset_option);
  RLMeshModelVtable mv = RLMESH_MODEL_VTABLE_INIT;
  mv.predict = predict;
  mv.context_corners = RLMESH_CORNER_PREDICT;
  mv.reset_options = add_level;
  RLMeshModel* model = NULL;
  CHECK(rlmesh_model_new(&mv, NULL, NULL, &model) == RLMESH_OK);
  RLMeshRunHooksVtable hv = RLMESH_RUN_HOOKS_VTABLE_INIT;
  hv.on_run_start = start;
  hv.on_step = on_step;
  hv.on_episode_end = episode_end;
  hv.on_run_end = end;
  hv.free_user_data = free_hooks;
  CHECK(rlmesh_run_hooks_new(&hv, &s, &s.hooks) == RLMESH_OK);
  RLMeshRunOptions o = RLMESH_RUN_OPTIONS_INIT;
  int64_t seeds[] = {-7, 12};
  o.seeds = seeds;
  o.seeds_len = 2;
  o.hooks = s.hooks;
  o.trial_index_base = 19;
  RLMeshRunResult* result = NULL;
  CHECK(rlmesh_model_run(model, rlmesh_env_target(env), &o, &result) == RLMESH_OK);
  CHECK(s.starts == 1 && s.ends == 1 && s.episode_ends == 2 && s.hook_steps == 2 && s.closes == 0);
  CHECK(s.levels == 2);
  CHECK(rlmesh_run_result_num_episodes(result) == 2 && rlmesh_run_result_total_steps(result) == 2 &&
        rlmesh_run_result_mean_reward(result) == 3.0);
  double rate = 0.0;
  CHECK(rlmesh_run_result_success_rate(result, &rate) && rate == 1.0);
  bool has_clock = false;
  CHECK(rlmesh_run_result_clock(result, NULL, NULL) == RLMESH_ERR_INVALID_ARGUMENT);
  RLMeshClockSummary followed = RLMESH_CLOCK_SUMMARY_INIT;
  CHECK(rlmesh_run_result_clock(result, &has_clock, &followed) == RLMESH_OK && has_clock &&
        followed.replan_every == 1 && !followed.has_model_chunk);
  RLMeshEpisodeResult e = RLMESH_EPISODE_RESULT_INIT;
  CHECK(rlmesh_run_result_episodes_get(result, 1, &e) == RLMESH_OK);
  CHECK(e.index == 1 && e.has_seed && e.seed == 12 && e.has_trial && e.trial == 20);
  e.struct_size = 0;
  CHECK(rlmesh_run_result_episodes_get(result, 0, &e) == RLMESH_ERR_INVALID_ARGUMENT);
  e.struct_size = sizeof(e);
  CHECK(rlmesh_run_result_episodes_get(result, 2, &e) == RLMESH_ERR_INVALID_ARGUMENT);
  CHECK(rlmesh_run_result_equals(result, s.retained));
  rlmesh_run_result_free(result);
  o.hooks = NULL;
  CHECK(rlmesh_run(RLMESH_RANDOM_SAMPLE, rlmesh_env_target(env), &o, &result) == RLMESH_OK);
  CHECK(rlmesh_run_result_num_episodes(result) == 2);
  rlmesh_run_result_free(result);
  o.has_episodes = true;
  o.episodes = 1;
  CHECK(rlmesh_model_run(model, rlmesh_env_target(env), &o, &result) ==
            RLMESH_ERR_INVALID_ARGUMENT &&
        result == NULL);
  o.seeds = NULL;
  o.seeds_len = 0;
  o.has_max_episode_seconds = true;
  o.max_episode_seconds = NAN;
  CHECK(rlmesh_model_run(model, rlmesh_env_target(env), &o, &result) ==
            RLMESH_ERR_INVALID_ARGUMENT &&
        result == NULL);
  o.max_episode_seconds = INFINITY;
  CHECK(rlmesh_model_run(model, rlmesh_env_target(env), &o, &result) == RLMESH_OK);
  rlmesh_run_result_free(result);
  struct Extended {
    RLMeshRunOptions options;
    uint64_t tail;
  } ex = {RLMESH_RUN_OPTIONS_INIT, 1};
  ex.options.struct_size = sizeof(ex);
  CHECK(rlmesh_run(RLMESH_RANDOM_SAMPLE, rlmesh_env_target(env), &ex.options, &result) ==
        RLMESH_ERR_TYPE);
  ex.tail = 0;
  ex.options.has_episodes = true;
  ex.options.episodes = 0;
  CHECK(rlmesh_run(RLMESH_RANDOM_SAMPLE, rlmesh_env_target(env), &ex.options, &result) ==
            RLMESH_OK &&
        rlmesh_run_result_num_episodes(result) == 0);
  rlmesh_run_result_free(result);
  RLMeshRunOptions zero = {0};
  CHECK(rlmesh_run(RLMESH_RANDOM_SAMPLE, rlmesh_env_target(env), &zero, &result) ==
        RLMESH_ERR_INVALID_ARGUMENT);
  RLMeshEnvTarget invalid = {RLMESH_ENV_TARGET_KIND_INVALID, NULL, NULL};
  CHECK(rlmesh_run(RLMESH_RANDOM_SAMPLE, invalid, NULL, &result) == RLMESH_ERR_INVALID_ARGUMENT);
  o.hooks = s.hooks;
  s.abort_step = true;
  CHECK(rlmesh_model_run(model, rlmesh_env_target(env), &o, &result) == RLMESH_ERR_TYPE &&
        result == NULL);
  CHECK(strcmp(rlmesh_last_error_message(), "hook abort") == 0 && s.ends == 2);
  s.abort_step = false;
  RLMeshBindOptions bo = RLMESH_BIND_OPTIONS_INIT;
  bo.hooks = s.hooks;
  int starts = s.starts, ends = s.ends, episode_ends = s.episode_ends, hook_steps = s.hook_steps;
  RLMeshBinding* binding = NULL;
  CHECK(rlmesh_model_bind(model, rlmesh_env_target(env), &bo, &binding) == RLMESH_OK);
  CHECK(s.starts == starts + 1 && s.ends == ends);
  CHECK(rlmesh_model_run(model, rlmesh_env_target(env), &o, &result) == RLMESH_ERR_RUNTIME);
  int64_t seed = 2;
  RLMeshValue *obs = NULL, *info = NULL, *seven = NULL, *options = NULL;
  CHECK(rlmesh_value_int(7, &seven) == RLMESH_OK);
  RLMeshStr trial_key = rlmesh_str("trial_index");
  const RLMeshValue* trial_values[] = {seven};
  CHECK(rlmesh_value_dict(&trial_key, trial_values, 1, &options) == RLMESH_OK);
  bool done = false;
  CHECK(rlmesh_binding_done(binding, &done) == RLMESH_OK && done);
  CHECK(rlmesh_binding_reset(binding, &seed, options, &obs, &info) == RLMESH_OK);
  CHECK(rlmesh_binding_done(binding, &done) == RLMESH_OK && !done);
  rlmesh_value_free(obs);
  rlmesh_value_free(info);
  double reward = 0;
  bool terminated = false, truncated = true;
  CHECK(rlmesh_binding_step(binding, NULL, &obs, &reward, &terminated, &truncated, &info) ==
        RLMESH_OK);
  CHECK(reward == 3.0 && terminated && !truncated);
  rlmesh_value_free(obs);
  rlmesh_value_free(info);
  CHECK(rlmesh_binding_done(binding, &done) == RLMESH_OK && done);
  uint64_t lanes = 0;
  CHECK(rlmesh_binding_num_envs(binding, &lanes) == RLMESH_OK && lanes == 1);
  CHECK(rlmesh_binding_close(binding) == RLMESH_OK && s.closes == 0);
  CHECK(rlmesh_binding_close(binding) == RLMESH_OK);
  CHECK(s.hook_steps == hook_steps + 1 && s.episode_ends == episode_ends + 1 &&
        s.ends == ends + 1 && rlmesh_run_result_num_episodes(s.retained) == 1);
  CHECK(rlmesh_binding_reset(binding, NULL, options, &obs, &info) == RLMESH_ERR_RUNTIME);
  rlmesh_binding_free(binding);
  rlmesh_value_free(options);
  rlmesh_value_free(seven);
  RLMeshRunHooksVtable stale_vt = RLMESH_RUN_HOOKS_VTABLE_INIT;
  stale_vt.on_run_start = poison_error;
  stale_vt.on_episode_start = silent_hook_failure;
  RLMeshRunHooks* stale_hooks = NULL;
  CHECK(rlmesh_run_hooks_new(&stale_vt, NULL, &stale_hooks) == RLMESH_OK);
  o.hooks = stale_hooks;
  CHECK(rlmesh_run(RLMESH_RANDOM_SAMPLE, rlmesh_env_target(env), &o, &result) ==
        RLMESH_ERR_INTERNAL);
  CHECK(result == NULL && rlmesh_last_error_class() == RLMESH_ERROR_CLASS_RLMESH_EXCEPTION);
  CHECK(strcmp(rlmesh_last_error_message(), "callback failed with status 4") == 0);
  rlmesh_run_hooks_free(stale_hooks);
  o.close_env = true;
  o.hooks = NULL;
  CHECK(rlmesh_run(RLMESH_RANDOM_SAMPLE, rlmesh_env_target(env), &o, &result) == RLMESH_OK &&
        s.closes == 1);
  rlmesh_run_result_free(result);
  RLMeshTelemetryRow* row = NULL;
  CHECK(rlmesh_telemetry_row_new("env.step", "env", "rpc.total", "ms", 2, 1, 1, 1, 1, &row) ==
        RLMESH_OK);
  const RLMeshTelemetryRow* rows[] = {row};
  const RLMeshEpisodeResult* episodes[] = {&e};
  RLMeshRunResultOptions ro = RLMESH_RUN_RESULT_OPTIONS_INIT;
  ro.episodes = episodes;
  ro.episodes_len = 1;
  ro.telemetry = rows;
  ro.telemetry_len = 1;
  CHECK(rlmesh_run_result_new(&ro, &result) == RLMESH_OK);
  rlmesh_telemetry_row_free(row);
  row = NULL;
  CHECK(rlmesh_run_result_telemetry_get(result, 0, &row) == RLMESH_OK &&
        rlmesh_telemetry_row_count(row) == 2);
  rlmesh_telemetry_row_free(row);
  RLMeshBytes text = {NULL, 0, 0};
  CHECK(rlmesh_run_result_format_telemetry(result, &text) == RLMESH_OK && text.len > 0);
  rlmesh_bytes_free(text);
  rlmesh_run_result_free(result);
  rlmesh_run_result_free(s.retained);
  rlmesh_run_context_free(s.context);
  rlmesh_run_hooks_free(s.hooks);
  CHECK(s.frees == 1);
  rlmesh_model_free(model);
  rlmesh_env_free(env);
  if (failures == 0) puts("C facade run OK");
  return failures ? 1 : 0;
}
