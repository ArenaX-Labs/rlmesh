#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <random>
#include <rlmesh.hpp>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_set>

#include "cpp_with.hpp"
#if defined(__unix__) || defined(__APPLE__)
#include <signal.h>
#endif
#define CHECK(condition)                                                   \
  do {                                                                     \
    if (!(condition)) {                                                    \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
      std::abort();                                                        \
    }                                                                      \
  } while (false)
using namespace rlmesh;
using namespace rlmesh::spaces;
namespace {
static_assert(std::is_same_v<std::iterator_traits<Dict::key_iterator>::iterator_category,
                             std::random_access_iterator_tag>);
static_assert(!std::is_copy_constructible_v<Env>);
static_assert(!std::is_copy_constructible_v<Binding>);
static_assert(!std::is_copy_constructible_v<RemoteEnv>);
static_assert(std::is_copy_constructible_v<Model>);
static_assert(std::is_copy_constructible_v<ext::CancelToken>);
static_assert(std::is_nothrow_move_constructible_v<ext::CancelToken>);
static_assert(std::is_constructible_v<ServedEnv, Env&>);
static_assert(std::is_constructible_v<ServedEnv, VectorEnv&>);
static_assert(std::is_constructible_v<ServedEnv, rlmesh::Span<const Env>&>);
static_assert(!std::is_constructible_v<ServedEnv, Env&&>);
static_assert(!std::is_constructible_v<ServedEnv, const Env&&>);
static_assert(!std::is_constructible_v<ServedEnv, VectorEnv&&>);
static_assert(!std::is_constructible_v<ServedEnv, const VectorEnv&&>);
static_assert(!std::is_constructible_v<ServedEnv, rlmesh::Span<const Env>&&>);
static_assert(!std::is_constructible_v<ServedEnv, const rlmesh::Span<const Env>&&>);
static_assert(!std::is_constructible_v<ServedEnv, std::vector<Env>&&>);
static_assert(!std::is_constructible_v<ServedEnv, const std::vector<Env>&&>);
static_assert(!std::is_constructible_v<Value, std::nullptr_t>);
static_assert(!std::is_constructible_v<Value, char>);
static_assert(std::is_constructible_v<Value, unsigned char>);

struct Counter {
  int steps = 0, closes = 0;
  Space observation_space() const { return Discrete(10); }
  Space action_space() const { return Discrete(10); }
  std::optional<std::string> id() const { return "CppCounter-v0"; }
  ResetResult reset(std::optional<int64_t>, const InfoDict&) {
    steps = 0;
    return {0, {}};
  }
  StepResult step(const Value& action) {
    assert(!action.is_none());
    ++steps;
    return {steps, 1.0, steps >= 2, false, {{"is_success", true}}};
  }
  std::optional<Value> render() { return Value(steps); }
  void close() { ++closes; }
};
struct Greedy {
  int* ends = nullptr;
  Value predict(const Value&) { return Value(0); }
  void on_episode_end() {
    if (ends) ++*ends;
  }
};
struct Factory : EnvFactory<Factory> {
  int builds = 0, prepares = 0;
  MadeEnv make(const Kwargs&) {
    ++builds;
    return Env(Counter{});
  }
  void prepare() { ++prepares; }
  static std::vector<std::string> reset_options() { return {"trial_index"}; }
  static std::optional<std::vector<Variant>> enumerate_variants() {
    return std::vector<Variant>{[&] {
      rlmesh::Variant value{};
      value.id = "default";
      value.params = {};
      return value;
    }()};
  }
};
struct Loaded {
  static constexpr std::array load_keys{types::LoadKey{"weight", true}};
  int64_t weight = 0;
  void load(const Kwargs& k) { weight = k.at("weight").as_int(); }
  Value predict(const Value&) { return weight; }
};
struct Hooks : RunHooks {
  int starts = 0, steps = 0, ends = 0;
  std::shared_ptr<RunContext> kept;
  void on_run_start(std::shared_ptr<RunContext> c) override {
    ++starts;
    kept = std::move(c);
  }
  void on_step(const StepEvent& e) override {
    ++steps;
    assert(e.reward == 1);
    assert(e.final_observation.has_value() == (e.terminated || e.truncated));
  }
  void on_run_end(const RunResult& r) override {
    ++ends;
    assert(r.num_episodes() == 2);
  }
};
struct OwnError : TypeError {
  int tag;
  explicit OwnError(int n) : TypeError("author exception"), tag(n) {}
};
void tensors_from_braces_keep_their_type() {
  const float x = 1.5f;
  assert(rlmesh::Tensor({x}).dtype() == rlmesh::DType::Float32);
  assert(rlmesh::Tensor({1, 2}).dtype() == rlmesh::DType::Int32);
  assert(rlmesh::Tensor({true, false}).dtype() == rlmesh::DType::Bool);
  assert(rlmesh::Tensor({x}).to_vector<float>() == std::vector<float>{1.5f});
}
void a_chunk_may_be_a_list_of_actions() {
  struct Listed {
    std::vector<Value> predict_chunk(const Value&, uint32_t horizon) {
      return std::vector<Value>(horizon, 0);
    }
  };
  rlmesh::Model model(Listed{});
  rlmesh::Env env(Counter{});
  rlmesh::RunOptions options;
  options.clock.replan_every = 2;
  assert(model.run(env, options).clock->replan_every == 2);
  assert(model.run(env).clock->replan_every == 1);
}
void declarations() {
  using namespace rlmesh::adapters;
  StateTag position{EEF_POS};
  position.frame = Frame::World;
  Actuator gripper{ACTION_GRIPPER, 1};
  gripper.range = Range{-1, 1};
  const EnvTags tags({{"camera", ImageTag{IMAGE_PRIMARY}}, {"arm", {{"pos", position}}}},
                     {{{ACTION_DELTA_POS, 3}, gripper}});
  assert(tags == EnvTags::from_json(R"({
    "observation": {
      "camera": {"type": "image", "role": "image/primary"},
      "arm": {"pos": {"type": "state", "role": "proprio/eef_pos", "frame": "world"}}
    },
    "action": {"components": [
      {"role": "action/delta_eef_pos", "dim": 3},
      {"role": "action/gripper", "dim": 1, "range": [-1, 1]}
    ]}
  })"));
  try {
    EnvTags({{"arm", {{"pos", StateTag{}}}}}, {});
    assert(false);
  } catch (const rlmesh::ValueError& error) {
    assert(std::string(error.what()).find("observation.arm.pos") == 0);
  }
  try {
    ModelSpec(rlmesh::adapters::Text{INSTRUCTION}, {},
              std::vector<Projection>(9, Projection::DropAction));
    assert(false);
  } catch (const rlmesh::ValueError&) {
  }
}
void values_spaces() {
  assert(rlmesh::trial_index({{"trial_index", 3}}) == 3 && !rlmesh::trial_index({}));
  Value zero(0);
  assert(zero.kind() == ValueKind::Int);
  assert(!(zero == Value(0.0)));
  assert(Value(uint8_t(7)).as_int() == 7);
  try {
    Value too_big(UINT64_MAX);
    assert(false);
  } catch (const ValueError&) {
  }
  Metadata m{{std::string("a\0b", 3), "text"}, {"n", 0}};
  m.insert_or_assign("n", 1);
  assert(m.begin()->first.size() == 3);
  assert(Value(m).as_dict() == m);
  assert(Value::tuple({1, 2}).as_tuple().size() == 2);
  assert(Value::list({1, 2})[1].as_int() == 2);
  const Value observation({{"pos", Value::list({1.5, true})}, {"name", "a\"b"}});
  assert(observation["pos"][0] == Value(1.5) && observation.at("name").as_text() == "a\"b");
  assert(to_string(observation) == R"({"pos": [1.5, true], "name": "a\"b"})");
  try {
    observation["missing"];
    assert(false);
  } catch (const std::out_of_range&) {
  }
  try {
    zero["pos"];
    assert(false);
  } catch (const TypeError&) {
  }
  std::array<std::byte, 2> bytes{std::byte{0}, std::byte{255}};
  assert(Value::bytes(bytes).as_bytes()[1] == std::byte{255});
  float data[] = {1, 2};
  Tensor t(data, sizeof(data), {2}, DType::Float32);
  Tensor shared = t;
  auto original = t.buffer().data();
  t = shared.reshape({1, 2});
  assert(t.buffer().data() == original);
  assert(t.copy().buffer().data() != original);
  assert(t.tobytes().size() == sizeof(data));
  auto dl = t.to_dlpack();
  assert(dl->flags & DLPACK_FLAG_BITMASK_READ_ONLY);
  auto imported = Tensor::from_dlpack(std::move(dl));
  assert(!dl);
  assert(imported.shape() == t.shape());
  auto writable = t.to_dlpack(with<rlmesh::ToDlpackOptions>([&](auto& o) { o.copy = true; }));
  assert(!(writable->flags & DLPACK_FLAG_BITMASK_READ_ONLY));
  Dict dict({{"p", Box(-1, 1, {2})}, {"id", Discrete(3)}});
  assert(dict.end() - dict.begin() == 2);
  assert(std::distance(dict.begin(), dict.end()) == 2);
  assert(dict.begin() < dict.end() && dict.begin() <= dict.end());
  assert(dict.end() > dict.begin() && dict.end() >= dict.begin());
  assert(dict.begin() != dict.end() && dict.begin() == dict.begin());
  assert(dict.begin()[0] == "id");
  auto child = dict["id"];
  child.seed(42);
  auto first = child.sample();
  dict["id"].seed(42);
  assert(first == child.sample());
  assert(dict.contains(dict.sample()));
  assert(spaces::Text(4).contains(Value("ok")));
  assert(MultiBinary({2}).shape() == std::vector<int64_t>{2});
  assert(MultiDiscrete({2, 3}).nvec() == (std::vector<int64_t>{2, 3}));
  assert(Tuple({Discrete(2), spaces::Text(4)}).spaces().size() == 2);
}
void runs_and_bindings() {
  int closed = 0;
  {
    Model first([](const Value&) { return Value(0); },
                with<rlmesh::ModelOptions>([&](auto& o) { o.on_close = [&] { ++closed; }; }));
    {
      auto copy = first;
      auto moved = std::move(copy);
      assert(closed == 0);
    }
    assert(closed == 0);
  }
  assert(closed == 1);

  auto object = std::make_shared<Counter>();
  Env env(object);
  int ends = 0;
  Model model(Greedy{&ends});
  Model copy = model;
  Model moved = std::move(copy);
  Hooks hooks;
  auto result = model.run(env, with<rlmesh::RunOptions>([&](auto& o) {
                            o.episodes = 2;
                            o.seeds = {0, 1};
                            o.hooks = &hooks;
                          }));
  assert(result.num_episodes() == 2 && result.total_steps() == 4 && result.mean_reward() == 2 &&
         result.success_rate() == 1);
  assert(hooks.starts == 1 && hooks.steps == 4 && hooks.ends == 1);
  assert(object->closes == 0 && ends == 2);
  assert(moved.run(env).num_episodes() == 1);
  assert(
      model.run(env, with<rlmesh::RunOptions>([&](auto& o) { o.seeds = {4, 5}; })).num_episodes() ==
      2);
  assert(
      model.run(env, with<rlmesh::RunOptions>([&](auto& o) { o.seeds = std::vector<int64_t>{}; }))
          .num_episodes() == 0);
  try {
    model.run(env, rlmesh::RunOptions{2, {0}});
    assert(false);
  } catch (const ValueError&) {
  }
  {
    auto b = model.bind(env);
    assert(b.done());
    auto [obs, info] = b.reset(0);
    assert(obs == Value(0) && info.empty() && !b.done());
    auto [obs2, reward, terminated, truncated, info2] = b.step();
    (void)obs2;
    (void)info2;
    assert(reward == 1 && !terminated && !truncated);
    assert(b.contract().id() == "CppCounter-v0");
    assert(b.num_envs() == 1 && b.render_mode().empty());
    const auto last = b.step(Value(3));
    assert(last.observation == Value(2) && last.terminated && !last.truncated);
    assert(last.info.at("is_success").as_bool());
    assert(b.done());
    try {
      model.run(env);
      assert(false);
    } catch (const RuntimeError&) {
    }
  }
  {
    struct Seen : RunHooks {
      std::vector<std::string> calls;
      void on_run_start(std::shared_ptr<RunContext> c) override {
        calls.push_back("start " + std::to_string(c->num_envs()));
      }
      void on_episode_start(int64_t episode, std::optional<int64_t>) override {
        calls.push_back("episode " + std::to_string(episode));
      }
      void on_step(const StepEvent& e) override {
        calls.push_back("step " + std::to_string(e.step));
      }
      void on_episode_end(const EpisodeResult& r) override {
        calls.push_back("end " + std::to_string(r.steps) + (r.truncated ? " truncated" : ""));
      }
      void on_run_end(const RunResult& r) override {
        calls.push_back("run_end " + std::to_string(r.num_episodes()));
      }
    } seen;
    {
      auto b = model.bind(env, with<rlmesh::BindOptions>([&](auto& o) { o.hooks = &seen; }));
      b.reset(0);
      b.step();
      b.reset(1);
    }
    assert(
        (seen.calls == std::vector<std::string>{"start 1", "episode 0", "step 0", "end 1 truncated",
                                                "episode 1", "end 0 truncated", "run_end 2"}));
  }
  {
    ext::CancelToken token;
    auto token_copy = [&] {
      auto local = token;
      auto copy = local;
      assert(copy.raw() != local.raw());
      return copy;
    }();
    token_copy.cancel();
    token_copy.cancel();
    auto cancellable = with<rlmesh::RunOptions>([&](auto& o) { o.cancel = token; });
    try {
      model.run(env, cancellable);
      assert(false);
    } catch (const ext::CancelledError&) {
    }
    assert(model.run(env, cancellable).num_episodes() == 1);
    ext::CancelToken assigned;
    assigned = token_copy;
    assert(assigned.raw() != token_copy.raw());
    auto* raw = assigned.raw();
    auto moved = std::move(assigned);
    assert(!assigned.raw() && moved.raw() == raw);
    assigned = std::move(moved);
    assert(!moved.raw() && assigned.raw() == raw);
    assigned.cancel();
    try {
      model.run(env, cancellable);
      assert(false);
    } catch (const ext::CancelledError&) {
    }
    assert(model.run(env, cancellable).num_episodes() == 1);
    try {
      moved.cancel();
      assert(false);
    } catch (const ValueError&) {
    }
  }
  assert(object->closes == 0);
  moved.close();
  try {
    model.run(env);
    assert(false);
  } catch (const RuntimeError&) {
  }
  env.close();
  assert(object->closes == 1);
  struct Recording : Counter {
    std::shared_ptr<int64_t> seen = std::make_shared<int64_t>(-1);
    StepResult step(const Value& action) {
      *seen = action.as_int();
      return Counter::step(action);
    }
  };
  auto loaded = Model::from_config<Loaded>({{"weight", 3}});
  Recording recording;
  auto seen = recording.seen;
  Env another(std::move(recording));
  auto b = loaded.bind(another);
  b.reset();
  b.step();
  assert(*seen == 3);
  struct Levelled {
    Value predict(const Value&) { return Value(0); }
    std::optional<InfoDict> reset_options(const InfoDict& episode) {
      assert(episode.contains_key("episode_id"));
      return InfoDict{{"level", 4}};
    }
  };
  struct Levels : Counter {
    std::shared_ptr<int64_t> level = std::make_shared<int64_t>(-1);
    ResetResult reset(std::optional<int64_t> seed, const InfoDict& options) {
      *level = options.at("level").as_int();
      return Counter::reset(seed, options);
    }
  };
  Levels levels;
  auto level = levels.level;
  Env levelled_env(std::move(levels));
  Model(Levelled{}).run(levelled_env);
  assert(*level == 4);
}
void missing_dict_action_keys() {
  struct DictCounter : Counter {
    Space action_space() const { return Dict({{"nested", Dict({{"choice", Discrete(3)}})}}); }
  };
  EnvServer server(DictCounter{}, rlmesh::EnvServerOptions{":0/env"});
  server.start();
  RemoteEnv remote(rlmesh::RemoteEnvOptions{server.address()});
  remote.reset();
  Value missing(Metadata{{"nested", Value(Metadata{})}});
  const std::string refusal =
      "the action does not fit Dict(\"nested\": Dict(\"choice\": Discrete(3))): "
      "$.nested: missing key 'choice'";
  try {
    remote.step(missing);
    assert(false);
  } catch (const ValueError& e) {
    assert(e.what() == refusal);
  }
  RLMeshValue *obs = nullptr, *info = nullptr;
  double reward = 0;
  bool terminated = false, truncated = false;
  assert(rlmesh_remote_env_step(remote.raw(), missing.raw(), &obs, &reward, &terminated, &truncated,
                                &info) == RLMESH_ERR_INVALID_ARGUMENT);
  assert(rlmesh_last_error_class() == RLMESH_ERROR_CLASS_VALUE_ERROR);
  assert(rlmesh_last_error_message() == refusal);
  assert(!obs && !info);
  remote.close();
  server.shutdown();
}
void set_ready_file(const char* path) {
#if defined(_WIN32)
  const int set = _putenv_s("RLMESH_READY_FILE", path);
#else
  const int set = *path ? setenv("RLMESH_READY_FILE", path, 1) : unsetenv("RLMESH_READY_FILE");
#endif
  assert(set == 0);
  (void)set;
}
int ready_port(const std::string& path) {
  for (int tries = 0; tries < 3000; ++tries) {
    std::ifstream file(path);
    const std::string body{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    const auto at = body.find("\"port\":");
    if (at != std::string::npos) return std::stoi(body.substr(at + 7));
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  throw RuntimeError("the model server wrote no ready file");
}
void binding_target_lifetimes() {
  Env env(Counter{});
  int closed = 0;
  auto make_model = [&] {
    return Model([](const Value&) { return 0; },
                 with<rlmesh::ModelOptions>([&](auto& o) { o.on_close = [&] { ++closed; }; }));
  };
  auto make_server = [] {
    EnvServer server(Counter{}, rlmesh::EnvServerOptions{":0/env"});
    server.start();
    return server;
  };
  {
    auto b = make_model().bind(env);
    assert(closed == 0);
    b.reset();
    auto moved = std::move(b);
    assert(moved.step(Value(0)).observation == Value(1));
  }
  assert(closed == 1);
  {
    auto b = make_model().bind(make_server());
    b.reset();
    assert(b.step().reward == 1);
    auto other = make_model().bind(make_server());
    b = std::move(other);
    assert(closed == 2);
    b.reset();
    assert(b.step().reward == 1);
  }
  assert(closed == 3);
  Model served([](const Value&) { return 0; });
  const auto ready =
      (std::filesystem::temp_directory_path() /
       ("rlmesh-cpp-parity-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json"))
          .string();
  set_ready_file(ready.c_str());
  ext::CancelToken stop;
#if defined(__unix__) || defined(__APPLE__)
  struct sigaction before_int{}, before_term{}, during{};
  assert(sigaction(SIGINT, nullptr, &before_int) == 0);
  assert(sigaction(SIGTERM, nullptr, &before_term) == 0);
#endif
  auto server = std::async(std::launch::async, [&] {
    served.serve("127.0.0.1:0/policy", with<rlmesh::ModelServeOptions>([&](auto& o) {
                   o.cancel = stop;
                   o.ext = ext::ModelServeOptions{true};
                 }));
  });
  try {
    if (server.wait_for(std::chrono::milliseconds(100)) == std::future_status::ready) {
      server.get();
      throw RuntimeError("model server stopped before startup");
    }
    const auto address = "127.0.0.1:" + std::to_string(ready_port(ready)) + "/policy";
    set_ready_file("");
    {
      auto b = Model::from_address(address).bind(make_server());
      b.reset();
      assert(b.step().reward == 1);
#if defined(__unix__) || defined(__APPLE__)
      assert(sigaction(SIGINT, nullptr, &during) == 0);
      assert(during.sa_handler == before_int.sa_handler);
      assert(sigaction(SIGTERM, nullptr, &during) == 0);
      assert(during.sa_handler == before_term.sa_handler);
#endif
    }
    assert(Model::from_address(address).run(make_server()).total_steps() == 2);
  } catch (...) {
    stop.cancel();
    if (server.valid()) server.get();
    throw;
  }
  stop.cancel();
  server.get();
}
void exceptions() {
  Model policy([](const Value&) -> Value { throw OwnError(17); });
  Env env(Counter{});
  {
    auto b = policy.bind(env);
    b.reset();
    try {
      b.step();
      assert(false);
    } catch (const OwnError& e) {
      assert(e.tag == 17);
    }
  }
  Model unknown([](const Value&) -> Value { throw 42; });
  {
    auto b = unknown.bind(env);
    b.reset();
    try {
      b.step();
      assert(false);
    } catch (int n) {
      assert(n == 42);
    }
  }
  struct FailHook : RunHooks {
    void on_step(const StepEvent&) override { throw OwnError(23); }
  } hook;
  Model model(Greedy{});
  try {
    model.run(env, with<rlmesh::RunOptions>([&](auto& o) { o.hooks = &hook; }));
    assert(false);
  } catch (const OwnError& e) {
    assert(e.tag == 23);
  }
  set_warning_handler([](const Warning&) { throw OwnError(29); });
  try {
    model.run(env, with<rlmesh::RunOptions>([&](auto& o) {
                o.clock = with<rlmesh::Clock>([&](auto& o) { o.replan_every = 2; });
              }));
    assert(false);
  } catch (const OwnError& e) {
    assert(e.tag == 29);
  }
  set_warning_handler({});
  Model threaded([](const Value&, const PredictContext& c) -> Value {
    throw OwnError(static_cast<int>(*c.episode_seed));
  });
  auto work = [&](int n) {
    Env local(Counter{});
    auto b = threaded.bind(local);
    b.reset(n);
    try {
      b.step();
      assert(false);
    } catch (const OwnError& e) {
      assert(e.tag == n);
    }
  };
  auto a = std::async(std::launch::async, work, 31);
  auto b = std::async(std::launch::async, work, 47);
  a.get();
  b.get();
}
void foreign_error_payloads() {
  static int freed = 0;
  static const unsigned char foreign_tag = 0;
  RLMeshModelVtable vt = RLMESH_MODEL_VTABLE_INIT;
  vt.predict = [](void*, const RLMeshValue*, const RLMeshPredictContext*, RLMeshValue**) {
    return RLMESH_OK;
  };
  vt.load = [](void* user, const RLMeshValue*) {
    auto kind = *static_cast<int*>(user);
    rlmesh_callback_set_error_class(RLMESH_ERROR_CLASS_VALUE_ERROR, "foreign payload");
    if (kind == 2) {
      auto* p = new rlmesh::detail::ExceptionPayload(std::make_exception_ptr(OwnError(99)));
      p->magic = 0;
      rlmesh_ext_callback_set_tagged_error_payload(
          p,
          [](void* value) {
            ++freed;
            delete static_cast<rlmesh::detail::ExceptionPayload*>(value);
          },
          &rlmesh::detail::exception_payload_tag);
    } else {
      auto* p = new unsigned char(7);
      auto release = [](void* value) {
        ++freed;
        delete static_cast<unsigned char*>(value);
        rlmesh_callback_set_error_class(RLMESH_ERROR_CLASS_RUNTIME_ERROR, "deleter reentered");
      };
      if (kind == 1)
        rlmesh_ext_callback_set_tagged_error_payload(p, release, &foreign_tag);
      else
        rlmesh_ext_callback_set_tagged_error_payload(p, release, nullptr);
    }
    return RLMESH_ERR_INVALID_ARGUMENT;
  };
  for (int kind = 0; kind < 3; ++kind) {
    RLMeshModel* model = nullptr;
    auto status = rlmesh_model_new(&vt, &kind, nullptr, &model);
    assert(status == RLMESH_ERR_INVALID_ARGUMENT && !model);
    try {
      rlmesh::detail::check_status(status);
      assert(false);
    } catch (const ValueError& error) {
      assert(std::string(error.what()) == "foreign payload");
    }
    assert(freed == kind + 1);
  }
}
struct BatchCounter {
  std::optional<Metadata> metadata() const { return Metadata{{"autoreset_mode", "NextStep"}}; }
  uint64_t num_envs() const { return 2; }
  Space single_observation_space() const { return Discrete(10); }
  Space single_action_space() const { return Discrete(10); }
  Value observations() const {
    const int64_t values[] = {0, 0};
    return Tensor(values, sizeof(values), {2}, DType::Int64);
  }
  ResetResult reset(std::optional<VectorSeed>, const InfoDict&) { return {observations(), {}}; }
  VectorStepResult step(const Value&) {
    return {observations(), {1, 2}, {true, true}, {false, false}, {}};
  }
};
struct ChunkPolicy {
  std::optional<uint32_t> loaded_execution_horizon() { return 2; }
  Value predict(const Value&) { return 0; }
  static constexpr std::optional<uint32_t> native_chunk = 2;
  int* calls;
  Value predict_chunk(const Value&, uint32_t horizon, const PredictContext& context) {
    ++*calls;
    auto& seen = context.state.get_or_emplace<int>("seen", 0);
    assert(seen == static_cast<int>(context.predict_index));
    ++seen;
    assert(context.state.get<int>("seen") && !context.state.get<double>("seen"));
    return Value::list(std::vector<Value>(horizon, 0));
  }
};
struct LongEnv {
  int count = 0;
  std::vector<std::vector<int64_t>> plans{};
  std::optional<Metadata> declared{};
  spaces::Space observation_space() const { return spaces::Discrete(3); }
  spaces::Space action_space() const { return spaces::Discrete(2); }
  std::optional<Metadata> metadata() const { return declared; }
  ResetResult reset(std::optional<int64_t>, const InfoDict&) {
    count = 0;
    return {0, {}};
  }
  StepResult step(const Value&) { return {0, 1, ++count == 6, false, {}}; }
  void plan(rlmesh::Span<const Value> actions) {
    std::vector<int64_t> chunk;
    for (auto& action : actions) chunk.push_back(action.as_int());
    plans.push_back(std::move(chunk));
  }
};
struct FiveActions {
  static constexpr std::optional<uint32_t> native_chunk = 5;
  Value predict(const Value&) { return 0; }
  Value predict_chunk(const Value&) { return Value::list({0, 1, 0, 1, 0}); }
};
void a_clock_reaches_the_run_and_comes_back() {
  using namespace std::chrono_literals;
  auto env = std::make_shared<LongEnv>();
  Env target(env);
  Model model(FiveActions{});
  const auto clock = with<Clock>([&](auto& o) {
    o.replan_every = 3;
    o.latency = 100ms;
    o.tick_hz = 20.0;
  });
  assert(clock.name() == "stepped" && clock.latency->time() == rlmesh::Duration(0.1));
  assert(clock.replan_every->ticks() == 3u && !clock.replan_every->time());
  assert(to_string(clock) == "Clock.stepped(replan_every=3, latency=\"100ms\", tick_hz=20)");
  assert(!(clock == Clock::stepped()) && clock == Clock(clock));
  try {
    ClockSpan negative(-1);
    assert(false);
  } catch (const ValueError&) {
  }
  const auto result =
      model.run(target, with<rlmesh::RunOptions>([&](auto& o) { o.clock = clock; }));
  assert(result.clock && result.clock->kind == ClockKind::Stepped);
  assert(result.clock->replan_every == 3 && result.clock->latency == 2);
  assert(result.clock->tick_hz == 20.0 && result.clock->tick_hz_given);
  assert(result.clock->model_chunk == 5u && result.clock->env_chunk == 1 && !result.clock->note);
  const auto transport = result.clock->transport.value();
  assert(transport.played_ticks + transport.stepped_ticks == 6);
  assert(to_string(*result.clock).find("clock     stepped") == 0);
  assert(!to_string(transport).empty());

  auto authored = result;
  authored.stop_reason = "authored";
  authored.episodes[0].end_reason = "by hand";
  authored.clock->note = "changed";
  authored.clock->transport->kind = TransportKind::PerTick;
  authored.clock->transport->reason = PerTickReason::TimeCap;
  assert(!(authored == result));
  assert(RunResult::take(authored.raw()) == authored);
  authored.clock.reset();
  assert(RunResult::take(authored.raw()) == authored);

  env->declared = Metadata{{ENV_CHUNK_KEY, 2}, {ENV_TICK_HZ_KEY, 12.5}};
  Env chunked(env);
  const auto planned = model.run(chunked, with<rlmesh::RunOptions>([&](auto& o) {
                                   o.clock = with<Clock>([&](auto& o) { o.replan_every = 160ms; });
                                 }));
  assert(planned.clock->env_chunk == 2 && planned.clock->replan_every == 2);
  assert(!planned.clock->tick_hz_given);
  assert((env->plans == std::vector<std::vector<int64_t>>{{0, 1}, {0, 1}, {0, 1}}));
}
void hooks_end_episodes_and_stop_runs() {
  struct Asking : RunHooks {
    std::function<void(const char*)> on;
    void on_run_start(std::shared_ptr<RunContext>) override { on("start"); }
    void on_episode_start(int64_t, std::optional<int64_t>) override { on("episode"); }
    void on_step(const StepEvent& e) override {
      if (e.step == 1) on("step");
    }
    void on_episode_end(const EpisodeResult&) override { on("end"); }
    void on_run_end(const RunResult&) override { on("run_end"); }
  } hooks;
  Env env(LongEnv{});
  Model model([](const Value&) { return 0; });
  const auto options = with<rlmesh::RunOptions>([&](auto& o) {
    o.episodes = 2;
    o.hooks = &hooks;
  });
  const auto run = [&](std::string at, auto signal) {
    hooks.on = [=](const char* where) {
      if (at == where) throw signal;
    };
    return model.run(env, options);
  };
  auto ended = run("step", EndEpisode("far enough"));
  assert(ended.num_episodes() == 2 && !ended.stop_reason && ended.total_steps() == 4);
  assert(ended.episodes[1].end_reason == "far enough" && ended.episodes[1].truncated);
  assert(run("episode", EndEpisode()).episodes[0].end_reason == "ended by a run hook");
  auto stopped = run("step", StopRun("seen it"));
  assert(stopped.num_episodes() == 1 && stopped.stop_reason == "seen it");
  assert(run("start", StopRun()).num_episodes() == 0);
  assert(run("end", StopRun("one")).stop_reason == "one");
  for (const char* at : {"start", "end", "run_end"}) {
    try {
      run(at, EndEpisode("not here"));
      assert(false);
    } catch (const EndEpisode& signal) {
      assert(signal.reason() == "not here" && std::string(signal.what()) == "not here");
    }
  }
}
void a_preprocess_stage_feeds_the_forward() {
  struct Staged {
    int* batches;
    Value preprocess(const Value& observation) const {
      if (observation.as_int() != 0) throw OwnError(61);
      return observation.as_int() + 1;
    }
    std::vector<Value> preprocess_batch(rlmesh::Span<const Value> observations) const {
      ++*batches;
      std::vector<Value> out;
      for (auto& o : observations) out.push_back(preprocess(o));
      return out;
    }
    Value predict(const Value& observation, const PredictContext& context) {
      assert(!context.episode_seed ||
             context.predict_seed ==
                 rlmesh::predict_seed(*context.episode_seed, context.predict_index));
      assert(observation.as_int() == 1);
      if (*batches == 0) {
        assert(context.observation_space().value().to_space().contains(2));
        assert(!context.action_space().value().to_space().contains(2));
      }
      return 0;
    }
    std::vector<Value> predict_batch(rlmesh::Span<const Value> observations) {
      for (auto& o : observations) assert(o.as_int() == 1);
      return std::vector<Value>(observations.size(), 0);
    }
  };
  int batches = 0;
  Model model(Staged{&batches});
  Env env(LongEnv{});
  assert(model.run(env).total_steps() == 6 && batches == 0);
  struct NextStepBatch : BatchCounter {
    std::optional<Metadata> metadata() const { return Metadata{{"autoreset_mode", "NextStep"}}; }
  };
  VectorEnv lanes(NextStepBatch{});
  assert(model.run(lanes, rlmesh::RunOptions{2}).num_episodes() == 2);
  assert(batches > 0);
  struct Refusing : LongEnv {
    ResetResult reset(std::optional<int64_t>, const InfoDict&) { return {2, {}}; }
  };
  Env refusing(Refusing{});
  try {
    model.run(refusing);
    assert(false);
  } catch (const OwnError& error) {
    assert(error.tag == 61);
  }
}
void suites_and_protection_reach_the_library() {
  const auto refuses = [](auto&& call) {
    try {
      call();
      assert(false);
    } catch (const ValueError& error) {
      assert(std::string(error.what()).find("suites: ") == 0);
    }
  };
  const std::vector<OptionalList<std::string>> bad = {{"no-such-suite"},
                                                      std::vector<std::string>{}};
  Env env(LongEnv{});
  Model model([](const Value&) { return 0; });
  for (const auto& suites : bad) {
    const auto serve = with<rlmesh::ServeOptions>([&](auto& o) { o.suites = suites; });
    refuses([&] {
      EnvServer(LongEnv{}, with<rlmesh::EnvServerOptions>([&](auto& o) { o.options = serve; }));
    });
    refuses([&] { model.serve(":0/policy", rlmesh::ModelServeOptions{serve}); });
    refuses([&] { model.run(env, with<rlmesh::RunOptions>([&](auto& o) { o.suites = suites; })); });
    refuses(
        [&] { model.bind(env, with<rlmesh::BindOptions>([&](auto& o) { o.suites = suites; })); });
    refuses([&] { Model::from_address("127.0.0.1:1/policy", rlmesh::RemoteModelOptions{suites}); });
    refuses([&] {
      RemoteEnv(with<rlmesh::RemoteEnvOptions>([&](auto& o) {
        o.address = "127.0.0.1:1/env";
        o.suites = suites;
      }));
    });
  }
  EnvServer server(LongEnv{}, with<rlmesh::EnvServerOptions>([&](auto& o) {
                     o.options = with<rlmesh::ServeOptions>([&](auto& o) {
                       o.protection = Protection::Encrypted;
                       o.suites = {"classical"};
                     });
                   }));
  assert(server.env_contract().autoreset_mode() == specs::AutoresetMode::Disabled);
  assert(ext::env_server_describe_json(server).find("\"classical\"") != std::string::npos);
  assert(to_string(Protection::Encrypted) == "encrypted");
  auto invalid =
      with<rlmesh::ServeOptions>([&](auto& o) { o.protection = static_cast<Protection>(9); });
  try {
    EnvServer(LongEnv{}, with<rlmesh::EnvServerOptions>([&](auto& o) { o.options = invalid; }));
    assert(false);
  } catch (const ValueError&) {
  }
}
void result_counts_follow_the_library() {
  RunResult result;
  assert(!result.success_rate() && result.mean_reward() == 0 && result.total_steps() == 0);
  result.episodes.resize(2);
  assert(!result.success_rate());
  result.episodes[0].success = true;
  result.episodes[0].reward = 3;
  result.episodes[1].steps = 5;
  assert(result.success_rate() == 0.5 && result.mean_reward() == 1.5 && result.total_steps() == 5);
}
void a_recorder_holds_a_result() {
  RunResult result;
  result.episodes.resize(1);
  result.episodes[0].end_reason = "hook";
  result.stop_reason = "hook stop";
  result.telemetry = {{"predict", "model", "latency", "ms", 3, 1.5, 1, 2, 2}};
  assert(RunResult::take(result.raw()) == result);
  Recorder recorder(rlmesh::RecorderOptions{"fixed"});
  recorder.add(result, "m", "e", with<rlmesh::RecorderAddOptions>([&](auto& o) { o.task = "t"; }));
  const Value document(recorder.to_dict());
  assert(document["resultSetId"] == Value("fixed"));
  const Value workload = document["workloads"][0];
  assert(workload["model"] == Value("m") && workload["task"] == Value("t"));
  assert(workload["stopReason"] == Value("hook stop"));
  assert(workload["episodes"][0]["endReason"] == Value("hook"));
}
void lanes_from_a_factory() {
  int built = 0;
  EnvServer server(
      [&] {
        ++built;
        return Counter{};
      },
      3);
  assert(built == 3 && server.env_contract().num_envs() == 3);
  try {
    EnvServer([] { return Counter{}; }, 0);
    assert(false);
  } catch (const ValueError&) {
  }
}
void vector_lane_count_is_fixed() {
  struct ChangingBatch : BatchCounter {
    uint64_t count = 2;
    bool grow_in_step = false;
    uint64_t num_envs() const { return count; }
    VectorStepResult step(const Value&) {
      if (grow_in_step) count = 3;
      return {observations(),
              std::vector<double>(count, 1),
              std::vector<bool>(count, true),
              std::vector<bool>(count, false),
              {}};
    }
  };
  for (bool during_step : {false, true}) {
    auto object = std::make_shared<ChangingBatch>();
    VectorEnv env(object);
    if (during_step)
      object->grow_in_step = true;
    else
      object->count = 3;
    Model model([](const Value&) { return BatchCounter{}.observations(); });
    bool rejected = false;
    try {
      model.run(env);
    } catch (const EnvironmentException& error) {
      assert(std::string(error.what()).find("num_envs changed") != std::string::npos);
      rejected = true;
    }
    assert(rejected);
  }
}
void policy_context_precedence() {
  struct BothForms {
    int predicts = 0, calls = 0;
    Value predict(const Value&) {
      ++predicts;
      return 1;
    }
    Value operator()(const Value&, const PredictContext&) {
      ++calls;
      return 2;
    }
  };
  rlmesh::detail::PolicyTable<BothForms> table;
  assert(table.table.context_corners == 0);
  auto policy = std::make_shared<BothForms>();
  Model model(policy);
  Env env(Counter{});
  {
    auto b = model.bind(env);
    b.reset();
    b.step();
    b.step();
  }
  assert(policy->predicts == 2 && policy->calls == 0);
  struct CallableOnly {
    Value operator()(const Value&, const PredictContext&) { return 0; }
  };
  rlmesh::detail::PolicyTable<CallableOnly> callable;
  assert(callable.table.context_corners == RLMESH_CORNER_PREDICT);
}
void vector_and_chunks() {
  int calls = 0;
  Env env(Counter{});
  Model chunk(ChunkPolicy{&calls});
  assert(chunk.run(env).total_steps() == 2);
  assert(calls == 1);
  calls = 0;
  assert(chunk
             .run(env, with<rlmesh::RunOptions>([&](auto& o) {
                    o.clock = with<rlmesh::Clock>([&](auto& o) { o.replan_every = 2; });
                  }))
             .total_steps() == 2);
  assert(calls == 1);
  auto batch_policy = [](const Value&) { return BatchCounter{}.observations(); };
  Model scalar(batch_policy);
  VectorEnv vector(BatchCounter{});
  auto result = scalar.run(vector, rlmesh::RunOptions{2});
  assert(result.num_episodes() == 2);
  struct BatchPolicy {
    std::vector<Value> predict_batch(rlmesh::Span<const Value> observations,
                                     BatchPredictContext contexts) {
      assert(observations.size() == contexts.size());
      std::vector<Value> out;
      for (auto& context : contexts) {
        assert(context.predict_index == 0);
        context.state.insert_or_assign("batch", true);
        out.emplace_back(0);
      }
      return out;
    }
  };
  Model model(BatchPolicy{});
  struct Plain : BatchCounter {
    std::optional<Metadata> metadata() const { return std::nullopt; }
  };
  EnvServer plain(VectorEnv(Plain{}), rlmesh::EnvServerOptions{":0/env"});
  plain.start();
  assert(
      RemoteVectorEnv(rlmesh::RemoteEnvOptions{plain.address()}).metadata().at("autoreset_mode") ==
      Value("Disabled"));
  EnvServer server(VectorEnv(BatchCounter{}), rlmesh::EnvServerOptions{":0/env"});
  server.start();
  {
    RemoteVectorEnv remote(rlmesh::RemoteEnvOptions{server.address()});
    assert(remote.num_envs() == 2);
    auto [obs, info] = remote.reset(VectorSeed(std::vector<int64_t>{0, 1}));
    (void)obs;
    (void)info;
    auto [next, rewards, terminated, truncated, step_info] =
        remote.step(BatchCounter{}.observations());
    (void)next;
    (void)step_info;
    assert(rewards.size() == 2 && terminated[0] && !truncated[1]);
    remote.close();
  }
  assert(model.run(server, rlmesh::RunOptions{2}).num_episodes() == 2);
  server.shutdown();
}
void factories_remote_describe() {
  struct LifecyclePolicy {
    int loads = 0, closes = 0, predictions = 0;
    void load() { ++loads; }
    void close() { ++closes; }
    Value predict(const Value&) {
      ++predictions;
      return 0;
    }
  } policy;
  assert(policy.loads == 0 && policy.closes == 0 && policy.predictions == 0);
  Env description_env(Counter{});
  ServedEnv borrowed(description_env);
  assert(!describe_json(
              policy, with<rlmesh::DescribeJsonOptions>([&](auto& o) { o.served_env = borrowed; }))
              .empty());
  std::vector<Env> lanes;
  lanes.emplace_back(Counter{});
  rlmesh::Span<const Env> span(lanes);
  ServedEnv borrowed_span(span);
  assert(!describe_json(policy, with<rlmesh::DescribeJsonOptions>(
                                    [&](auto& o) { o.served_env = borrowed_span; }))
              .empty());
  assert(!describe_json(policy).empty());
  assert(policy.loads == 0 && policy.closes == 0 && policy.predictions == 0);
  Factory factory;
  auto made = factory.make_env();
  assert(factory.builds == 1);
  auto factory_server = ext::start(factory, ":0/env");
  assert(ext::env_server_describe_json(factory_server).find("c++") != std::string::npos);
  auto second_server = ext::start(factory, ":0/env");
  assert(rlmesh::run(RANDOM_SAMPLE, factory_server).total_steps() == 2);
  factory_server.shutdown();
  assert(rlmesh::run(RANDOM_SAMPLE, second_server).total_steps() == 2);
  second_server.shutdown();
  Model model(Greedy{});
  assert(model.run(factory).num_episodes() == 1);
  assert(!describe_json<Greedy>().empty());
  assert(!describe_json(factory).empty());
  EnvServer server(Counter{}, rlmesh::EnvServerOptions{":0/env"});
  server.start();
  {
    RemoteEnv remote(rlmesh::RemoteEnvOptions{server.address()});
    assert(remote.env_contract().id() == "CppCounter-v0");
    auto [o, i] = remote.reset(0);
    (void)i;
    auto [next, r, t, tr, info] = remote.step(0);
    (void)o;
    (void)next;
    (void)info;
    assert(r == 1 && !t && !tr);
    remote.close();
  }
  assert(model.run(server).total_steps() == 2);
  assert(!ext::env_server_describe_json(server).empty());
  assert(!server.wait(Duration(0)));
  server.shutdown();
  assert(server.wait(Duration(1)));
  try {
    Model::from_address("tcp://127.0.0.1:1");
    assert(false);
  } catch (const ValueError&) {
  }
}
struct RetiredFactory : EnvFactory<RetiredFactory> {
  int builds = 0;
  static std::optional<std::string> workflow_edition() { return "2026.06"; }
  MadeEnv make(const Kwargs&) {
    ++builds;
    return Env(Counter{});
  }
};
void local_runs_refuse_a_retired_edition() {
  const std::string refusal = "workflow edition \"2026.06\" is unknown to this rlmesh build";
  RetiredFactory factory;
  Model model(Greedy{});
  try {
    model.run(factory);
    assert(false);
  } catch (const ValueError& e) {
    assert(std::string(e.what()).rfind(refusal, 0) == 0);
  }
  try {
    auto b = model.bind(factory);
    assert(false);
  } catch (const ValueError& e) {
    assert(std::string(e.what()).rfind(refusal, 0) == 0);
  }
  assert(factory.builds == 0);
}
Value vector(float f) { return Tensor(&f, sizeof(f), {1}, DType::Float32); }
struct Tagged {
  std::optional<std::string> render_mode() const { return "rgb_array"; }
  Space observation_space() const { return Box(-10, 10, {1}); }
  Space action_space() const { return Box(-10, 10, {1}); }
  ResetResult reset(std::optional<int64_t>, const InfoDict&) { return {vector(2), {}}; }
  StepResult step(const Value&) { return {vector(3), 1, true, false, {}}; }
  std::optional<Value> render() { return Value(1); }
};
struct Pictured : Tagged {
  std::vector<size_t> sent;
  Value frame() const {
    std::vector<uint8_t> bytes(18);
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<uint8_t>(i);
    return Tensor(bytes.data(), bytes.size(), sent, DType::Uint8);
  }
  Space observation_space() const { return Box(0, 255, {2, 3, 3}, {DType::Uint8}); }
  ResetResult reset(std::optional<int64_t>, const InfoDict&) { return {frame(), {}}; }
  StepResult step(const Value&) { return {frame(), 1, true, false, {}}; }
};
void image_shapes() {
  auto tags = adapters::EnvTags::from_json(R"({
    "observation": {"type": "image", "role": "image/primary", "layout": "hwc"},
    "action": {"components": [{"role": "action/joint_pos", "dim": 1}]}
  })");
  auto reset = [&](std::vector<size_t> sent) {
    Pictured pictured;
    pictured.sent = std::move(sent);
    Env env(std::move(pictured));
    adapters::tag(env, tags);
    EnvServer server(std::move(env), rlmesh::EnvServerOptions{":0/env"});
    server.start();
    RemoteEnv remote(rlmesh::RemoteEnvOptions{server.address()});
    return remote.reset().observation;
  };
  auto image = reset({3, 2, 3}).as_tensor();
  assert((image.shape() == std::vector<size_t>{2, 3, 3}));
  auto bytes = image.to_vector<uint8_t>();
  assert(bytes[0] == 0 && bytes[1] == 6 && bytes[2] == 12 && bytes[3] == 1);
  try {
    reset({3, 3, 2});
    assert(false);
  } catch (const std::exception& e) {
    assert(std::string(e.what()).find("$: the value's shape is (3, 3, 2), and the space's is "
                                      "(2, 3, 3)") != std::string::npos);
  }
}
void adapters_readers_recorder() {
  using namespace adapters;
  auto tags = EnvTags::from_json(R"({
    "observation": {"type": "state", "role": "proprio/joint_pos"},
    "action": {"components": [{"role": "action/joint_pos", "dim": 1}]}
  })");
  auto spec = ModelSpec::from_json(R"({
    "input": {"type": "state", "components": [{"role": "proprio/joint_pos", "dim": 1}]},
    "output": {"components": [{"role": "action/joint_pos", "dim": 1}]}
  })");
  assert(ModelSpec::from_dict(spec.to_dict()) == spec);
  auto timed = ModelSpec::from_json(R"({
    "input": {"type": "state", "components": [{"role": "proprio/joint_pos", "dim": 1}]},
    "output": {"components": [{"role": "action/joint_pos", "dim": 1}]},
    "timing": {"execution": 8}
  })");
  assert(!(timed == spec));
  assert(ModelSpec::from_json(timed.to_json()) == timed);
  bool refused_timing = false;
  try {
    ModelSpec::from_json(R"({
    "input": {"type": "state", "components": [{"role": "proprio/joint_pos", "dim": 1}]},
    "output": {"components": [{"role": "action/joint_pos", "dim": 1}]},
      "timing": {"execution": 0}
    })");
  } catch (const std::invalid_argument&) {
    refused_timing = true;
  }
  assert(refused_timing);
  assert(EnvTags::from_json(tags.to_json()) == tags);
  Box space(-10, 10, {1});
  auto missing = ModelSpec::from_json(R"({
    "input": {"type": "custom", "transform": "cpp:unregistered:input"},
    "output": {"components": [{"role": "action/joint_pos", "dim": 1}]}
  })");
  try {
    resolve(tags, space.spec(), space.spec(), missing, rlmesh::adapters::ResolveOptions{true});
    assert(false);
  } catch (const AdapterResolutionError& e) {
    assert(std::string(e.what()).find("unregistered custom input entrypoint") != std::string::npos);
  }
  {
    const auto name = "cpp:unregistered:input";
    auto owner = std::make_shared<int>(42);
    std::weak_ptr<int> weak = owner;
    std::optional<ObsTransform> registered;
    registered.emplace([owner](const Value&) { return vector(static_cast<float>(*owner)); });
    owner.reset();
    ObsTransform previous([](const Value&) { return vector(1); });
    const std::string embedded = std::string(name) + std::string("\0suffix", 7);
    for (bool registering : {false, true}) {
      bool rejected = false;
      try {
        if (registering)
          ext::register_entrypoint(embedded, previous);
        else
          ext::unregister_entrypoint(embedded);
      } catch (const ValueError&) {
        rejected = true;
      }
      CHECK(rejected);
    }
    ext::register_entrypoint(name, previous);
    ext::register_entrypoint(name, *registered);
    CHECK(!ext::unregister_entrypoint(name, &previous));
    CHECK(!ext::unregister_entrypoint("cpp:unknown"));
    {
      Env live(Tagged{});
      tag(live, tags);
      Model model([](const Value&) { return vector(0); }, with<rlmesh::ModelOptions>([&](auto& o) {
                    o.spec = missing;
                    o.trust_entrypoints = true;
                  }));
      auto binding = model.bind(live);
      binding.reset();
      binding.step();
      {
        auto expected = *registered;
        CHECK(ext::unregister_entrypoint(name, &expected));
        CHECK(!ext::unregister_entrypoint(name, &expected));
      }
      registered.reset();
      binding.reset();
      binding.step();
      CHECK(!weak.expired());
      try {
        resolve(tags, space.spec(), space.spec(), missing, rlmesh::adapters::ResolveOptions{true});
        CHECK(false);
      } catch (const AdapterResolutionError&) {
      }
    }
    CHECK(weak.expired());
    try {
      ext::unregister_entrypoint("");
      CHECK(false);
    } catch (const ValueError&) {
    }
  }
  auto adapter = resolve(tags, space.spec(), space.spec(), spec);
  assert(adapter.transform_action(adapter.transform_obs(vector(2))).as_tensor().size() == 1);
  Env env(Tagged{});
  tag(env, tags);
  Model model([](const Value&) { return vector(0); }, rlmesh::ModelOptions{spec});
  {
    auto b = model.bind(env);
    auto [o, i] = b.reset(0);
    (void)i;
    assert(b.read(o, JOINT_POS).as_tensor().size() == 1);
    auto sources = b.frame_sources();
    assert(sources.render() == Value(1) && sources.render_label);
    assert(b.render().as_int() == 1 && b.render_mode() == "rgb_array");
  }
  struct Passing : RunHooks {
    std::unique_ptr<RunHooks> to;
    void on_run_start(std::shared_ptr<RunContext> context) override {
      assert(context->num_envs() == 1);
      to->on_run_start(std::move(context));
    }
    void on_episode_start(int64_t episode, std::optional<int64_t> seed) override {
      to->on_episode_start(episode, seed);
    }
    void on_step(const StepEvent& event) override {
      assert(event.read(JOINT_POS) == vector(2) && event.context->contract());
      to->on_step(event);
    }
    void on_episode_end(const EpisodeResult& result) override { to->on_episode_end(result); }
    void on_run_end(const RunResult& result) override { to->on_run_end(result); }
  } passing;
  Recorder recorder;
  passing.to = recorder.capture("policy", "env");
  auto result = model.run(env, with<rlmesh::RunOptions>([&](auto& o) { o.hooks = &passing; }));
  assert(result.num_episodes() == 1);
  assert(Value(recorder.to_dict())["workloads"][0]["numEpisodes"] == Value(1));
  recorder.close();
  {
    auto dir = std::filesystem::temp_directory_path() /
               ("rlmesh-cpp-parity-" + std::to_string(std::random_device{}()));
    auto saved = result.save(dir / "result.zip", rlmesh::RunResultSaveOptions{"policy"});
    auto loaded = rlmesh::RunResult::load(saved);
    assert(loaded.num_episodes() == 1 && loaded.episodes[0].steps == result.episodes[0].steps &&
           loaded.episodes[0].reward == result.episodes[0].reward);
    std::filesystem::remove_all(dir);
  }
  {
    auto flipping = ModelSpec::from_json(R"({
      "input": {"type": "state", "components": [{"role": "proprio/joint_pos", "dim": 1, "polarity": "open"}]},
      "output": {"components": [{"role": "action/gripper", "dim": 1, "polarity": "close", "unit": 0.01}]},
      "allow": ["flip_gripper"]
    })");
    const auto text = flipping.to_json();
    assert(text.find(R"("allow":["flip_gripper"])") != std::string::npos);
    assert(text.find(R"("polarity":"close")") != std::string::npos);
    assert(text.find(R"("unit":0.01)") != std::string::npos);
    assert(ModelSpec::from_json(text) == flipping);
    assert(!(ModelSpec::from_json(R"({
      "input": {"type": "state", "components": [{"role": "proprio/joint_pos", "dim": 1, "polarity": "open"}]},
      "output": {"components": [{"role": "action/gripper", "dim": 1, "polarity": "close", "unit": 0.01}]}
    })") == flipping));
  }
}
}  // namespace
int main() try {
  declarations();
  tensors_from_braces_keep_their_type();
  a_chunk_may_be_a_list_of_actions();
  values_spaces();
  vector_and_chunks();
  vector_lane_count_is_fixed();
  policy_context_precedence();
  runs_and_bindings();
  binding_target_lifetimes();
  missing_dict_action_keys();
  exceptions();
  foreign_error_payloads();
  factories_remote_describe();
  local_runs_refuse_a_retired_edition();
  adapters_readers_recorder();
  image_shapes();
  a_clock_reaches_the_run_and_comes_back();
  hooks_end_episodes_and_stop_runs();
  a_preprocess_stage_feeds_the_forward();
  suites_and_protection_reach_the_library();
  result_counts_follow_the_library();
  a_recorder_holds_a_result();
  lanes_from_a_factory();
  std::cout << "cpp_parity OK\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
