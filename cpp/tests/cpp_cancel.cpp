#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <mutex>
#include <rlmesh.hpp>
#include <thread>

#include "cpp_with.hpp"
#define CHECK(condition)                                                   \
  do {                                                                     \
    if (!(condition)) {                                                    \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
      std::abort();                                                        \
    }                                                                      \
  } while (false)
using namespace rlmesh;
using namespace std::chrono_literals;
namespace {
struct Gate {
  std::mutex mutex;
  std::condition_variable changed;
  bool entered = false, released = false;
  void block() {
    std::unique_lock<std::mutex> lock(mutex);
    entered = true;
    changed.notify_all();
    CHECK(changed.wait_for(lock, 5s, [&] { return released; }));
  }
  void wait() {
    std::unique_lock<std::mutex> lock(mutex);
    CHECK(changed.wait_for(lock, 5s, [&] { return entered; }));
  }
  void release() {
    std::lock_guard<std::mutex> lock(mutex);
    released = true;
    changed.notify_all();
  }
};
struct Script {
  Gate* gate = nullptr;
  bool fail = false;
  ext::CancelToken* fire = nullptr;
  int resets = 0, steps = 0;
  spaces::Space observation_space() { return spaces::Discrete(10); }
  spaces::Space action_space() { return spaces::Discrete(10); }
  ResetResult reset(std::optional<int64_t>, const InfoDict&) {
    ++resets;
    if (fail) throw ValueError("scripted failure");
    return {0, {}};
  }
  StepResult step(const Value&) {
    ++steps;
    if (gate) gate->block();
    if (fire) fire->cancel();
    return {1, 1., false, false, {}};
  }
};
template <class F>
void cancelled(F&& f) {
  bool caught = false;
  try {
    f();
  } catch (const ext::CancelledError&) {
    caught = true;
  }
  CHECK(caught);
}
struct Factory : EnvFactory<Factory> {
  ext::CancelToken* fire = nullptr;
  bool fail = false;
  int builds = 0;
  MadeEnv make(const Kwargs&) {
    ++builds;
    if (fire) fire->cancel();
    if (fail) throw ValueError("make failed");
    return Env(Script{});
  }
};
void remote_calls() {
  Gate gate;
  auto script = std::make_shared<Script>();
  script->gate = &gate;
  EnvServer server(Env(script), EnvServerOptions{":0/env"});
  server.start();
  RemoteEnv remote(RemoteEnvOptions{server.address()});
  ext::CancelToken token, refused;
  ext::reset(remote, token, 1, InfoDict{});
  auto call = std::async(std::launch::async,
                         [&] { cancelled([&] { ext::step(remote, token, Value(0)); }); });
  gate.wait();
  Value action(0);
  RLMeshValue *out = nullptr, *info = nullptr;
  double reward = 0;
  bool t = false, tr = false;
  refused.cancel();
  CHECK(rlmesh_ext_remote_env_step(remote.raw(), action.raw(), refused.raw(), &out, &reward, &t,
                                   &tr, &info) == RLMESH_ERR_RUNTIME);
  token.cancel();
  CHECK(call.wait_for(2s) == std::future_status::ready);
  call.get();
  gate.release();
  cancelled([&] { ext::step(remote, refused, action); });
  ext::step(remote, refused, action);
  token.cancel();
  remote.reset();
  cancelled([&] { ext::reset(remote, token); });
  ext::reset(remote, token);
  remote.cancel_handle().cancel();
  cancelled([&] { ext::step(remote, token, action); });
  ext::step(remote, token, action);
  remote.close();
  token.cancel();
  try {
    ext::reset(remote, token);
    CHECK(false);
  } catch (const RuntimeError&) {
  }
  server.shutdown();
  EnvServer next(Env(Script{}), EnvServerOptions{":0/env"});
  next.start();
  RemoteEnv fresh(RemoteEnvOptions{next.address()});
  cancelled([&] { ext::reset(fresh, token); });
  ext::reset(fresh, token);
  fresh.close();
  next.shutdown();
}
struct VectorScript {
  Gate* gate = nullptr;
  ext::CancelToken* fire = nullptr;
  int num_envs() { return 2; }
  spaces::Space single_observation_space() { return spaces::Discrete(10); }
  spaces::Space single_action_space() { return spaces::Discrete(10); }
  Value batch() {
    const int64_t values[] = {0, 0};
    return Value(Tensor(values, sizeof(values), {2}, DType::Int64));
  }
  ResetResult reset(std::optional<VectorSeed>, const InfoDict&) { return {batch(), {}}; }
  VectorStepResult step(const Value&) {
    if (gate) gate->block();
    if (fire) fire->cancel();
    return {batch(), {1, 1}, {false, false}, {false, false}, {}};
  }
};
void vector_calls() {
  Gate gate;
  EnvServer server(VectorEnv(VectorScript{&gate}), EnvServerOptions{":0/env"});
  server.start();
  RemoteVectorEnv remote(RemoteEnvOptions{server.address()});
  ext::CancelToken token;
  auto actions =
      ext::reset(remote, token, VectorSeed(std::vector<int64_t>{1, 2}), InfoDict{}).observation;
  token.cancel();
  RLMeshValue *out = const_cast<RLMeshValue*>(actions.raw()), *info = out;
  double reward = 42;
  bool t = true, tr = true;
  size_t len = 99;
  CHECK(rlmesh_ext_remote_vector_env_step(remote.raw(), actions.raw(), token.raw(), &out, &reward,
                                          &t, &tr, 1, &len, &info) == RLMESH_ERR_INVALID_ARGUMENT);
  CHECK(out == actions.raw() && info == actions.raw() && reward == 42 && t && tr && len == 99);
  cancelled([&] { ext::step(remote, token, actions); });
  auto call = std::async(std::launch::async,
                         [&] { cancelled([&] { ext::step(remote, token, actions); }); });
  gate.wait();
  token.cancel();
  CHECK(call.wait_for(2s) == std::future_status::ready);
  call.get();
  gate.release();
  ext::reset(remote, token);
  auto result = ext::step(remote, token, actions);
  CHECK(result.reward.size() == 2);
  token.cancel();
  remote.reset();
  cancelled([&] { ext::reset(remote, token); });
  ext::reset(remote, token);
  remote.close();
  server.shutdown();
}
void immediate_completion() {
  for (bool handle_token : {false, true}) {
    ext::CancelToken per_call;
    auto remote_script = std::make_shared<Script>();
    EnvServer server(Env(remote_script), EnvServerOptions{":0/env"});
    server.start();
    RemoteEnv remote(RemoteEnvOptions{server.address()});
    remote.reset();
    auto remote_token = handle_token ? remote.cancel_handle() : per_call;
    remote_script->fire = &remote_token;
    cancelled([&] {
      if (handle_token)
        remote.step(Value(0));
      else
        ext::step(remote, remote_token, Value(0));
    });
    remote_script->fire = nullptr;
    remote.step(Value(0));
    remote.close();
    server.shutdown();

    auto vector_script = std::make_shared<VectorScript>();
    EnvServer vector_server(VectorEnv(vector_script), EnvServerOptions{":0/env"});
    vector_server.start();
    RemoteVectorEnv vector(RemoteEnvOptions{vector_server.address()});
    auto actions = vector.reset().observation;
    auto vector_token = handle_token ? vector.cancel_handle() : per_call;
    vector_script->fire = &vector_token;
    cancelled([&] {
      if (handle_token)
        vector.step(actions);
      else
        ext::step(vector, vector_token, actions);
    });
    vector_script->fire = nullptr;
    vector.step(actions);
    vector.close();
    vector_server.shutdown();
  }
}
void shared_server_token() {
  ext::CancelToken token;
  Factory factory;
  auto server = ext::start(factory, ":0/env",
                           with<EnvFactoryServeOptions>([&](auto& o) { o.cancel = token; }));
  Gate gate;
  auto script = std::make_shared<Script>();
  script->gate = &gate;
  EnvServer gated(Env(script), EnvServerOptions{":0/env"});
  gated.start();
  RemoteEnv remote(RemoteEnvOptions{gated.address()});
  remote.reset();
  auto call = std::async(std::launch::async,
                         [&] { cancelled([&] { ext::step(remote, token, Value(0)); }); });
  gate.wait();
  token.cancel();
  gate.release();
  call.get();
  cancelled([&] { server.wait(2s); });
  token.cancel();
  cancelled([&] { ext::reset(remote, token); });
  ext::reset(remote, token);
  remote.close();
  gated.shutdown();
}
#ifndef _WIN32
volatile std::sig_atomic_t handled = 0;
void interrupted_runs() {
  struct Interrupt : RunHooks {
    int64_t after = 0;
    void on_step(const StepEvent& event) override {
      if (event.step == 1) std::raise(SIGINT);
      if (after && event.step == after) throw StopRun();
    }
  } hooks;
  Env env(Script{});
  RunOptions options;
  options.hooks = &hooks;
  cancelled([&] { run(RANDOM_SAMPLE, env, options); });

  // A program's own handler stays in charge.
  std::signal(SIGINT, [](int) { handled = 1; });
  hooks.after = 3;
  CHECK(run(RANDOM_SAMPLE, env, options).num_episodes() == 1);
  CHECK(handled);
  std::signal(SIGINT, SIG_DFL);
}
#endif
}  // namespace
int main() {
#ifndef _WIN32
  interrupted_runs();
#endif
  remote_calls();
  vector_calls();
  immediate_completion();
  shared_server_token();
}
