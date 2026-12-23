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
  auto handle = remote.cancel_handle();
  remote.reset(1);
  auto call = std::async(std::launch::async, [&] { cancelled([&] { remote.step(0); }); });
  gate.wait();
  handle.cancel();
  CHECK(call.wait_for(2s) == std::future_status::ready);
  call.get();
  gate.release();
  remote.reset();
  remote.step(0);
  handle.cancel();
  cancelled([&] { remote.step(0); });
  remote.step(0);
  remote.close();
  try {
    remote.reset();
    CHECK(false);
  } catch (const RuntimeError&) {
  }
  server.shutdown();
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
  auto handle = remote.cancel_handle();
  const auto actions = remote.reset(VectorSeed(std::vector<int64_t>{1, 2})).observation;
  auto* out = const_cast<RLMeshValue*>(actions.raw());
  auto* info = out;
  double reward = 42;
  bool t = true, tr = true;
  size_t len = 99;
  CHECK(rlmesh_remote_vector_env_step(remote.raw(), actions.raw(), &out, &reward, &t, &tr, 1, &len,
                                      &info) == RLMESH_ERR_INVALID_ARGUMENT);
  CHECK(out == actions.raw() && info == actions.raw() && reward == 42 && t && tr && len == 99);
  auto call = std::async(std::launch::async, [&] { cancelled([&] { remote.step(actions); }); });
  gate.wait();
  handle.cancel();
  CHECK(call.wait_for(2s) == std::future_status::ready);
  call.get();
  gate.release();
  remote.reset();
  CHECK(remote.step(actions).reward.size() == 2);
  handle.cancel();
  cancelled([&] { remote.reset(); });
  remote.reset();
  remote.close();
  server.shutdown();
}
void a_cancel_beats_the_answer() {
  auto script = std::make_shared<Script>();
  EnvServer server(Env(script), EnvServerOptions{":0/env"});
  server.start();
  RemoteEnv remote(RemoteEnvOptions{server.address()});
  auto handle = remote.cancel_handle();
  remote.reset();
  script->fire = &handle;
  cancelled([&] { remote.step(0); });
  script->fire = nullptr;
  remote.reset();
  remote.step(0);
  remote.close();
  server.shutdown();

  auto lanes = std::make_shared<VectorScript>();
  EnvServer vector_server(VectorEnv(lanes), EnvServerOptions{":0/env"});
  vector_server.start();
  RemoteVectorEnv vector(RemoteEnvOptions{vector_server.address()});
  auto vector_handle = vector.cancel_handle();
  const auto actions = vector.reset().observation;
  lanes->fire = &vector_handle;
  cancelled([&] { vector.step(actions); });
  lanes->fire = nullptr;
  vector.reset();
  vector.step(actions);
  vector.close();
  vector_server.shutdown();
}
void a_factory_server_stops_with_its_token() {
  ext::CancelToken token;
  Factory factory;
  auto server = ext::start(factory, ":0/env",
                           with<EnvFactoryServeOptions>([&](auto& o) { o.cancel = token; }));
  token.cancel();
  cancelled([&] { server.wait(2s); });
}
void a_start_that_fails_after_a_cancel_reports_the_cancel() {
  ext::CancelToken token;
  Factory factory;
  factory.fire = &token;
  factory.fail = true;
  const auto options = with<EnvFactoryServeOptions>([&](auto& o) { o.cancel = token; });
  cancelled([&] { ext::start(factory, ":0/env", options); });
  factory.serve(":0/env", options);
  CHECK(factory.builds == 2);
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
  a_cancel_beats_the_answer();
  a_factory_server_stops_with_its_token();
  a_start_that_fails_after_a_cancel_reports_the_cancel();
}
