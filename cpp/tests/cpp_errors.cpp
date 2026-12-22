#include <cassert>
#include <cstdlib>
#include <rlmesh.hpp>
#include <type_traits>

static_assert(std::is_base_of_v<rlmesh::RuntimeError, rlmesh::RLMeshException>);
static_assert(std::is_base_of_v<rlmesh::RLMeshException, rlmesh::ProtocolException>);
static_assert(std::is_base_of_v<rlmesh::RLMeshException, rlmesh::EnvironmentException>);
static_assert(
    std::is_base_of_v<rlmesh::EnvironmentException, rlmesh::RecoverableEnvironmentException>);
static_assert(std::is_base_of_v<rlmesh::RLMeshException, rlmesh::ModelException>);
static_assert(std::is_base_of_v<rlmesh::ValueError, rlmesh::AdapterResolutionError>);
static_assert(std::is_base_of_v<rlmesh::OSError, rlmesh::ConnectionError>);
static_assert(std::is_base_of_v<rlmesh::OSError, rlmesh::TimeoutError>);
static_assert(std::is_base_of_v<std::exception, rlmesh::ext::CancelledError>);
static_assert(!std::is_base_of_v<rlmesh::RLMeshException, rlmesh::ValueError>);
static_assert(!std::is_base_of_v<rlmesh::RuntimeError, rlmesh::OSError>);
static_assert(std::is_base_of_v<std::logic_error, rlmesh::TypeError>);

struct RecoverableEnv {
  rlmesh::spaces::Space observation_space() const { return rlmesh::spaces::Discrete(2); }
  rlmesh::spaces::Space action_space() const { return rlmesh::spaces::Discrete(2); }
  rlmesh::ResetResult reset(std::optional<int64_t>, const rlmesh::InfoDict&) { return {0, {}}; }
  rlmesh::StepResult step(const rlmesh::Value&) {
    throw rlmesh::RecoverableEnvironmentException("raw C++ retry text");
  }
};

// Destroyed after main returns: neither a failing call there nor a running server ends the process.
struct FailsAtExit {
  ~FailsAtExit() {
    try {
      rlmesh::Value("late").as_int();
      std::abort();
    } catch (const rlmesh::TypeError&) {
    }
  }
} fails_at_exit;
std::optional<rlmesh::EnvServer> served_at_exit;

int main() {
  served_at_exit.emplace(RecoverableEnv{}, rlmesh::EnvServerOptions{":0/env"});
  served_at_exit->start();
  {
    rlmesh::EnvServer first(RecoverableEnv{}, rlmesh::EnvServerOptions{":0/env"});
    const rlmesh::EnvServer second(std::move(first));
    try {
      first.start();
      assert(false);
    } catch (const rlmesh::ValueError&) {
    }
    assert(!second.address().empty());
  }
  try {
    rlmesh::Value("text").as_int();
    assert(false);
  } catch (const rlmesh::TypeError&) {
  }
  try {
    rlmesh::spaces::Discrete invalid(0);
    assert(false);
  } catch (const rlmesh::ValueError&) {
  }
  try {
    throw rlmesh::RecoverableEnvironmentException("retry");
  } catch (const rlmesh::EnvironmentException& e) {
    assert(e.is_recoverable());
    assert(e.code() == rlmesh::ErrorCode::Internal);
    assert(std::string(e.what()) == "[INTERNAL] retry");
  }
  try {
    throw rlmesh::ext::CancelledError();
  } catch (const std::exception& e) {
    assert(std::string(e.what()) == "cancelled");
  }
  rlmesh::EnvServer server(RecoverableEnv{}, rlmesh::EnvServerOptions{":0/env"});
  server.start();
  const std::string probe = R"PY(uv run --no-sync python -c '
import sys
import rlmesh
import rlmesh.numpy
env = rlmesh.numpy.RemoteEnv(sys.argv[1])
with env:
    env.reset()
    try:
        env.step(0)
    except rlmesh.RecoverableEnvironmentException as error:
        assert error.code == "INTERNAL", error.code
        assert error.is_recoverable
        assert error.args[0] == "step failed: raw C++ retry text", error.args
        assert str(error) == "[INTERNAL] step failed: raw C++ retry text", str(error)
    else:
        raise AssertionError("expected recoverable C++ environment failure")
' )PY" + server.address();
  const int result = std::system(probe.c_str());
  assert(result == 0);
  server.shutdown();
}
