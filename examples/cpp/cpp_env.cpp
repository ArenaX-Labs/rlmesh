// A point that must reach the origin, served to models at an address.
#include <cmath>
#include <iostream>
#include <random>
#include <rlmesh.hpp>

using namespace rlmesh;

class PointReach {
  std::mt19937 random_;
  std::vector<float> position_;
  int steps_ = 0;

 public:
  spaces::Space observation_space() const { return spaces::Box(-INFINITY, INFINITY, {3}); }
  spaces::Space action_space() const { return spaces::Box(-1, 1, {3}); }

  ResetResult reset(std::optional<int64_t> seed, const InfoDict&) {
    if (seed) random_.seed(static_cast<uint32_t>(*seed));
    std::uniform_real_distribution<float> start(-1, 1);
    position_ = {start(random_), start(random_), start(random_)};
    steps_ = 0;
    return {Tensor(position_)};
  }

  StepResult step(const Value& action) {
    const auto move = action.to_vector<float>();
    for (size_t i = 0; i < 3; ++i) position_[i] += 0.1f * move[i];
    const float distance = std::hypot(position_[0], position_[1], position_[2]);
    return {.observation = Tensor(position_),
            .reward = -distance,
            .terminated = distance < 0.01f,
            .truncated = ++steps_ == 100};
  }
};

int main(int argc, char** argv) try {
  EnvServer server(PointReach{}, {.address = argc > 1 ? argv[1] : "localhost:7447/env"});
  std::cout << "serving " << server.address() << std::endl;
  server.serve();
} catch (const std::exception& error) {
  std::cerr << error.what() << "\n";
  return 1;
}
