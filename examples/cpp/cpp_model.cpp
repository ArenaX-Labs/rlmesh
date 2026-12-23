// A model that moves a point to the origin, run against an env at an address.
#include <algorithm>
#include <iostream>
#include <rlmesh.hpp>

using namespace rlmesh;

int main(int argc, char** argv) try {
  Model model([](const Value& position) {
    auto move = position.to_vector<float>();
    for (float& x : move) x = std::clamp(-10 * x, -1.0f, 1.0f);
    return Tensor(move);
  });

  const RunResult result =
      model.run(argc > 1 ? argv[1] : "localhost:7447/env", {.seeds = {7, 8, 9}});
  for (const auto& episode : result.episodes)
    std::cout << "seed " << *episode.seed << ": " << episode.steps << " steps, reward "
              << episode.reward << "\n";
} catch (const std::exception& error) {
  std::cerr << error.what() << "\n";
  return 1;
}
