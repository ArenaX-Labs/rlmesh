#include <cstdio>
#include <cstring>

#include "rlmesh_map.h"

using rlmesh::Command;
using rlmesh::Safe;

template <typename P>
bool valid(const P& part) {
  rlmesh::detail::MapWriter map;
  rlmesh::detail::write(map, "part", part);
  return map.ok();
}

int main() {
  rlmesh::detail::MapWriter map;
  rlmesh::detail::write(map, "hand", rlmesh::Gripper{.hz = 20, .safe = Safe::Stop});
  rlmesh::detail::write(map, "eyes",
                        rlmesh::Joints<2>{
                            .names = {"pan", "tilt"},
                            .hz = 50,
                            .command = Command::Position,
                            .safe = Safe::Hold,
                            .limits = {{-0.6, 0.6}, {-0.4, 0.4}},
                        });
  rlmesh::detail::write(map, "led",
                        rlmesh::Custom<std::array<float, 3>>{
                            .kind = "light/led",
                            .field = "rgb",
                            .hz = 10,
                            .command = "set",
                            .safe = Safe::Hold,
                        });
  const char* want =
      "{\"hand\":{\"kind\":\"gripper\",\"hz\":20.0000,\"command\":\"position\",\"safe\":\"stop\"},"
      "\"eyes\":{\"kind\":\"joints\",\"names\":[\"pan\",\"tilt\"],\"fields\":[\"pos\"],"
      "\"hz\":50.0000,\"command\":\"position\",\"safe\":\"hold\","
      "\"limits\":{\"pos\":[[-0.6000,0.6000],[-0.4000,0.4000]]}},"
      "\"led\":{\"kind\":\"light/led\",\"hz\":10.0000,\"fields\":{\"rgb\":[\"float32\",[3]]},"
      "\"command\":\"set\",\"command_fields\":{\"rgb\":[\"float32\",[3]]},\"safe\":\"hold\"}}";
  String got = map.json();
  if (!map.ok() || map.parts() != 3 || strcmp(got.c_str(), want) != 0) {
    fprintf(stderr, "map:\n got  %s\n want %s\n", got.c_str(), want);
    return 1;
  }

  rlmesh::detail::MapWriter defaults;
  rlmesh::detail::write(defaults, "lid", rlmesh::Gripper{.hz = 20});
  rlmesh::detail::write(
      defaults, "wheel",
      rlmesh::Joints<1>{.names = {"axle"}, .hz = 50, .command = Command::Velocity});
  String safe = defaults.json();
  if (!defaults.ok() || strstr(safe.c_str(), "\"position\",\"safe\":\"hold\"") == nullptr ||
      strstr(safe.c_str(), "\"velocity\",\"safe\":\"stop\"") == nullptr) {
    fprintf(stderr, "defaults: %s\n", safe.c_str());
    return 1;
  }

  struct {
    const char* what;
    bool ok;
  } cases[] = {
      {"a velocity that holds",
       valid(rlmesh::Joints<1>{
           .names = {"a"}, .hz = 50, .command = Command::Velocity, .safe = Safe::Hold})},
      {"a commanded custom part without a safe behaviour",
       valid(rlmesh::Custom<float>{
           .kind = "k", .field = "f", .hz = 10, .command = "set", .safe = std::nullopt})},
      {"a custom velocity that holds",
       valid(rlmesh::Custom<float>{
           .kind = "k", .field = "f", .hz = 10, .command = "velocity", .safe = Safe::Hold})},
      {"a start outside its limits",
       valid(rlmesh::Joints<1>{
           .names = {"a"}, .hz = 50, .command = Command::Position, .limits = {{0.5, 1}}})},
      {"a gripper that starts outside its range", valid(rlmesh::Gripper{.hz = 20, .start = 90})},
      {"a missing joint name",
       valid(rlmesh::Joints<2>{.names = {"a"}, .hz = 50, .safe = Safe::Hold})},
      {"a missing custom kind",
       valid(rlmesh::Custom<float>{.kind = nullptr, .field = "f", .hz = 10, .safe = Safe::Hold})},
      {"limits for only some joints", valid(rlmesh::Joints<2>{.names = {"a", "b"},
                                                              .hz = 50,
                                                              .command = Command::Position,
                                                              .safe = Safe::Hold,
                                                              .limits = {{-1, 1}}})},
      {"limits on joints without a command",
       valid(rlmesh::Joints<1>{.names = {"a"}, .hz = 50, .safe = Safe::Hold, .limits = {{-1, 1}}})},
      {"a rate that is not a number", valid(rlmesh::Gripper{.hz = NAN, .safe = Safe::Hold})},
  };
  for (const auto& c : cases) {
    if (c.ok) {
      fprintf(stderr, "accepted %s\n", c.what);
      return 1;
    }
  }
  return 0;
}
