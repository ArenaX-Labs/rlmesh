#include "cpp_mixed.hpp"

rlmesh::RunOptions mixed_options(rlmesh::RunOptions options) {
  options.episodes = 2;
  options.seeds = {0, 1};
  return options;
}
rlmesh::Span<const int> mixed_view(rlmesh::Span<const int> values) { return values; }
rlmesh::Model mixed_model() {
  return rlmesh::Model([](const rlmesh::Value& value) { return value; });
}
size_t mixed_run_options_size() { return sizeof(rlmesh::RunOptions); }
