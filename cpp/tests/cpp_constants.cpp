#include <cassert>
#include <rlmesh.hpp>
int main() {
  const auto& parts = rlmesh::adapters::PARTS();
  assert(parts.size() == 7 && std::string(parts[0]) == rlmesh::adapters::LEFT_ARM);
  assert(&rlmesh::adapters::PARTS() == &parts);
}
