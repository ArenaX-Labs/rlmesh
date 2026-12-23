#define rlmesh_ext_box_elementwise_new test_box_new
#define rlmesh_space_free test_space_free
#define rlmesh_space_kind test_space_kind
#define rlmesh_space_clone test_space_clone
#include <cassert>
#include <rlmesh.hpp>
namespace {
int frees = 0;
unsigned char space;
}  // namespace
extern "C" RLMeshStatus test_box_new(const RLMeshBound*, const RLMeshBound*, size_t, const int64_t*,
                                     size_t, const RLMeshBoxOptions*, RLMeshSpace** out) {
  *out = reinterpret_cast<RLMeshSpace*>(&space);
  return RLMESH_OK;
}
extern "C" void test_space_free(RLMeshSpace* p) {
  assert(p == reinterpret_cast<RLMeshSpace*>(&space));
  ++frees;
}
extern "C" RLMeshSpaceKind test_space_kind(const RLMeshSpace*) { return RLMESH_SPACE_KIND_BOX; }
extern "C" RLMeshSpace* test_space_clone(const RLMeshSpace*) { throw std::bad_alloc(); }
int main() {
  try {
    rlmesh::ext::box_elementwise({0}, {1}, {1});
    assert(false);
  } catch (const std::bad_alloc&) {
  }
  assert(frees == 1);
}
