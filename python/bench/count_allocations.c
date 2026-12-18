/* Counts every heap allocation of the process it is preloaded into (LD_PRELOAD,
 * Linux and glibc): Python, NumPy and native extensions alike. Read the totals
 * with ctypes.CDLL(None).rlmesh_allocated_bytes(). valloc, pvalloc and
 * reallocarray are not counted. */
#include <errno.h>
#include <stddef.h>
#include <stdint.h>

extern void *__libc_malloc(size_t);
extern void *__libc_calloc(size_t, size_t);
extern void *__libc_realloc(void *, size_t);
extern void *__libc_memalign(size_t, size_t);
extern void __libc_free(void *);

static uint64_t bytes, blocks;

static void counted(size_t n) {
  __atomic_fetch_add(&bytes, n, __ATOMIC_RELAXED);
  __atomic_fetch_add(&blocks, 1, __ATOMIC_RELAXED);
}

uint64_t rlmesh_allocated_bytes(void) {
  return __atomic_load_n(&bytes, __ATOMIC_RELAXED);
}
uint64_t rlmesh_allocated_blocks(void) {
  return __atomic_load_n(&blocks, __ATOMIC_RELAXED);
}

void *malloc(size_t n) {
  counted(n);
  return __libc_malloc(n);
}

void *calloc(size_t count, size_t n) {
  counted(count * n);
  return __libc_calloc(count, n);
}

/* Counted at its new size, as DHAT counts it. */
void *realloc(void *p, size_t n) {
  counted(n);
  return __libc_realloc(p, n);
}

void free(void *p) { __libc_free(p); }

void *memalign(size_t alignment, size_t n) {
  counted(n);
  return __libc_memalign(alignment, n);
}

void *aligned_alloc(size_t alignment, size_t n) {
  counted(n);
  return __libc_memalign(alignment, n);
}

int posix_memalign(void **out, size_t alignment, size_t n) {
  counted(n);
  void *p = __libc_memalign(alignment, n);
  if (!p)
    return ENOMEM;
  *out = p;
  return 0;
}
