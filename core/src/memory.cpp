#include "cortex/memory.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace cortex {
namespace {

std::atomic<std::size_t> g_allocated{0};
std::atomic<std::size_t> g_peak{0};
std::atomic<std::size_t> g_buffers{0};

void note_allocate(std::size_t n) {
  const std::size_t cur = g_allocated.fetch_add(n) + n;
  std::size_t peak = g_peak.load();
  while (cur > peak && !g_peak.compare_exchange_weak(peak, cur)) {
  }
  g_buffers.fetch_add(1);
}

void note_free(std::size_t n) {
  g_allocated.fetch_sub(n);
  g_buffers.fetch_sub(1);
}

}  // namespace

void* aligned_alloc_bytes(std::size_t nbytes, std::size_t alignment) {
  if (nbytes == 0) nbytes = alignment;
#if defined(_WIN32)
  void* p = _aligned_malloc(nbytes, alignment);
#else
  void* p = std::aligned_alloc(alignment, ((nbytes + alignment - 1) / alignment) * alignment);
#endif
  if (p == nullptr) throw std::bad_alloc();
  return p;
}

void aligned_free_bytes(void* p) {
#if defined(_WIN32)
  _aligned_free(p);
#else
  std::free(p);
#endif
}

Storage::Storage(std::size_t nbytes, DType dtype) : nbytes_(nbytes), dtype_(dtype) {
  data_ = aligned_alloc_bytes(nbytes == 0 ? dtype_size(dtype) : nbytes);
  std::memset(data_, 0, nbytes == 0 ? dtype_size(dtype) : nbytes);
  note_allocate(nbytes);
}

Storage::~Storage() {
  aligned_free_bytes(data_);
  note_free(nbytes_);
}

MemoryStats memory_stats() {
  MemoryStats s;
  s.allocated_bytes = g_allocated.load();
  s.peak_bytes = g_peak.load();
  s.live_buffers = g_buffers.load();
  return s;
}

void reset_peak_memory() { g_peak.store(g_allocated.load()); }

}  // namespace cortex
