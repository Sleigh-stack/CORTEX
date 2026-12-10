// CORTEX — memory primitives.
//
// Storage owns one aligned, reference-counted buffer. Tensors share storage,
// so views (transpose, slice) never copy data. Allocation is tracked so the
// engine and CORTEX Studio can report real memory use instead of guesses.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace cortex {

enum class DType : std::uint8_t { Float32 = 0, Float64 = 1 };

inline std::size_t dtype_size(DType dt) {
  return dt == DType::Float32 ? sizeof(float) : sizeof(double);
}

inline const char* dtype_name(DType dt) {
  return dt == DType::Float32 ? "float32" : "float64";
}

struct MemoryStats {
  std::size_t allocated_bytes{0};
  std::size_t peak_bytes{0};
  std::size_t live_buffers{0};
};

// Process-wide allocation accounting.
MemoryStats memory_stats();
void reset_peak_memory();

void* aligned_alloc_bytes(std::size_t nbytes, std::size_t alignment = 64);
void aligned_free_bytes(void* p);

class Storage {
 public:
  Storage(std::size_t nbytes, DType dtype);
  ~Storage();

  Storage(const Storage&) = delete;
  Storage& operator=(const Storage&) = delete;

  void* data() noexcept { return data_; }
  const void* data() const noexcept { return data_; }
  std::size_t nbytes() const noexcept { return nbytes_; }
  DType dtype() const noexcept { return dtype_; }

  template <typename T>
  T* as() noexcept {
    return static_cast<T*>(data_);
  }

  template <typename T>
  const T* as() const noexcept {
    return static_cast<const T*>(data_);
  }

 private:
  void* data_{nullptr};
  std::size_t nbytes_{0};
  DType dtype_{DType::Float32};
};

using StoragePtr = std::shared_ptr<Storage>;

}  // namespace cortex
