// CORTEX — internal parallel primitives and dtype dispatch.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

#include "cortex/tensor.h"

namespace cortex {

void note_graph_node();
int hardware_threads();

template <typename F>
void for_each_dtype(DType dt, F&& f) {
  if (dt == DType::Float32) {
    f(float{});
  } else {
    f(double{});
  }
}
void parallel_for(std::int64_t n, const std::function<void(std::int64_t, std::int64_t)>& body,
                  std::int64_t min_chunk = 2048);

struct BroadcastPlan {
  ShapeVec shape;
  std::vector<std::int64_t> a_strides;
  std::vector<std::int64_t> b_strides;
};

BroadcastPlan plan_broadcast(const ShapeVec& a_shape, const ShapeVec& a_strides,
                             const ShapeVec& b_shape, const ShapeVec& b_strides);

// Repeat an element pattern over an output shape (used for broadcast backward
// and for scalar-filled tensors).
void broadcast_copy(const void* src, DType dtype, const std::vector<std::int64_t>& src_strides,
                    void* dst, const ShapeVec& out_shape);

// Sum a dense gradient down to `target_shape`, collapsing broadcast dimensions.
TensorPtr reduce_grad_to(const TensorPtr& grad, const ShapeVec& target_shape);

// Generic strided gather used by view backward:
// dst is dense [numel], src is dense [numel]; dst[offset] += src[i].
void scatter_add_strided(void* dst, const TensorPtr& dst_layout, const void* src);

template <typename T>
inline T* data_of(Tensor& t) {
  return static_cast<T*>(t.raw_data());
}

template <typename T>
inline const T* data_of(const Tensor& t) {
  return static_cast<const T*>(t.raw_data());
}

}  // namespace cortex
