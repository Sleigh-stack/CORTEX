#include <algorithm>
#include <atomic>
#include <functional>
#include <thread>
#include <vector>

#include "cortex/tensor.h"
#include "internal.h"

namespace cortex {
namespace {

std::atomic<int> g_threads{0};

int detect_threads() {
  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) hc = 4;
  return static_cast<int>(hc);
}

}  // namespace

int hardware_threads() { return detect_threads(); }

void set_num_threads(int n) { g_threads.store(n < 1 ? 1 : n); }

int num_threads() {
  int t = g_threads.load();
  if (t <= 0) {
    t = detect_threads();
    g_threads.store(t);
  }
  return t;
}

// Split independent work across workers. Chunks stay large on purpose: this is
// sized for matmul and convolution, not for element-wise loops.
void parallel_for(std::int64_t n, const std::function<void(std::int64_t, std::int64_t)>& body,
                  std::int64_t min_chunk) {
  const int workers = num_threads();
  if (workers <= 1 || n <= min_chunk) {
    body(0, n);
    return;
  }
  const std::int64_t chunks = std::min<std::int64_t>(workers, (n + min_chunk - 1) / min_chunk);
  const std::int64_t step = (n + chunks - 1) / chunks;
  std::vector<std::thread> pool;
  pool.reserve(static_cast<std::size_t>(chunks) - 1);
  for (std::int64_t c = 1; c < chunks; ++c) {
    const std::int64_t begin = c * step;
    const std::int64_t end = std::min(n, begin + step);
    if (begin >= end) break;
    pool.emplace_back([begin, end, &body]() { body(begin, end); });
  }
  body(0, std::min(n, step));
  for (auto& t : pool) t.join();
}

BroadcastPlan plan_broadcast(const ShapeVec& a_shape, const ShapeVec& a_strides,
                             const ShapeVec& b_shape, const ShapeVec& b_strides) {
  BroadcastPlan plan;
  plan.shape = broadcast_shapes(a_shape, b_shape);
  const std::size_t nd = plan.shape.size();
  plan.a_strides.assign(nd, 0);
  plan.b_strides.assign(nd, 0);
  for (std::size_t i = 0; i < nd; ++i) {
    const std::size_t ai = i + a_shape.size() - nd;
    const std::size_t bi = i + b_shape.size() - nd;
    const bool a_has = i >= nd - a_shape.size();
    const bool b_has = i >= nd - b_shape.size();
    if (a_has) {
      plan.a_strides[i] = a_shape[ai] == 1 ? 0 : a_strides[ai];
    }
    if (b_has) {
      plan.b_strides[i] = b_shape[bi] == 1 ? 0 : b_strides[bi];
    }
  }
  return plan;
}

TensorPtr reduce_grad_to(const TensorPtr& grad, const ShapeVec& target_shape) {
  auto g = grad->contiguous();
  if (g->shape() == target_shape) return g;
  // Sum over all broadcast axes, walking the source in logical order.
  auto out = Tensor::zeros(target_shape, g->dtype());
  const std::size_t nd = g->shape().size();
  const std::size_t offset = nd - target_shape.size();
  std::vector<std::int64_t> src_strides(nd, 0);
  const auto& gs = g->strides();
  for (std::size_t i = 0; i < nd; ++i) {
    if (i < offset) {
      src_strides[i] = 0;
    } else {
      const auto dim = target_shape[i - offset];
      src_strides[i] = dim == 1 ? 0 : gs[i];
    }
  }
  const std::int64_t n = g->numel();
  const ShapeVec& shape = g->shape();
  if (g->dtype() == DType::Float32) {
    const float* src = g->typed_data<float>();
    float* dst = out->raw_data() ? static_cast<float*>(out->raw_data()) : nullptr;
    std::int64_t so = 0;
    std::vector<std::int64_t> idx(nd, 0);
    for (std::int64_t i = 0; i < n; ++i) {
      dst[so] += src[i];
      for (std::int64_t d = static_cast<std::int64_t>(nd) - 1; d >= 0; --d) {
        const auto u = static_cast<std::size_t>(d);
        idx[u] += 1;
        so += src_strides[u];
        if (idx[u] < shape[u]) break;
        so -= src_strides[u] * shape[u];
        idx[u] = 0;
      }
    }
  } else {
    const double* src = g->typed_data<double>();
    double* dst = static_cast<double*>(out->raw_data());
    std::int64_t so = 0;
    std::vector<std::int64_t> idx(nd, 0);
    for (std::int64_t i = 0; i < n; ++i) {
      dst[so] += src[i];
      for (std::int64_t d = static_cast<std::int64_t>(nd) - 1; d >= 0; --d) {
        const auto u = static_cast<std::size_t>(d);
        idx[u] += 1;
        so += src_strides[u];
        if (idx[u] < shape[u]) break;
        so -= src_strides[u] * shape[u];
        idx[u] = 0;
      }
    }
  }
  return out;
}

}  // namespace cortex
