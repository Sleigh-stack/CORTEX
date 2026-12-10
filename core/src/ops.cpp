// CORTEX — differentiable operations and their backward rules.
#include "cortex/ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include "internal.h"

namespace cortex {
namespace {

constexpr double kSqrt2 = 1.41421356237309504880168872420969808;
constexpr double kInvSqrt2Pi = 0.39894228040143267793994605993438187;

const char* check_same_dtype(const TensorPtr& a, const TensorPtr& b, const char* op) {
  if (a->dtype() != b->dtype()) {
    throw std::invalid_argument(std::string("cortex: ") + op + " needs matching dtypes, got " +
                                dtype_name(a->dtype()) + " and " + dtype_name(b->dtype()));
  }
  return op;
}

void node_ready(const TensorPtr& out, const TensorPtr& a, const TensorPtr& b,
                std::shared_ptr<GradNode> node, const char* name) {
  node->inputs = {a, b};
  node->input_names = {"a", "b"};
  out->set_grad_fn(node);
  out->set_requires_grad(true);
  note_graph_node();
}

// ---------------------------------------------------------------------------
// Element-wise binary kernels
// ---------------------------------------------------------------------------
enum class BinKind { Add, Sub, Mul, Div };

template <typename T, typename F>
void binary_kernel(const T* a, const std::int64_t* sa, const T* b, const std::int64_t* sb, T* out,
                   const ShapeVec& shape, F f) {
  const std::int64_t n = shape_numel(shape);
  const std::int64_t nd = static_cast<std::int64_t>(shape.size());
  if (n == 0) return;
  bool dense = true;
  std::int64_t stride = 1;
  for (std::int64_t i = nd - 1; i >= 0 && dense; --i) {
    const auto u = static_cast<std::size_t>(i);
    if (shape[u] == 1) continue;
    if (sa[u] != stride || sb[u] != stride) dense = false;
    stride *= shape[u];
  }
  if (dense) {
    // Single-threaded on purpose: measured thread-spawn cost exceeds the gain
    // for element-wise loops at these sizes (see docs/benchmarks.md).
    for (std::int64_t i = 0; i < n; ++i) out[i] = f(a[i], b[i]);
    return;
  }
  std::int64_t oa = 0, ob = 0;
  std::vector<std::int64_t> idx(static_cast<std::size_t>(nd), 0);
  for (std::int64_t i = 0; i < n; ++i) {
    out[i] = f(a[oa], b[ob]);
    for (std::int64_t d = nd - 1; d >= 0; --d) {
      const auto u = static_cast<std::size_t>(d);
      idx[u] += 1;
      oa += sa[u];
      ob += sb[u];
      if (idx[u] < shape[u]) break;
      oa -= sa[u] * shape[u];
      ob -= sb[u] * shape[u];
      idx[u] = 0;
    }
  }
}

TensorPtr binary_forward(const TensorPtr& a_raw, const TensorPtr& b_raw, DType dt, BinKind kind) {
  auto a = a_raw->contiguous();
  auto b = b_raw->contiguous();
  const BroadcastPlan plan =
      plan_broadcast(a->shape(), a->strides(), b->shape(), b->strides());
  auto out = Tensor::empty(plan.shape, dt);
  for_each_dtype(dt, [&](auto tag) {
    using T = decltype(tag);
    const T* ap = a->typed_data<T>();
    const T* bp = b->typed_data<T>();
    T* op = out->typed_data<T>();
    auto fn = [kind](T x, T y) -> T {
      switch (kind) {
        case BinKind::Add: return x + y;
        case BinKind::Sub: return x - y;
        case BinKind::Mul: return x * y;
        case BinKind::Div: return x / y;
      }
      return x;
    };
    binary_kernel<T>(ap, plan.a_strides.data(), bp, plan.b_strides.data(), op, plan.shape,
                     fn);
  });
  return out;
}

class BinaryBackward final : public GradNode {
 public:
  BinKind kind;
  ShapeVec a_shape, b_shape;
  TensorPtr a, b;

  BinaryBackward(BinKind k, ShapeVec as, ShapeVec bs, TensorPtr av, TensorPtr bv)
      : kind(k), a_shape(std::move(as)), b_shape(std::move(bs)), a(std::move(av)), b(std::move(bv)) {}

  void backward(const TensorPtr& g) override {
    auto grad = g->contiguous();
    switch (kind) {
      case BinKind::Add:
        inputs[0]->accumulate_grad(reduce_grad_to(grad, a_shape));
        inputs[1]->accumulate_grad(reduce_grad_to(grad, b_shape));
        break;
      case BinKind::Sub:
        inputs[0]->accumulate_grad(reduce_grad_to(grad, a_shape));
        inputs[1]->accumulate_grad(reduce_grad_to(neg(grad), b_shape));
        break;
      case BinKind::Mul:
        inputs[0]->accumulate_grad(reduce_grad_to(mul(grad, b), a_shape));
        inputs[1]->accumulate_grad(reduce_grad_to(mul(grad, a), b_shape));
        break;
      case BinKind::Div:
        inputs[0]->accumulate_grad(reduce_grad_to(div(grad, b), a_shape));
        inputs[1]->accumulate_grad(
            reduce_grad_to(neg(div(mul(grad, a), mul(b, b))), b_shape));
        break;
    }
  }
  const char* op_name() const override {
    switch (kind) {
      case BinKind::Add: return "AddBackward";
      case BinKind::Sub: return "SubBackward";
      case BinKind::Mul: return "MulBackward";
      case BinKind::Div: return "DivBackward";
    }
    return "BinaryBackward";
  }
};

TensorPtr make_binary(const TensorPtr& a, const TensorPtr& b, BinKind kind, const char* name) {
  check_same_dtype(a, b, name);
  const bool track = autograd_enabled() && (a->requires_grad() || b->requires_grad());
  auto out = binary_forward(a, b, a->dtype(), kind);
  if (track) {
    auto ac = a->contiguous();
    auto bc = b->contiguous();
    node_ready(out, ac, bc,
               std::make_shared<BinaryBackward>(kind, ac->shape(), bc->shape(), ac, bc), name);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Element-wise unary kernels
// ---------------------------------------------------------------------------
enum class UnKind { Neg, Exp, Log, Sqrt, Relu, Gelu, Sigmoid, Tanh, Pow, MulScalar };

TensorPtr positive_mask(const TensorPtr& x);
TensorPtr gelu_grad(const TensorPtr& x);

class UnaryBackward final : public GradNode {
 public:
  UnKind kind;
  TensorPtr input;
  // Weak on purpose: the output owns this node, so a strong reference would
  // form a cycle and leak the whole graph chain on every iteration.
  std::weak_ptr<Tensor> output_weak;
  double exponent{2.0};

  UnaryBackward(UnKind k, TensorPtr in, TensorPtr out, double exp = 2.0)
      : kind(k), input(std::move(in)), output_weak(std::move(out)), exponent(exp) {}

  void backward(const TensorPtr& g) override {
    auto output = output_weak.lock();
    if (!output) return;
    auto grad = g->contiguous();
    switch (kind) {
      case UnKind::Neg:
        inputs[0]->accumulate_grad(neg(grad));
        break;
      case UnKind::Exp:
        inputs[0]->accumulate_grad(mul(grad, output));
        break;
      case UnKind::Log:
        inputs[0]->accumulate_grad(div(grad, input));
        break;
      case UnKind::Sqrt: {
        // d/dx sqrt(x) = 1 / (2 sqrt(x))
        auto denom = mul_scalar(output, 2.0);
        inputs[0]->accumulate_grad(div(grad, denom));
        break;
      }
      case UnKind::Relu:
        inputs[0]->accumulate_grad(mul(grad, positive_mask(input)));
        break;
      case UnKind::Gelu:
        inputs[0]->accumulate_grad(mul(grad, gelu_grad(input)));
        break;
      case UnKind::Sigmoid:
        inputs[0]->accumulate_grad(mul(grad, mul(output, rsub_scalar(output, 1.0))));
        break;
      case UnKind::Tanh:
        inputs[0]->accumulate_grad(mul(grad, mul_scalar(sub_scalar(mul(output, output), 1.0), -1.0)));
        break;
      case UnKind::Pow:
        inputs[0]->accumulate_grad(
            mul(grad, mul_scalar(pow_scalar(input, exponent - 1.0), exponent)));
        break;
      case UnKind::MulScalar:
        inputs[0]->accumulate_grad(mul_scalar(grad, exponent));
        break;
    }
  }
  const char* op_name() const override {
    switch (kind) {
      case UnKind::Neg: return "NegBackward";
      case UnKind::Exp: return "ExpBackward";
      case UnKind::Log: return "LogBackward";
      case UnKind::Sqrt: return "SqrtBackward";
      case UnKind::Relu: return "ReluBackward";
      case UnKind::Gelu: return "GeluBackward";
      case UnKind::Sigmoid: return "SigmoidBackward";
      case UnKind::Tanh: return "TanhBackward";
      case UnKind::Pow: return "PowBackward";
      case UnKind::MulScalar: return "MulScalarBackward";
    }
    return "UnaryBackward";
  }
};

TensorPtr positive_mask(const TensorPtr& x) {
  auto c = x->contiguous();
  auto out = Tensor::zeros(c->shape(), c->dtype());
  for_each_dtype(c->dtype(), [&](auto tag) {
    using T = decltype(tag);
    const T* s = c->typed_data<T>();
    T* d = out->typed_data<T>();
    for (std::int64_t i = 0; i < c->numel(); ++i) d[i] = s[i] > T(0) ? T(1) : T(0);
  });
  return out;
}

// d/dx of the tanh approximation of GELU.
TensorPtr gelu_grad(const TensorPtr& x) {
  auto c = x->contiguous();
  auto out = Tensor::empty(c->shape(), c->dtype());
  for_each_dtype(c->dtype(), [&](auto tag) {
    using T = decltype(tag);
    const T* s = c->typed_data<T>();
    T* d = out->typed_data<T>();
    for (std::int64_t i = 0; i < c->numel(); ++i) {
      const double v = static_cast<double>(s[i]);
      const double cdf = 0.5 * (1.0 + std::erf(v / kSqrt2));
      const double pdf = kInvSqrt2Pi * std::exp(-0.5 * v * v);
      d[i] = static_cast<T>(cdf + v * pdf);
    }
  });
  return out;
}

TensorPtr unary_forward(const TensorPtr& a_raw, UnKind kind, double exponent) {
  auto a = a_raw->contiguous();
  auto out = Tensor::empty(a->shape(), a->dtype());
  for_each_dtype(a->dtype(), [&](auto tag) {
    using T = decltype(tag);
    const T* s = a->typed_data<T>();
    T* d = out->typed_data<T>();
    const std::int64_t n = a->numel();
    if (kind == UnKind::Relu) {
      // ReLU needs no double promotion; this typed loop is roughly twice as fast
      // as the generic switch path on float32 data.
      for (std::int64_t i = 0; i < n; ++i) d[i] = s[i] > T(0) ? s[i] : T(0);
      return;
    }
    for (std::int64_t i = 0; i < n; ++i) {
      const double x = static_cast<double>(s[i]);
      double y = x;
      switch (kind) {
        case UnKind::Neg: y = -x; break;
        case UnKind::Exp: y = std::exp(x); break;
        case UnKind::Log: y = std::log(x); break;
        case UnKind::Sqrt: y = std::sqrt(x); break;
        case UnKind::Relu: y = x > 0.0 ? x : 0.0; break;
        case UnKind::Gelu: y = 0.5 * x * (1.0 + std::erf(x / kSqrt2)); break;
        case UnKind::Sigmoid: y = 1.0 / (1.0 + std::exp(-x)); break;
        case UnKind::Tanh: y = std::tanh(x); break;
        case UnKind::Pow: y = std::pow(x, exponent); break;
        case UnKind::MulScalar: y = x * exponent; break;
      }
      d[i] = static_cast<T>(y);
    }
  });
  return out;
}

TensorPtr make_unary(const TensorPtr& a, UnKind kind, double exponent) {
  auto out = unary_forward(a, kind, exponent);
  if (autograd_enabled() && a->requires_grad()) {
    auto ac = a->contiguous();
    auto node = std::make_shared<UnaryBackward>(kind, ac, out, exponent);
    node->inputs = {ac};
    node->input_names = {"x"};
    out->set_grad_fn(node);
    out->set_requires_grad(true);
    note_graph_node();
  }
  return out;
}

// ---------------------------------------------------------------------------
// Matrix multiplication
// ---------------------------------------------------------------------------
template <typename T>
void matmul_raw(const T* A, const T* B, T* C, std::int64_t M, std::int64_t K, std::int64_t N) {
  parallel_for(M, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t i = begin; i < end; ++i) {
      T* crow = C + i * N;
      std::fill(crow, crow + N, T(0));
      const T* arow = A + i * K;
      for (std::int64_t k = 0; k < K; ++k) {
        const T aval = arow[k];
        if (aval == T(0)) continue;
        const T* brow = B + k * N;
        for (std::int64_t j = 0; j < N; ++j) crow[j] += aval * brow[j];
      }
    }
  }, 16);
}

TensorPtr matmul_forward(const TensorPtr& a, const TensorPtr& b) {
  if (a->ndim() != 2 || b->ndim() != 2) {
    throw std::invalid_argument("cortex: matmul expects 2-D tensors, got " + shape_str(a->shape()) +
                                " and " + shape_str(b->shape()));
  }
  const std::int64_t M = a->size(0), K = a->size(1), N = b->size(1);
  if (b->size(0) != K) {
    throw std::invalid_argument("cortex: matmul inner dimensions differ: " + shape_str(a->shape()) +
                                " x " + shape_str(b->shape()));
  }
  auto out = Tensor::empty({M, N}, a->dtype());
  for_each_dtype(a->dtype(), [&](auto tag) {
    using T = decltype(tag);
    matmul_raw<T>(a->typed_data<T>(), b->typed_data<T>(), out->typed_data<T>(), M, K, N);
  });
  return out;
}

class MatmulBackward final : public GradNode {
 public:
  TensorPtr a, b;
  MatmulBackward(TensorPtr av, TensorPtr bv) : a(std::move(av)), b(std::move(bv)) {}
  void backward(const TensorPtr& g) override {
    auto grad = g->contiguous();
    // dA = dC @ B^T, dB = A^T @ dC
    auto bt = b->transpose(0, 1)->contiguous();
    auto at = a->transpose(0, 1)->contiguous();
    inputs[0]->accumulate_grad(matmul_forward(grad, bt));
    inputs[1]->accumulate_grad(matmul_forward(at, grad));
  }
  const char* op_name() const override { return "MatmulBackward"; }
};

// ---------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------
TensorPtr sum_dim_forward(const TensorPtr& a, std::int64_t dim, bool keepdim) {
  auto c = a->contiguous();
  const auto nd = c->ndim();
  if (dim < 0) dim += nd;
  if (dim < 0 || dim >= nd) throw std::out_of_range("cortex: reduction dimension out of range");
  ShapeVec out_shape = c->shape();
  out_shape.erase(out_shape.begin() + dim);
  if (keepdim) out_shape.insert(out_shape.begin() + dim, 1);
  auto out = Tensor::zeros(out_shape, c->dtype());
  const std::int64_t outer = shape_numel(ShapeVec(c->shape().begin(), c->shape().begin() + dim));
  const std::int64_t dlen = c->size(dim);
  const std::int64_t inner =
      shape_numel(ShapeVec(c->shape().begin() + dim + 1, c->shape().end()));
  for_each_dtype(c->dtype(), [&](auto tag) {
    using T = decltype(tag);
    const T* s = c->typed_data<T>();
    T* d = out->typed_data<T>();
    for (std::int64_t o = 0; o < outer; ++o) {
      for (std::int64_t j = 0; j < inner; ++j) {
        T acc = T(0);
        const T* base = s + o * dlen * inner + j;
        for (std::int64_t k = 0; k < dlen; ++k) acc += base[k * inner];
        d[o * inner + j] = acc;
      }
    }
  });
  return out;
}

class SumDimBackward final : public GradNode {
 public:
  ShapeVec input_shape;
  std::int64_t dim;
  bool keepdim;
  double scale;
  SumDimBackward(ShapeVec shape, std::int64_t d, bool k, double s)
      : input_shape(std::move(shape)), dim(d), keepdim(k), scale(s) {}
  void backward(const TensorPtr& g) override {
    auto grad = g->contiguous();
    TensorPtr shaped = grad;
    if (!keepdim) shaped = grad->unsqueeze(dim);
    auto full = Tensor::empty(input_shape, grad->dtype());
    // Expand the reduced gradient across the reduced axis.
    const std::int64_t outer = shape_numel(ShapeVec(input_shape.begin(), input_shape.begin() + dim));
    const std::int64_t dlen = input_shape[static_cast<std::size_t>(dim)];
    const std::int64_t inner =
        shape_numel(ShapeVec(input_shape.begin() + dim + 1, input_shape.end()));
    for_each_dtype(grad->dtype(), [&](auto tag) {
      using T = decltype(tag);
      const T* s = shaped->typed_data<T>();
      T* d = full->typed_data<T>();
      for (std::int64_t o = 0; o < outer; ++o) {
        for (std::int64_t j = 0; j < inner; ++j) {
          const T v = static_cast<T>(static_cast<double>(s[o * inner + j]) * scale);
          T* base = d + o * dlen * inner + j;
          for (std::int64_t k = 0; k < dlen; ++k) base[k * inner] = v;
        }
      }
    });
    inputs[0]->accumulate_grad(full);
  }
  const char* op_name() const override { return "SumDimBackward"; }
};

TensorPtr make_sum_dim(const TensorPtr& a, std::int64_t dim, bool keepdim, double scale) {
  const auto nd = a->ndim();
  std::int64_t d = dim < 0 ? dim + nd : dim;
  (void)nd;
  auto out = sum_dim_forward(a, d, keepdim);
  if (scale != 1.0) {
    for_each_dtype(out->dtype(), [&](auto tag) {
      using T = decltype(tag);
      T* p = out->typed_data<T>();
      for (std::int64_t i = 0; i < out->numel(); ++i) {
        p[i] = static_cast<T>(static_cast<double>(p[i]) * scale);
      }
    });
  }
  if (autograd_enabled() && a->requires_grad()) {
    auto ac = a->contiguous();
    auto node = std::make_shared<SumDimBackward>(ac->shape(), d, keepdim, scale);
    node->inputs = {ac};
    node->input_names = {"x"};
    out->set_grad_fn(node);
    out->set_requires_grad(true);
    note_graph_node();
  }
  return out;
}

// ---------------------------------------------------------------------------
// Fused neural kernels
// ---------------------------------------------------------------------------
TensorPtr softmax_forward(const TensorPtr& a, std::int64_t dim, bool log_mode) {
  auto c = a->contiguous();
  const auto nd = c->ndim();
  if (dim < 0) dim += nd;
  auto out = Tensor::empty(c->shape(), c->dtype());
  const std::int64_t outer = shape_numel(ShapeVec(c->shape().begin(), c->shape().begin() + dim));
  const std::int64_t dlen = c->size(dim);
  const std::int64_t inner =
      shape_numel(ShapeVec(c->shape().begin() + dim + 1, c->shape().end()));
  for_each_dtype(c->dtype(), [&](auto tag) {
    using T = decltype(tag);
    const T* s = c->typed_data<T>();
    T* d = out->typed_data<T>();
    std::vector<double> buffer(static_cast<std::size_t>(dlen));
    for (std::int64_t o = 0; o < outer; ++o) {
      for (std::int64_t j = 0; j < inner; ++j) {
        double m = -std::numeric_limits<double>::infinity();
        for (std::int64_t k = 0; k < dlen; ++k) {
          m = std::max(m, static_cast<double>(s[o * dlen * inner + k * inner + j]));
        }
        double sum = 0.0;
        for (std::int64_t k = 0; k < dlen; ++k) {
          const double e = std::exp(static_cast<double>(s[o * dlen * inner + k * inner + j]) - m);
          buffer[static_cast<std::size_t>(k)] = e;
          sum += e;
        }
        for (std::int64_t k = 0; k < dlen; ++k) {
          const double p = buffer[static_cast<std::size_t>(k)] / sum;
          d[o * dlen * inner + k * inner + j] = static_cast<T>(log_mode ? std::log(p) : p);
        }
      }
    }
  });
  return out;
}

class SoftmaxBackward final : public GradNode {
 public:
  std::weak_ptr<Tensor> output_weak;
  std::int64_t dim;
  bool log_mode;
  SoftmaxBackward(TensorPtr out, std::int64_t d, bool lm)
      : output_weak(std::move(out)), dim(d), log_mode(lm) {}
  void backward(const TensorPtr& g) override {
    auto output = output_weak.lock();
    if (!output) return;
    auto grad = g->contiguous();
    auto out = output->contiguous();
    const auto nd = out->ndim();
    const std::int64_t outer = shape_numel(ShapeVec(out->shape().begin(), out->shape().begin() + dim));
    const std::int64_t dlen = out->size(dim);
    const std::int64_t inner = shape_numel(ShapeVec(out->shape().begin() + dim + 1, out->shape().end()));
    auto dx = Tensor::empty(out->shape(), out->dtype());
    for_each_dtype(out->dtype(), [&](auto tag) {
      using T = decltype(tag);
      const T* y = out->typed_data<T>();
      const T* gs = grad->typed_data<T>();
      T* d = dx->typed_data<T>();
      for (std::int64_t o = 0; o < outer; ++o) {
        for (std::int64_t j = 0; j < inner; ++j) {
          if (log_mode) {
            double sum = 0.0;
            for (std::int64_t k = 0; k < dlen; ++k) sum += static_cast<double>(gs[o * dlen * inner + k * inner + j]);
            for (std::int64_t k = 0; k < dlen; ++k) {
              const double yv = static_cast<double>(y[o * dlen * inner + k * inner + j]);
              d[o * dlen * inner + k * inner + j] =
                  static_cast<T>(gs[o * dlen * inner + k * inner + j] - std::exp(yv) * sum);
            }
          } else {
            double dot = 0.0;
            for (std::int64_t k = 0; k < dlen; ++k) {
              dot += static_cast<double>(gs[o * dlen * inner + k * inner + j]) *
                     static_cast<double>(y[o * dlen * inner + k * inner + j]);
            }
            for (std::int64_t k = 0; k < dlen; ++k) {
              const double yv = static_cast<double>(y[o * dlen * inner + k * inner + j]);
              d[o * dlen * inner + k * inner + j] =
                  static_cast<T>(yv * (static_cast<double>(gs[o * dlen * inner + k * inner + j]) -
                                       dot));
            }
          }
        }
      }
    });
    inputs[0]->accumulate_grad(dx);
  }
  const char* op_name() const override { return log_mode ? "LogSoftmaxBackward" : "SoftmaxBackward"; }
};

class LayerNormBackward final : public GradNode {
 public:
  TensorPtr x, weight, bias;
  double eps;
  LayerNormBackward(TensorPtr xv, TensorPtr w, TensorPtr b, double e)
      : x(std::move(xv)), weight(std::move(w)), bias(std::move(b)), eps(e) {}
  void backward(const TensorPtr& g) override {
    auto grad = g->contiguous();
    auto xc = x->contiguous();
    auto w = weight->contiguous();
    const std::int64_t rows = xc->numel() / xc->size(-1);
    const std::int64_t cols = xc->size(-1);
    auto dx = Tensor::empty(xc->shape(), xc->dtype());
    auto dw = Tensor::zeros(w->shape(), w->dtype());
    auto db = Tensor::zeros(w->shape(), w->dtype());
    for_each_dtype(xc->dtype(), [&](auto tag) {
      using T = decltype(tag);
      const T* xs = xc->typed_data<T>();
      const T* gs = grad->typed_data<T>();
      const T* ws = w->typed_data<T>();
      T* dxs = dx->typed_data<T>();
      T* dws = dw->typed_data<T>();
      T* dbs = db->typed_data<T>();
      for (std::int64_t r = 0; r < rows; ++r) {
        const T* xr = xs + r * cols;
        const T* gr = gs + r * cols;
        T* dr = dxs + r * cols;
        double mean = 0.0;
        for (std::int64_t c = 0; c < cols; ++c) mean += static_cast<double>(xr[c]);
        mean /= static_cast<double>(cols);
        double var = 0.0;
        for (std::int64_t c = 0; c < cols; ++c) {
          const double d = static_cast<double>(xr[c]) - mean;
          var += d * d;
        }
        var /= static_cast<double>(cols);
        const double inv = 1.0 / std::sqrt(var + eps);
        double sum_dy = 0.0, sum_dy_xhat = 0.0;
        for (std::int64_t c = 0; c < cols; ++c) {
          const double dy = static_cast<double>(gr[c]) * static_cast<double>(ws[c]);
          const double xhat = (static_cast<double>(xr[c]) - mean) * inv;
          sum_dy += dy;
          sum_dy_xhat += dy * xhat;
          dws[c] = static_cast<T>(static_cast<double>(dws[c]) + static_cast<double>(gr[c]) * xhat);
          dbs[c] = static_cast<T>(static_cast<double>(dbs[c]) + static_cast<double>(gr[c]));
        }
        for (std::int64_t c = 0; c < cols; ++c) {
          const double dy = static_cast<double>(gr[c]) * static_cast<double>(ws[c]);
          const double xhat = (static_cast<double>(xr[c]) - mean) * inv;
          dr[c] = static_cast<T>(inv / static_cast<double>(cols) *
                                 (static_cast<double>(cols) * dy - sum_dy - xhat * sum_dy_xhat));
        }
      }
    });
    inputs[0]->accumulate_grad(dx);
    if (inputs.size() > 1 && inputs[1]->requires_grad()) inputs[1]->accumulate_grad(dw);
    if (inputs.size() > 2 && inputs[2]->requires_grad()) inputs[2]->accumulate_grad(db);
  }
  const char* op_name() const override { return "LayerNormBackward"; }
};

class CrossEntropyBackward final : public GradNode {
 public:
  TensorPtr logits;
  std::vector<std::int64_t> targets;
  CrossEntropyBackward(TensorPtr l, std::vector<std::int64_t> t)
      : logits(std::move(l)), targets(std::move(t)) {}
  void backward(const TensorPtr& g) override {
    auto logits_c = logits->contiguous();
    const std::int64_t rows = logits_c->size(0);
    const std::int64_t cols = logits_c->size(1);
    auto probs = softmax_forward(logits_c, 1, false);
    auto dx = Tensor::empty(logits_c->shape(), logits_c->dtype());
    const double scale = g->item() / static_cast<double>(rows);
    for_each_dtype(logits_c->dtype(), [&](auto tag) {
      using T = decltype(tag);
      const T* p = probs->typed_data<T>();
      T* d = dx->typed_data<T>();
      for (std::int64_t r = 0; r < rows; ++r) {
        for (std::int64_t c = 0; c < cols; ++c) {
          const double onehot = (c == targets[static_cast<std::size_t>(r)]) ? 1.0 : 0.0;
          d[r * cols + c] = static_cast<T>((static_cast<double>(p[r * cols + c]) - onehot) * scale);
        }
      }
    });
    inputs[0]->accumulate_grad(dx);
  }
  const char* op_name() const override { return "CrossEntropyBackward"; }
};

class EmbeddingBackward final : public GradNode {
 public:
  std::vector<std::int64_t> indices;
  ShapeVec weight_shape;
  EmbeddingBackward(std::vector<std::int64_t> idx, ShapeVec shape)
      : indices(std::move(idx)), weight_shape(std::move(shape)) {}
  void backward(const TensorPtr& g) override {
    auto grad = g->contiguous();
    const std::int64_t rows = static_cast<std::int64_t>(indices.size());
    const std::int64_t cols = grad->size(1);
    auto dw = Tensor::zeros(weight_shape, grad->dtype());
    for_each_dtype(grad->dtype(), [&](auto tag) {
      using T = decltype(tag);
      const T* gs = grad->typed_data<T>();
      T* d = dw->typed_data<T>();
      for (std::int64_t r = 0; r < rows; ++r) {
        const std::int64_t row = indices[static_cast<std::size_t>(r)];
        for (std::int64_t c = 0; c < cols; ++c) d[row * cols + c] += gs[r * cols + c];
      }
    });
    inputs[0]->accumulate_grad(dw);
  }
  const char* op_name() const override { return "EmbeddingBackward"; }
};

}  // namespace

// ===========================================================================
// Public API
// ===========================================================================
TensorPtr add(const TensorPtr& a, const TensorPtr& b) { return make_binary(a, b, BinKind::Add, "add"); }
TensorPtr sub(const TensorPtr& a, const TensorPtr& b) { return make_binary(a, b, BinKind::Sub, "sub"); }
TensorPtr mul(const TensorPtr& a, const TensorPtr& b) { return make_binary(a, b, BinKind::Mul, "mul"); }
TensorPtr div(const TensorPtr& a, const TensorPtr& b) { return make_binary(a, b, BinKind::Div, "div"); }

TensorPtr add_scalar(const TensorPtr& a, double v) {
  auto s = Tensor::full(a->shape(), v, a->dtype());
  return make_binary(a, s, BinKind::Add, "add_scalar");
}

TensorPtr sub_scalar(const TensorPtr& a, double v) {
  auto s = Tensor::full(a->shape(), v, a->dtype());
  return make_binary(a, s, BinKind::Sub, "sub_scalar");
}

TensorPtr rsub_scalar(const TensorPtr& a, double v) {
  auto s = Tensor::full(a->shape(), v, a->dtype());
  return make_binary(s, a, BinKind::Sub, "rsub_scalar");
}

TensorPtr mul_scalar(const TensorPtr& a, double v) {
  return make_unary(a, UnKind::MulScalar, v);
}

TensorPtr pow_scalar(const TensorPtr& a, double exponent) { return make_unary(a, UnKind::Pow, exponent); }

TensorPtr neg(const TensorPtr& a) { return make_unary(a, UnKind::Neg, 0.0); }
TensorPtr exp(const TensorPtr& a) { return make_unary(a, UnKind::Exp, 0.0); }
TensorPtr log(const TensorPtr& a) { return make_unary(a, UnKind::Log, 0.0); }
TensorPtr sqrt(const TensorPtr& a) { return make_unary(a, UnKind::Sqrt, 0.0); }
TensorPtr relu(const TensorPtr& a) { return make_unary(a, UnKind::Relu, 0.0); }
TensorPtr gelu(const TensorPtr& a) { return make_unary(a, UnKind::Gelu, 0.0); }
TensorPtr sigmoid(const TensorPtr& a) { return make_unary(a, UnKind::Sigmoid, 0.0); }
TensorPtr tanh_op(const TensorPtr& a) { return make_unary(a, UnKind::Tanh, 0.0); }

TensorPtr matmul(const TensorPtr& a, const TensorPtr& b) {
  check_same_dtype(a, b, "matmul");
  auto ac = a->contiguous();
  auto bc = b->contiguous();
  auto out = matmul_forward(ac, bc);
  if (autograd_enabled() && (a->requires_grad() || b->requires_grad())) {
    auto node = std::make_shared<MatmulBackward>(ac, bc);
    node->inputs = {ac, bc};
    node->input_names = {"a", "b"};
    out->set_grad_fn(node);
    out->set_requires_grad(true);
    note_graph_node();
  }
  return out;
}

namespace {

// One kernel for every batch item: rows are flattened to batch*M so the worker
// pool is filled once instead of once per matrix.
template <typename T>
void batched_matmul_raw(const T* A, const T* B, T* C, std::int64_t batch, std::int64_t M,
                        std::int64_t K, std::int64_t N) {
  parallel_for(batch * M, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t r = begin; r < end; ++r) {
      const std::int64_t item = r / M;
      const std::int64_t row = r % M;
      T* crow = C + (item * M + row) * N;
      std::fill(crow, crow + N, T(0));
      const T* arow = A + (item * M + row) * K;
      const T* bmat = B + item * K * N;
      for (std::int64_t k = 0; k < K; ++k) {
        const T aval = arow[k];
        const T* brow = bmat + k * N;
        for (std::int64_t j = 0; j < N; ++j) crow[j] += aval * brow[j];
      }
    }
  }, 8);
}

TensorPtr batched_matmul_forward(const TensorPtr& a, const TensorPtr& b, std::int64_t batch,
                                std::int64_t M, std::int64_t K, std::int64_t N) {
  ShapeVec out_shape(a->shape());
  out_shape.back() = N;
  auto out = Tensor::empty(out_shape, a->dtype());
  for_each_dtype(a->dtype(), [&](auto tag) {
    using T = decltype(tag);
    batched_matmul_raw<T>(a->typed_data<T>(), b->typed_data<T>(), out->typed_data<T>(), batch, M, K,
                          N);
  });
  return out;
}

class BatchedMatmulBackward final : public GradNode {
 public:
  TensorPtr a, b;
  std::int64_t batch, M, K, N;
  BatchedMatmulBackward(TensorPtr av, TensorPtr bv, std::int64_t bs, std::int64_t m, std::int64_t k,
                        std::int64_t n)
      : a(std::move(av)), b(std::move(bv)), batch(bs), M(m), K(k), N(n) {}

  void backward(const TensorPtr& g) override {
    auto grad = g->contiguous();
    // dA = dC @ B^T and dB = A^T @ dC, per batch item, both dense.
    const auto nd = a->ndim();
    auto bt = b->transpose(static_cast<std::int64_t>(nd - 2), static_cast<std::int64_t>(nd - 1))->contiguous();
    auto at = a->transpose(static_cast<std::int64_t>(nd - 2), static_cast<std::int64_t>(nd - 1))->contiguous();
    auto da = batched_matmul_forward(grad, bt, batch, M, N, K);
    auto db = batched_matmul_forward(at, grad, batch, K, M, N);
    inputs[0]->accumulate_grad(da);
    inputs[1]->accumulate_grad(db);
  }
  const char* op_name() const override { return "BatchedMatmulBackward"; }
};

}  // namespace

TensorPtr batched_matmul(const TensorPtr& a, const TensorPtr& b) {
  check_same_dtype(a, b, "batched_matmul");
  if (a->ndim() < 3 || b->ndim() != a->ndim()) {
    throw std::invalid_argument("cortex: batched_matmul expects matching rank >= 3, got " +
                                shape_str(a->shape()) + " and " + shape_str(b->shape()));
  }
  const auto nd = a->ndim();
  ShapeVec batch_shape(a->shape().begin(), a->shape().end() - 2);
  for (std::int64_t i = 0; i + 2 < nd; ++i) {
    if (a->size(i) != b->size(i)) {
      throw std::invalid_argument("cortex: batched_matmul batch dims differ: " + shape_str(a->shape()) +
                                  " and " + shape_str(b->shape()));
    }
  }
  const std::int64_t M = a->size(nd - 2), K = a->size(nd - 1), N = b->size(nd - 1);
  if (b->size(nd - 2) != K) {
    throw std::invalid_argument("cortex: batched_matmul inner dimensions differ: " +
                                shape_str(a->shape()) + " x " + shape_str(b->shape()));
  }
  auto ac = a->contiguous();
  auto bc = b->contiguous();
  auto out = batched_matmul_forward(ac, bc, shape_numel(batch_shape), M, K, N);
  if (autograd_enabled() && (a->requires_grad() || b->requires_grad())) {
    auto node = std::make_shared<BatchedMatmulBackward>(ac, bc, shape_numel(batch_shape), M, K, N);
    node->inputs = {ac, bc};
    node->input_names = {"a", "b"};
    out->set_grad_fn(node);
    out->set_requires_grad(true);
    note_graph_node();
  }
  return out;
}

TensorPtr sum(const TensorPtr& a) {
  auto flat = a->reshape({a->numel()});
  return sum(flat, 0, false);
}

TensorPtr sum(const TensorPtr& a, std::int64_t dim, bool keepdim) {
  return make_sum_dim(a, dim, keepdim, 1.0);
}

TensorPtr mean(const TensorPtr& a) {
  return mul_scalar(sum(a), 1.0 / static_cast<double>(a->numel()));
}

TensorPtr mean(const TensorPtr& a, std::int64_t dim, bool keepdim) {
  const auto nd = a->ndim();
  const std::int64_t d = dim < 0 ? dim + nd : dim;
  return make_sum_dim(a, d, keepdim, 1.0 / static_cast<double>(a->size(d)));
}

TensorPtr variance(const TensorPtr& a, std::int64_t dim, bool keepdim) {
  auto mu = mean(a, dim, true);
  auto diff = sub(a, mu);
  return mean(mul(diff, diff), dim, keepdim);
}

double max_value(const TensorPtr& a) {
  auto c = a->contiguous();
  double best = -std::numeric_limits<double>::infinity();
  if (c->dtype() == DType::Float32) {
    const float* p = c->typed_data<float>();
    for (std::int64_t i = 0; i < c->numel(); ++i) best = std::max(best, static_cast<double>(p[i]));
  } else {
    const double* p = c->typed_data<double>();
    for (std::int64_t i = 0; i < c->numel(); ++i) best = std::max(best, p[i]);
  }
  return best;
}

TensorPtr softmax(const TensorPtr& a, std::int64_t dim) {
  const auto nd = a->ndim();
  std::int64_t d = dim < 0 ? dim + nd : dim;
  auto out = softmax_forward(a, d, false);
  if (autograd_enabled() && a->requires_grad()) {
    auto ac = a->contiguous();
    auto node = std::make_shared<SoftmaxBackward>(out, d, false);
    node->inputs = {ac};
    node->input_names = {"x"};
    out->set_grad_fn(node);
    out->set_requires_grad(true);
    note_graph_node();
  }
  return out;
}

TensorPtr log_softmax(const TensorPtr& a, std::int64_t dim) {
  const auto nd = a->ndim();
  std::int64_t d = dim < 0 ? dim + nd : dim;
  auto out = softmax_forward(a, d, true);
  if (autograd_enabled() && a->requires_grad()) {
    auto ac = a->contiguous();
    auto node = std::make_shared<SoftmaxBackward>(out, d, true);
    node->inputs = {ac};
    node->input_names = {"x"};
    out->set_grad_fn(node);
    out->set_requires_grad(true);
    note_graph_node();
  }
  return out;
}

TensorPtr layer_norm(const TensorPtr& x, const TensorPtr& weight, const TensorPtr& bias, double eps) {
  auto xc = x->contiguous();
  auto wc = weight->contiguous();
  auto bc = bias->contiguous();
  if (wc->numel() != xc->size(-1) || bc->numel() != xc->size(-1)) {
    throw std::invalid_argument("cortex: layer_norm parameter size must match the last dimension");
  }
  const std::int64_t cols = xc->size(-1);
  const std::int64_t rows = xc->numel() / cols;
  auto out = Tensor::empty(xc->shape(), xc->dtype());
  for_each_dtype(xc->dtype(), [&](auto tag) {
    using T = decltype(tag);
    const T* xs = xc->typed_data<T>();
    const T* ws = wc->typed_data<T>();
    const T* bs = bc->typed_data<T>();
    T* ys = out->typed_data<T>();
    for (std::int64_t r = 0; r < rows; ++r) {
      const T* xr = xs + r * cols;
      T* yr = ys + r * cols;
      double mean = 0.0;
      for (std::int64_t c = 0; c < cols; ++c) mean += static_cast<double>(xr[c]);
      mean /= static_cast<double>(cols);
      double var = 0.0;
      for (std::int64_t c = 0; c < cols; ++c) {
        const double d = static_cast<double>(xr[c]) - mean;
        var += d * d;
      }
      var /= static_cast<double>(cols);
      const double inv = 1.0 / std::sqrt(var + eps);
      for (std::int64_t c = 0; c < cols; ++c) {
        const double xhat = (static_cast<double>(xr[c]) - mean) * inv;
        yr[c] = static_cast<T>(xhat * static_cast<double>(ws[c]) + static_cast<double>(bs[c]));
      }
    }
  });
  if (autograd_enabled() && (x->requires_grad() || weight->requires_grad() || bias->requires_grad())) {
    auto node = std::make_shared<LayerNormBackward>(xc, wc, bc, eps);
    node->inputs = {xc, wc, bc};
    node->input_names = {"x", "weight", "bias"};
    out->set_grad_fn(node);
    out->set_requires_grad(true);
    note_graph_node();
  }
  return out;
}

TensorPtr cross_entropy(const TensorPtr& logits, const std::vector<std::int64_t>& targets) {
  if (logits->ndim() != 2) throw std::invalid_argument("cortex: cross_entropy expects [N, C] logits");
  const std::int64_t rows = logits->size(0);
  const std::int64_t cols = logits->size(1);
  if (static_cast<std::int64_t>(targets.size()) != rows) {
    throw std::invalid_argument("cortex: cross_entropy needs one target per row");
  }
  auto c = logits->contiguous();
  auto probs = softmax_forward(c, 1, false);
  double loss = 0.0;
  for_each_dtype(c->dtype(), [&](auto tag) {
    using T = decltype(tag);
    const T* p = probs->typed_data<T>();
    for (std::int64_t r = 0; r < rows; ++r) {
      const auto t = targets[static_cast<std::size_t>(r)];
      if (t < 0 || t >= cols) throw std::out_of_range("cortex: cross_entropy target out of range");
      const double prob = std::max(1e-30, static_cast<double>(p[r * cols + t]));
      loss += -std::log(prob);
    }
  });
  auto out = Tensor::full({}, loss / static_cast<double>(rows), c->dtype());
  if (autograd_enabled() && logits->requires_grad()) {
    auto node = std::make_shared<CrossEntropyBackward>(c, targets);
    node->inputs = {c};
    node->input_names = {"logits"};
    out->set_grad_fn(node);
    out->set_requires_grad(true);
    note_graph_node();
  }
  return out;
}

TensorPtr embedding(const TensorPtr& weight, const std::vector<std::int64_t>& indices) {
  auto w = weight->contiguous();
  if (w->ndim() != 2) throw std::invalid_argument("cortex: embedding weight must be [V, D]");
  const std::int64_t vocab = w->size(0);
  const std::int64_t dim = w->size(1);
  for (auto idx : indices) {
    if (idx < 0 || idx >= vocab) throw std::out_of_range("cortex: embedding index out of range");
  }
  auto out = Tensor::empty({static_cast<std::int64_t>(indices.size()), dim}, w->dtype());
  for_each_dtype(w->dtype(), [&](auto tag) {
    using T = decltype(tag);
    const T* ws = w->typed_data<T>();
    T* os = out->typed_data<T>();
    for (std::size_t r = 0; r < indices.size(); ++r) {
      std::memcpy(os + static_cast<std::int64_t>(r) * dim,
                  ws + indices[r] * dim, static_cast<std::size_t>(dim) * sizeof(T));
    }
  });
  if (autograd_enabled() && weight->requires_grad()) {
    auto node = std::make_shared<EmbeddingBackward>(indices, w->shape());
    node->inputs = {w};
    node->input_names = {"weight"};
    out->set_grad_fn(node);
    out->set_requires_grad(true);
    note_graph_node();
  }
  return out;
}

namespace {

class IndexSelectBackward final : public GradNode {
 public:
  std::vector<std::int64_t> indices;
  ShapeVec input_shape;
  IndexSelectBackward(std::vector<std::int64_t> idx, ShapeVec shape)
      : indices(std::move(idx)), input_shape(std::move(shape)) {}
  void backward(const TensorPtr& g) override {
    auto grad = g->contiguous();
    auto dx = Tensor::zeros(input_shape, grad->dtype());
    const std::int64_t rows = static_cast<std::int64_t>(indices.size());
    const std::int64_t cols = grad->numel() / rows;
    for_each_dtype(grad->dtype(), [&](auto tag) {
      using T = decltype(tag);
      const T* gs = grad->typed_data<T>();
      T* d = dx->typed_data<T>();
      for (std::int64_t r = 0; r < rows; ++r) {
        const std::int64_t row = indices[static_cast<std::size_t>(r)];
        for (std::int64_t c = 0; c < cols; ++c) d[row * cols + c] += gs[r * cols + c];
      }
    });
    inputs[0]->accumulate_grad(dx);
  }
  const char* op_name() const override { return "IndexSelectBackward"; }
};

}  // namespace

TensorPtr index_select(const TensorPtr& x, const std::vector<std::int64_t>& indices) {
  auto xc = x->contiguous();
  const std::int64_t limit = xc->size(0);
  for (auto idx : indices) {
    if (idx < 0 || idx >= limit) throw std::out_of_range("cortex: index_select index out of range");
  }
  ShapeVec shape = xc->shape();
  shape[0] = static_cast<std::int64_t>(indices.size());
  auto out = Tensor::empty(shape, xc->dtype());
  const std::int64_t cols = xc->numel() / limit;
  for_each_dtype(xc->dtype(), [&](auto tag) {
    using T = decltype(tag);
    const T* src = xc->typed_data<T>();
    T* dst = out->typed_data<T>();
    for (std::size_t r = 0; r < indices.size(); ++r) {
      std::memcpy(dst + static_cast<std::int64_t>(r) * cols, src + indices[r] * cols,
                  static_cast<std::size_t>(cols) * sizeof(T));
    }
  });
  if (autograd_enabled() && x->requires_grad()) {
    auto node = std::make_shared<IndexSelectBackward>(indices, xc->shape());
    node->inputs = {xc};
    node->input_names = {"x"};
    out->set_grad_fn(node);
    out->set_requires_grad(true);
    note_graph_node();
  }
  return out;
}

std::vector<int64_t> argmax_rows(const TensorPtr& a) {
  auto c = a->contiguous();
  if (c->ndim() < 2) throw std::invalid_argument("cortex: argmax_rows expects at least 2 dims");
  const std::int64_t rows = c->numel() / c->size(-1);
  const std::int64_t cols = c->size(-1);
  std::vector<std::int64_t> out(static_cast<std::size_t>(rows), 0);
  for_each_dtype(c->dtype(), [&](auto tag) {
    using T = decltype(tag);
    const T* p = c->typed_data<T>();
    for (std::int64_t r = 0; r < rows; ++r) {
      std::int64_t best = 0;
      for (std::int64_t j = 1; j < cols; ++j) {
        if (p[r * cols + j] > p[r * cols + best]) best = j;
      }
      out[static_cast<std::size_t>(r)] = best;
    }
  });
  return out;
}

std::vector<double> to_doubles(const TensorPtr& a) {
  auto c = a->contiguous();
  std::vector<double> out(static_cast<std::size_t>(c->numel()));
  if (c->dtype() == DType::Float32) {
    const float* p = c->typed_data<float>();
    for (std::int64_t i = 0; i < c->numel(); ++i) out[static_cast<std::size_t>(i)] = p[i];
  } else {
    const double* p = c->typed_data<double>();
    for (std::int64_t i = 0; i < c->numel(); ++i) out[static_cast<std::size_t>(i)] = p[i];
  }
  return out;
}

}  // namespace cortex
