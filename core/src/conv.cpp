// CORTEX — 2-D convolution with im2col-style loops and hand-written backward.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "cortex/ops.h"
#include "internal.h"

namespace cortex {
namespace {

struct ConvGeom {
  std::int64_t N, C, H, W, O, KH, KW, OH, OW, stride, pad;
};

ConvGeom conv_geom(const TensorPtr& x, const TensorPtr& w, std::int64_t stride, std::int64_t pad) {
  if (x->ndim() != 4) throw std::invalid_argument("cortex: conv2d input must be [N, C, H, W]");
  if (w->ndim() != 4) throw std::invalid_argument("cortex: conv2d weight must be [O, C, KH, KW]");
  ConvGeom g{};
  g.N = x->size(0);
  g.C = x->size(1);
  g.H = x->size(2);
  g.W = x->size(3);
  g.O = w->size(0);
  if (w->size(1) != g.C) throw std::invalid_argument("cortex: conv2d weight channels must match input");
  g.KH = w->size(2);
  g.KW = w->size(3);
  g.stride = stride;
  g.pad = pad;
  g.OH = (g.H + 2 * pad - g.KH) / stride + 1;
  g.OW = (g.W + 2 * pad - g.KW) / stride + 1;
  if (g.OH <= 0 || g.OW <= 0) throw std::invalid_argument("cortex: conv2d output is empty");
  return g;
}

template <typename T>
void conv_forward(const T* x, const T* w, const T* b, T* out, const ConvGeom& g) {
  const std::int64_t ksize = g.C * g.KH * g.KW;
  parallel_for(g.N * g.O, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t job = begin; job < end; ++job) {
      const std::int64_t n = job / g.O;
      const std::int64_t o = job % g.O;
      const T* wn = w + o * ksize;
      const T bias = b != nullptr ? b[o] : T(0);
      for (std::int64_t oh = 0; oh < g.OH; ++oh) {
        for (std::int64_t ow = 0; ow < g.OW; ++ow) {
          double acc = static_cast<double>(bias);
          for (std::int64_t c = 0; c < g.C; ++c) {
            const T* xc = x + ((n * g.C + c) * g.H) * g.W;
            const T* wc = wn + c * g.KH * g.KW;
            for (std::int64_t kh = 0; kh < g.KH; ++kh) {
              const std::int64_t ih = oh * g.stride - g.pad + kh;
              if (ih < 0 || ih >= g.H) continue;
              for (std::int64_t kw = 0; kw < g.KW; ++kw) {
                const std::int64_t iw = ow * g.stride - g.pad + kw;
                if (iw < 0 || iw >= g.W) continue;
                acc += static_cast<double>(xc[ih * g.W + iw]) * static_cast<double>(wc[kh * g.KW + kw]);
              }
            }
          }
          out[((n * g.O + o) * g.OH + oh) * g.OW + ow] = static_cast<T>(acc);
        }
      }
    }
  }, 4);
}

class Conv2dBackward final : public GradNode {
 public:
  TensorPtr x, weight, bias;
  ConvGeom g{};
  std::int64_t bias_offset{-1};

  Conv2dBackward(TensorPtr xv, TensorPtr wv, TensorPtr bv, ConvGeom geom)
      : x(std::move(xv)), weight(std::move(wv)), bias(std::move(bv)), g(geom) {}

  void backward(const TensorPtr& grad_out) override {
    auto gx = grad_out->contiguous();
    auto xc = x->contiguous();
    auto wc = weight->contiguous();
    auto dx = Tensor::zeros(xc->shape(), xc->dtype());
    auto dw = Tensor::zeros(wc->shape(), wc->dtype());
    auto db = Tensor::zeros({g.O}, wc->dtype());
    for_each_dtype(xc->dtype(), [&](auto tag) {
      using T = decltype(tag);
      const T* xs = xc->typed_data<T>();
      const T* ws = wc->typed_data<T>();
      const T* gs = gx->typed_data<T>();
      T* dxs = dx->typed_data<T>();
      T* dws = dw->typed_data<T>();
      T* dbs = db->typed_data<T>();
      const std::int64_t ksize = g.C * g.KH * g.KW;

      // dBias: sum over batch and spatial positions.
      parallel_for(g.O, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t o = begin; o < end; ++o) {
          double acc = 0.0;
          for (std::int64_t n = 0; n < g.N; ++n) {
            const T* gn = gs + ((n * g.O + o) * g.OH) * g.OW;
            for (std::int64_t i = 0; i < g.OH * g.OW; ++i) acc += static_cast<double>(gn[i]);
          }
          dbs[o] = static_cast<T>(acc);
        }
      }, 1);

      // dWeight: for each output channel, correlate with the padded input.
      parallel_for(g.O, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t o = begin; o < end; ++o) {
          double* acc = new double[static_cast<std::size_t>(ksize)]();
          for (std::int64_t n = 0; n < g.N; ++n) {
            const T* gn = gs + ((n * g.O + o) * g.OH) * g.OW;
            for (std::int64_t oh = 0; oh < g.OH; ++oh) {
              for (std::int64_t ow = 0; ow < g.OW; ++ow) {
                const double gv = static_cast<double>(gn[oh * g.OW + ow]);
                if (gv == 0.0) continue;
                for (std::int64_t c = 0; c < g.C; ++c) {
                  const T* xc = xs + ((n * g.C + c) * g.H) * g.W;
                  for (std::int64_t kh = 0; kh < g.KH; ++kh) {
                    const std::int64_t ih = oh * g.stride - g.pad + kh;
                    if (ih < 0 || ih >= g.H) continue;
                    for (std::int64_t kw = 0; kw < g.KW; ++kw) {
                      const std::int64_t iw = ow * g.stride - g.pad + kw;
                      if (iw < 0 || iw >= g.W) continue;
                      acc[(c * g.KH + kh) * g.KW + kw] +=
                          gv * static_cast<double>(xc[ih * g.W + iw]);
                    }
                  }
                }
              }
            }
          }
          for (std::int64_t k = 0; k < ksize; ++k) {
            dws[o * ksize + k] = static_cast<T>(acc[k]);
          }
          delete[] acc;
        }
      }, 1);

      // dInput: scatter each output gradient back through the filter.
      parallel_for(g.N, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t n = begin; n < end; ++n) {
          for (std::int64_t o = 0; o < g.O; ++o) {
            const T* gn = gs + ((n * g.O + o) * g.OH) * g.OW;
            const T* wo = ws + o * ksize;
            for (std::int64_t oh = 0; oh < g.OH; ++oh) {
              for (std::int64_t ow = 0; ow < g.OW; ++ow) {
                const double gv = static_cast<double>(gn[oh * g.OW + ow]);
                if (gv == 0.0) continue;
                for (std::int64_t c = 0; c < g.C; ++c) {
                  T* dxc = dxs + ((n * g.C + c) * g.H) * g.W;
                  for (std::int64_t kh = 0; kh < g.KH; ++kh) {
                    const std::int64_t ih = oh * g.stride - g.pad + kh;
                    if (ih < 0 || ih >= g.H) continue;
                    for (std::int64_t kw = 0; kw < g.KW; ++kw) {
                      const std::int64_t iw = ow * g.stride - g.pad + kw;
                      if (iw < 0 || iw >= g.W) continue;
                      dxc[ih * g.W + iw] = static_cast<T>(
                          static_cast<double>(dxc[ih * g.W + iw]) +
                          gv * static_cast<double>(wo[(c * g.KH + kh) * g.KW + kw]));
                    }
                  }
                }
              }
            }
          }
        }
      }, 1);
    });
    inputs[0]->accumulate_grad(dx);
    if (inputs.size() > 1 && inputs[1]->requires_grad()) inputs[1]->accumulate_grad(dw);
    if (inputs.size() > 2 && inputs[2]->requires_grad()) inputs[2]->accumulate_grad(db);
  }
  const char* op_name() const override { return "Conv2dBackward"; }
};

}  // namespace

TensorPtr conv2d(const TensorPtr& x, const TensorPtr& weight, const TensorPtr* bias,
                 std::int64_t stride, std::int64_t padding) {
  if (stride < 1) throw std::invalid_argument("cortex: conv2d stride must be >= 1");
  if (x->dtype() != weight->dtype()) throw std::invalid_argument("cortex: conv2d dtype mismatch");
  ConvGeom g = conv_geom(x, weight, stride, padding);
  auto xc = x->contiguous();
  auto wc = weight->contiguous();
  auto out = Tensor::empty({g.N, g.O, g.OH, g.OW}, xc->dtype());
  TensorPtr bc;
  if (bias != nullptr && *bias != nullptr) {
    bc = (*bias)->contiguous();
    if (bc->numel() != g.O) throw std::invalid_argument("cortex: conv2d bias size must equal out channels");
  }
  for_each_dtype(xc->dtype(), [&](auto tag) {
    using T = decltype(tag);
    conv_forward<T>(xc->typed_data<T>(), wc->typed_data<T>(),
                    bc ? bc->typed_data<T>() : nullptr, out->typed_data<T>(), g);
  });
  const bool bias_tracks = bias != nullptr && *bias != nullptr && (*bias)->requires_grad();
  if (autograd_enabled() && (xc->requires_grad() || wc->requires_grad() || bias_tracks)) {
    auto node = std::make_shared<Conv2dBackward>(xc, wc, bc, g);
    node->inputs = {xc, wc};
    node->input_names = {"input", "weight"};
    if (bc) {
      node->inputs.push_back(bc);
      node->input_names.push_back("bias");
    }
    out->set_grad_fn(node);
    out->set_requires_grad(true);
    note_graph_node();
  }
  return out;
}

}  // namespace cortex
