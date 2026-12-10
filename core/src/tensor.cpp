#include "cortex/tensor.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

#include "internal.h"

namespace cortex {
namespace {

bool autograd_flag = true;
std::int64_t g_graph_nodes = 0;

// Zero-copy view. Its backward pass must undo the *address* mapping, not just
// reshape: a transposed view hands gradients to different elements than a
// flattened one. Each view element maps to a storage offset; that offset is
// inverted through the parent's strides to find the parent's dense slot.
class ViewBackward final : public GradNode {
 public:
  ShapeVec view_shape, view_strides, base_shape, base_strides;
  std::int64_t view_offset{0}, base_offset{0};
  DType dtype{DType::Float32};
  // Copies (contiguous, clone) keep logical order, so gradients map 1:1.
  bool identity{false};

  void backward(const TensorPtr& grad) override {
    if (inputs.empty()) return;
    auto dense = grad->contiguous();
    if (identity) {
      inputs[0]->accumulate_grad(dense);
      return;
    }
    auto out = Tensor::zeros(base_shape, dtype);
    const std::size_t nd = view_shape.size();
    const std::int64_t n = shape_numel(view_shape);
    std::vector<std::int64_t> idx(nd, 0);
    std::int64_t off = view_offset - base_offset;
    const auto base_dense_strides = compute_strides(base_shape);
    for_each_dtype(dtype, [&](auto tag) {
      using T = decltype(tag);
      const T* src = dense->typed_data<T>();
      T* dst = out->typed_data<T>();
      std::int64_t current = off;
      std::fill(idx.begin(), idx.end(), 0);
      for (std::int64_t i = 0; i < n; ++i) {
        std::int64_t slot = 0;
        std::int64_t remainder = current;
        for (std::int64_t d = static_cast<std::int64_t>(base_shape.size()) - 1; d >= 0; --d) {
          const auto u = static_cast<std::size_t>(d);
          const std::int64_t stride = base_strides[u];
          const std::int64_t coord = stride == 0 ? 0 : (remainder / stride) % base_shape[u];
          if (stride != 0) remainder -= coord * stride;
          slot += coord * base_dense_strides[u];
        }
        dst[slot] += src[i];
        for (std::int64_t d = static_cast<std::int64_t>(nd) - 1; d >= 0; --d) {
          const auto u = static_cast<std::size_t>(d);
          idx[u] += 1;
          current += view_strides[u];
          if (idx[u] < view_shape[u]) break;
          current -= view_strides[u] * view_shape[u];
          idx[u] = 0;
        }
      }
    });
    inputs[0]->accumulate_grad(out);
  }
  const char* op_name() const override { return "view"; }
};

TensorPtr make_view(const TensorPtr& base, const ShapeVec& shape, const ShapeVec& strides,
                    std::int64_t offset) {
  auto out = std::make_shared<Tensor>(shape, strides, offset, base->storage(), false);
  out->set_base(base);
  if (autograd_flag && base->requires_grad()) {
    auto node = std::make_shared<ViewBackward>();
    node->inputs = {base};
    node->view_shape = shape;
    node->view_strides = strides;
    node->view_offset = offset;
    node->base_shape = base->shape();
    node->base_strides = base->strides();
    node->base_offset = base->storage_offset();
    node->dtype = base->dtype();
    out->set_grad_fn(node);
    out->set_requires_grad(true);
    ++g_graph_nodes;
  }
  return out;
}

}  // namespace

ShapeVec compute_strides(const ShapeVec& shape) {
  ShapeVec strides(shape.size(), 1);
  for (std::int64_t i = static_cast<std::int64_t>(shape.size()) - 2; i >= 0; --i) {
    strides[static_cast<std::size_t>(i)] =
        strides[static_cast<std::size_t>(i + 1)] * shape[static_cast<std::size_t>(i + 1)];
  }
  return strides;
}

std::int64_t shape_numel(const ShapeVec& shape) {
  std::int64_t n = 1;
  for (auto d : shape) n *= d;
  return n;
}

std::string shape_str(const ShapeVec& shape) {
  std::ostringstream os;
  os << "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i) os << ", ";
    os << shape[i];
  }
  os << "]";
  return os.str();
}

ShapeVec broadcast_shapes(const ShapeVec& a, const ShapeVec& b) {
  const std::size_t nd = std::max(a.size(), b.size());
  ShapeVec out(nd, 1);
  for (std::size_t i = 0; i < nd; ++i) {
    const std::int64_t da = i < nd - a.size() ? 1 : a[i - (nd - a.size())];
    const std::int64_t db = i < nd - b.size() ? 1 : b[i - (nd - b.size())];
    if (da != db && da != 1 && db != 1) {
      throw std::invalid_argument("cortex: shapes " + shape_str(a) + " and " + shape_str(b) +
                                  " cannot broadcast");
    }
    out[i] = std::max(da, db);
  }
  return out;
}

void set_autograd_enabled(bool enabled) { autograd_flag = enabled; }
bool autograd_enabled() { return autograd_flag; }
std::int64_t graph_node_count() { return g_graph_nodes; }
void note_graph_node() { ++g_graph_nodes; }

Tensor::Tensor(const ShapeVec& shape, DType dtype, bool requires_grad)
    : shape_(shape), dtype_(dtype), requires_grad_(requires_grad) {
  for (auto d : shape) {
    if (d < 0) throw std::invalid_argument("cortex: negative dimension in shape");
  }
  numel_ = shape_numel(shape);
  strides_ = compute_strides(shape);
  storage_ = std::make_shared<Storage>(static_cast<std::size_t>(numel_) * dtype_size(dtype), dtype);
  recompute_contiguous();
}

Tensor::Tensor(const ShapeVec& shape, const ShapeVec& strides, std::int64_t offset,
               const StoragePtr& storage, bool requires_grad)
    : shape_(shape),
      strides_(strides),
      offset_(offset),
      dtype_(storage->dtype()),
      storage_(storage),
      requires_grad_(requires_grad) {
  numel_ = shape_numel(shape);
  const auto limit = static_cast<std::int64_t>(storage->nbytes() / dtype_size(dtype_));
  if (numel_ > 0) {
    std::int64_t max_index = offset_;
    for (std::size_t i = 0; i < shape.size(); ++i) {
      if (shape[i] > 0) max_index += strides[i] * (shape[i] - 1);
    }
    if (max_index >= limit) throw std::out_of_range("cortex: view exceeds storage");
  }
  recompute_contiguous();
}

Tensor::~Tensor() = default;

void Tensor::recompute_contiguous() {
  std::int64_t expected = 1;
  contiguous_ = true;
  for (std::int64_t i = ndim() - 1; i >= 0; --i) {
    const auto d = shape_[static_cast<std::size_t>(i)];
    if (d != 1) {
      if (strides_[static_cast<std::size_t>(i)] != expected) contiguous_ = false;
      expected *= d;
    }
  }
}

TensorPtr Tensor::empty(const ShapeVec& shape, DType dtype, bool requires_grad) {
  return std::make_shared<Tensor>(shape, dtype, requires_grad);
}

TensorPtr Tensor::zeros(const ShapeVec& shape, DType dtype, bool requires_grad) {
  return Tensor::empty(shape, dtype, requires_grad);  // Storage zero-fills on allocation
}

TensorPtr Tensor::ones(const ShapeVec& shape, DType dtype, bool requires_grad) {
  auto t = Tensor::empty(shape, dtype, requires_grad);
  if (dtype == DType::Float32) {
    std::fill(t->typed_data<float>(), t->typed_data<float>() + t->numel(), 1.0f);
  } else {
    std::fill(t->typed_data<double>(), t->typed_data<double>() + t->numel(), 1.0);
  }
  return t;
}

TensorPtr Tensor::full(const ShapeVec& shape, double value, DType dtype, bool requires_grad) {
  auto t = Tensor::empty(shape, dtype, requires_grad);
  if (dtype == DType::Float32) {
    std::fill(t->typed_data<float>(), t->typed_data<float>() + t->numel(), static_cast<float>(value));
  } else {
    std::fill(t->typed_data<double>(), t->typed_data<double>() + t->numel(), value);
  }
  return t;
}

TensorPtr Tensor::from_buffer(const ShapeVec& shape, DType dtype, const void* data,
                              bool requires_grad) {
  auto t = Tensor::empty(shape, dtype, requires_grad);
  std::memcpy(t->raw_data(), data, static_cast<std::size_t>(t->numel()) * dtype_size(dtype));
  return t;
}

TensorPtr Tensor::arange(std::int64_t n, DType dtype) {
  auto t = Tensor::empty({n}, dtype);
  if (dtype == DType::Float32) {
    for (std::int64_t i = 0; i < n; ++i) t->typed_data<float>()[i] = static_cast<float>(i);
  } else {
    for (std::int64_t i = 0; i < n; ++i) t->typed_data<double>()[i] = static_cast<double>(i);
  }
  return t;
}

std::int64_t Tensor::size(std::int64_t dim) const {
  const auto nd = ndim();
  if (dim < 0) dim += nd;
  if (dim < 0 || dim >= nd) throw std::out_of_range("cortex: dimension out of range");
  return shape_[static_cast<std::size_t>(dim)];
}

void* Tensor::raw_data() noexcept {
  return static_cast<char*>(storage_->data()) + offset_ * static_cast<std::int64_t>(dtype_size(dtype_));
}

const void* Tensor::raw_data() const noexcept {
  return static_cast<const char*>(storage_->data()) + offset_ * static_cast<std::int64_t>(dtype_size(dtype_));
}

void Tensor::zero_grad() { grad_.reset(); }

void Tensor::accumulate_grad(const TensorPtr& contribution) {
  if (!contribution) return;
  auto dense = contribution->contiguous();
  if (!grad_) {
    grad_ = dense->clone();
    grad_->set_requires_grad(false);
    return;
  }
  if (grad_->shape() != dense->shape()) {
    throw std::runtime_error("cortex: gradient shape mismatch " + shape_str(grad_->shape()) + " vs " +
                             shape_str(dense->shape()));
  }
  const std::int64_t n = grad_->numel();
  if (dtype_ == DType::Float32) {
    float* dst = grad_->typed_data<float>();
    const float* src = dense->typed_data<float>();
    for (std::int64_t i = 0; i < n; ++i) dst[i] += src[i];
  } else {
    double* dst = grad_->typed_data<double>();
    const double* src = dense->typed_data<double>();
    for (std::int64_t i = 0; i < n; ++i) dst[i] += src[i];
  }
}

namespace {

// Logical index -> element offset, honouring strides. Writes through views
// land in the shared storage, which is what in-place updates need.
std::vector<std::int64_t> logical_offsets(const Tensor& t) {
  const auto& shape = t.shape();
  const auto& strides = t.strides();
  const std::int64_t n = t.numel();
  const std::int64_t nd = static_cast<std::int64_t>(shape.size());
  std::vector<std::int64_t> out(static_cast<std::size_t>(n), 0);
  std::int64_t off = 0;
  std::vector<std::int64_t> idx(static_cast<std::size_t>(nd), 0);
  for (std::int64_t i = 0; i < n; ++i) {
    out[static_cast<std::size_t>(i)] = off;
    for (std::int64_t d = nd - 1; d >= 0; --d) {
      const auto u = static_cast<std::size_t>(d);
      idx[u] += 1;
      off += strides[u];
      if (idx[u] < shape[u]) break;
      off -= strides[u] * shape[u];
      idx[u] = 0;
    }
  }
  return out;
}

}  // namespace

void Tensor::copy_from(const TensorPtr& src) {
  if (src->shape() != shape_) throw std::invalid_argument("cortex: copy_from shape mismatch");
  auto dense = src->contiguous();
  if (dense->dtype() != dtype_) dense = dense->to(dtype_);
  const auto offsets = logical_offsets(*this);
  const char* s = static_cast<const char*>(dense->raw_data());
  const std::size_t esize = dtype_size(dtype_);
  char* base = static_cast<char*>(raw_data());
  for (std::int64_t i = 0; i < numel_; ++i) {
    std::memcpy(base + offsets[static_cast<std::size_t>(i)] * static_cast<std::int64_t>(esize),
                s + static_cast<std::int64_t>(i) * static_cast<std::int64_t>(esize), esize);
  }
}

void Tensor::fill_(double value) {
  const auto offsets = logical_offsets(*this);
  if (dtype_ == DType::Float32) {
    float* base = typed_data<float>();
    for (std::int64_t i = 0; i < numel_; ++i) base[offsets[static_cast<std::size_t>(i)]] = static_cast<float>(value);
  } else {
    double* base = typed_data<double>();
    for (std::int64_t i = 0; i < numel_; ++i) base[offsets[static_cast<std::size_t>(i)]] = value;
  }
}

void Tensor::mul_(double factor) {
  const auto offsets = logical_offsets(*this);
  if (dtype_ == DType::Float32) {
    float* base = typed_data<float>();
    for (std::int64_t i = 0; i < numel_; ++i) {
      float& slot = base[offsets[static_cast<std::size_t>(i)]];
      slot = static_cast<float>(slot * factor);
    }
  } else {
    double* base = typed_data<double>();
    for (std::int64_t i = 0; i < numel_; ++i) base[offsets[static_cast<std::size_t>(i)]] *= factor;
  }
}

void Tensor::add_scaled_(const TensorPtr& other, double scale) {
  if (other->shape() != shape_) throw std::invalid_argument("cortex: add_scaled_ shape mismatch");
  auto dense = other->contiguous();
  if (dense->dtype() != dtype_) dense = dense->to(dtype_);
  const auto offsets = logical_offsets(*this);
  if (dtype_ == DType::Float32) {
    float* base = typed_data<float>();
    const float* src = dense->typed_data<float>();
    for (std::int64_t i = 0; i < numel_; ++i) {
      float& slot = base[offsets[static_cast<std::size_t>(i)]];
      slot = static_cast<float>(slot + scale * static_cast<double>(src[i]));
    }
  } else {
    double* base = typed_data<double>();
    const double* src = dense->typed_data<double>();
    for (std::int64_t i = 0; i < numel_; ++i) base[offsets[static_cast<std::size_t>(i)]] += scale * src[i];
  }
}

void Tensor::backward() {
  auto seed = Tensor::ones(shape_, dtype_);
  seed->set_requires_grad(false);
  backward(seed);
}

void Tensor::backward(const TensorPtr& seed) {
  if (seed->shape() != shape_) {
    throw std::invalid_argument("cortex: backward seed shape must match tensor shape");
  }
  accumulate_grad(seed);

  // Iterative post-order traversal, then reverse it for reverse-mode AD.
  std::vector<Tensor*> order;
  std::unordered_set<Tensor*> visited;
  struct Frame {
    Tensor* tensor;
    std::size_t next;
  };
  std::vector<Frame> stack;
  stack.push_back({this, 0});
  visited.insert(this);
  while (!stack.empty()) {
    Frame& frame = stack.back();
    auto* node = frame.tensor->grad_fn();
    if (node != nullptr && frame.next < node->inputs.size()) {
      Tensor* in = node->inputs[frame.next++].get();
      if (in->requires_grad() && visited.insert(in).second) stack.push_back({in, 0});
    } else {
      order.push_back(frame.tensor);
      stack.pop_back();
    }
  }

  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    Tensor* t = *it;
    auto* node = t->grad_fn();
    if (node != nullptr && t->has_grad()) node->backward(t->grad());
  }
}

TensorPtr Tensor::contiguous() const {
  if (contiguous_) return std::const_pointer_cast<Tensor>(shared_from_this());
  auto out = Tensor::empty(shape_, dtype_);
  // A view is not laid out linearly, so gather through its strides.
  const auto offsets = logical_offsets(*this);
  if (dtype_ == DType::Float32) {
    const float* src = typed_data<float>();
    float* dst = out->typed_data<float>();
    for (std::int64_t i = 0; i < numel_; ++i) dst[i] = src[offsets[static_cast<std::size_t>(i)]];
  } else {
    const double* src = typed_data<double>();
    double* dst = out->typed_data<double>();
    for (std::int64_t i = 0; i < numel_; ++i) dst[i] = src[offsets[static_cast<std::size_t>(i)]];
  }
  if (autograd_flag && requires_grad_) {
    auto node = std::make_shared<ViewBackward>();
    auto self = std::const_pointer_cast<Tensor>(shared_from_this());
    node->inputs = {self};
    node->view_shape = shape_;
    node->view_strides = strides_;
    node->view_offset = offset_;
    node->base_shape = shape_;
    node->base_strides = strides_;
    node->base_offset = offset_;
    node->dtype = dtype_;
    node->identity = true;
    out->set_grad_fn(node);
    out->set_requires_grad(true);
    note_graph_node();
  }
  return out;
}

TensorPtr Tensor::clone() const {
  auto dense = contiguous();
  auto out = Tensor::empty(shape_, dtype_);
  std::memcpy(out->raw_data(), dense->raw_data(), nbytes());
  if (autograd_flag && requires_grad_) {
    auto node = std::make_shared<ViewBackward>();
    node->inputs = {std::const_pointer_cast<Tensor>(shared_from_this())};
    node->view_shape = shape_;
    node->view_strides = strides_;
    node->view_offset = offset_;
    node->base_shape = shape_;
    node->base_strides = strides_;
    node->base_offset = offset_;
    node->dtype = dtype_;
    node->identity = true;
    out->set_grad_fn(node);
    out->set_requires_grad(true);
    note_graph_node();
  }
  return out;
}

TensorPtr Tensor::detach() const {
  auto out = std::make_shared<Tensor>(shape_, strides_, offset_, storage_, false);
  out->set_base(std::const_pointer_cast<Tensor>(shared_from_this()));
  return out;
}

TensorPtr Tensor::with_requires_grad(bool flag) const {
  auto self = std::const_pointer_cast<Tensor>(shape().empty() ? shared_from_this() : shared_from_this());
  self->set_requires_grad(flag);
  return self;
}

TensorPtr Tensor::reshape(const ShapeVec& new_shape) const {
  ShapeVec shape = new_shape;
  std::int64_t infer = -1;
  std::int64_t known = 1;
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] == -1) {
      if (infer >= 0) throw std::invalid_argument("cortex: only one dimension may be -1");
      infer = static_cast<std::int64_t>(i);
    } else {
      known *= shape[i];
    }
  }
  if (infer >= 0) {
    if (known == 0 || numel_ % known != 0) throw std::invalid_argument("cortex: cannot infer reshape");
    shape[static_cast<std::size_t>(infer)] = numel_ / known;
  }
  if (shape_numel(shape) != numel_) {
    throw std::invalid_argument("cortex: reshape from " + shape_str(this->shape()) + " to " +
                                shape_str(new_shape) + " changes element count");
  }
  if (!contiguous_) return contiguous()->reshape(shape);
  return make_view(std::const_pointer_cast<Tensor>(shared_from_this()), shape, compute_strides(shape),
                   offset_);
}

TensorPtr Tensor::flatten() const { return reshape({numel_}); }

TensorPtr Tensor::squeeze(std::int64_t dim) const {
  const auto nd = ndim();
  if (dim < 0) dim += nd;
  if (dim < 0 || dim >= nd) throw std::out_of_range("cortex: squeeze dimension out of range");
  if (shape_[static_cast<std::size_t>(dim)] != 1) return std::const_pointer_cast<Tensor>(shared_from_this());
  ShapeVec shape = shape_;
  ShapeVec strides = strides_;
  shape.erase(shape.begin() + dim);
  strides.erase(strides.begin() + dim);
  return make_view(std::const_pointer_cast<Tensor>(shared_from_this()), shape, strides, offset_);
}

TensorPtr Tensor::unsqueeze(std::int64_t dim) const {
  const auto nd = ndim();
  if (dim < 0) dim += nd + 1;
  if (dim < 0 || dim > nd) throw std::out_of_range("cortex: unsqueeze dimension out of range");
  ShapeVec shape = shape_;
  ShapeVec strides = strides_;
  const std::int64_t stride = dim < nd ? strides_[static_cast<std::size_t>(dim)] *
                                            shape_[static_cast<std::size_t>(dim)]
                                      : 1;
  shape.insert(shape.begin() + dim, 1);
  strides.insert(strides.begin() + dim, stride);
  return make_view(std::const_pointer_cast<Tensor>(shared_from_this()), shape, strides, offset_);
}

TensorPtr Tensor::transpose(std::int64_t dim0, std::int64_t dim1) const {
  const auto nd = ndim();
  if (dim0 < 0) dim0 += nd;
  if (dim1 < 0) dim1 += nd;
  if (dim0 < 0 || dim0 >= nd || dim1 < 0 || dim1 >= nd) {
    throw std::out_of_range("cortex: transpose dimension out of range");
  }
  ShapeVec shape = shape_;
  ShapeVec strides = strides_;
  std::swap(shape[static_cast<std::size_t>(dim0)], shape[static_cast<std::size_t>(dim1)]);
  std::swap(strides[static_cast<std::size_t>(dim0)], strides[static_cast<std::size_t>(dim1)]);
  return make_view(std::const_pointer_cast<Tensor>(shared_from_this()), shape, strides, offset_);
}

TensorPtr Tensor::permute(const ShapeVec& order) const {
  if (order.size() != shape_.size()) throw std::invalid_argument("cortex: permute rank mismatch");
  ShapeVec shape(order.size()), strides(order.size());
  for (std::size_t i = 0; i < order.size(); ++i) {
    auto d = order[i];
    if (d < 0) d += ndim();
    if (d < 0 || d >= ndim()) throw std::out_of_range("cortex: permute dimension out of range");
    shape[i] = shape_[static_cast<std::size_t>(d)];
    strides[i] = strides_[static_cast<std::size_t>(d)];
  }
  return make_view(std::const_pointer_cast<Tensor>(shared_from_this()), shape, strides, offset_);
}

TensorPtr Tensor::narrow(std::int64_t dim, std::int64_t start, std::int64_t length) const {
  const auto nd = ndim();
  if (dim < 0) dim += nd;
  if (dim < 0 || dim >= nd) throw std::out_of_range("cortex: narrow dimension out of range");
  if (start < 0 || length < 0 || start + length > shape_[static_cast<std::size_t>(dim)]) {
    throw std::out_of_range("cortex: narrow range outside tensor");
  }
  ShapeVec shape = shape_;
  shape[static_cast<std::size_t>(dim)] = length;
  return make_view(std::const_pointer_cast<Tensor>(shared_from_this()), shape, strides_,
                   offset_ + start * strides_[static_cast<std::size_t>(dim)]);
}

TensorPtr Tensor::slice_rows(std::int64_t start, std::int64_t stop) const {
  if (start < 0 || stop < start || stop > shape_[0]) throw std::out_of_range("cortex: bad row slice");
  return narrow(0, start, stop - start);
}

TensorPtr Tensor::to(DType dtype) const {
  if (dtype == dtype_) return std::const_pointer_cast<Tensor>(shared_from_this());
  auto src = contiguous();
  auto out = Tensor::empty(shape_, dtype);
  const std::int64_t n = numel_;
  if (dtype == DType::Float32) {
    const double* s = src->typed_data<double>();
    float* d = out->typed_data<float>();
    for (std::int64_t i = 0; i < n; ++i) d[i] = static_cast<float>(s[i]);
  } else {
    const float* s = src->typed_data<float>();
    double* d = out->typed_data<double>();
    for (std::int64_t i = 0; i < n; ++i) d[i] = static_cast<double>(s[i]);
  }
  if (autograd_flag && requires_grad_) {
    struct CastBackward final : GradNode {
      DType target;
      explicit CastBackward(DType t) : target(t) {}
      void backward(const TensorPtr& grad) override {
        inputs[0]->accumulate_grad(grad->contiguous()->to(target));
      }
      const char* op_name() const override { return "cast"; }
    };
    auto node = std::make_shared<CastBackward>(dtype_);
    node->inputs = {std::const_pointer_cast<Tensor>(shared_from_this())};
    out->set_grad_fn(node);
    out->set_requires_grad(true);
    note_graph_node();
  }
  return out;
}

double Tensor::item() const {
  if (numel_ != 1) throw std::runtime_error("cortex: item() needs exactly one element");
  auto c = contiguous();
  return dtype_ == DType::Float32 ? static_cast<double>(c->typed_data<float>()[0])
                                  : c->typed_data<double>()[0];
}

std::vector<float> Tensor::to_float_vector() const {
  auto c = dtype_ == DType::Float32 ? contiguous() : to(DType::Float32)->contiguous();
  const float* p = c->typed_data<float>();
  return std::vector<float>(p, p + c->numel());
}

std::vector<double> Tensor::to_double_vector() const {
  auto c = dtype_ == DType::Float64 ? contiguous() : to(DType::Float64)->contiguous();
  const double* p = c->typed_data<double>();
  return std::vector<double>(p, p + c->numel());
}

std::string Tensor::repr() const { return describe(); }

std::string Tensor::describe() const {
  std::ostringstream os;
  os << "Tensor(shape=" << shape_str(shape_) << ", dtype=" << dtype_name(dtype_);
  if (requires_grad_) os << ", requires_grad=true";
  if (grad_fn_) os << ", grad_fn=" << grad_fn_->op_name();
  return os.str();
}

}  // namespace cortex
