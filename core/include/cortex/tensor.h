// CORTEX — the tensor: shape, strides, storage and autograd hooks.
//
// A Tensor never owns element data directly. It points into a Storage with an
// element offset plus row-major strides, which is what makes transpose and
// slicing zero-copy views.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "cortex/memory.h"

namespace cortex {

class Tensor;
class Node;
struct OpContext;

using TensorPtr = std::shared_ptr<Tensor>;
using ShapeVec = std::vector<std::int64_t>;

// How the autograd engine records provenance. The gradient node is a small
// polymorphic object that knows how to push an output gradient into its
// inputs. Nodes are kept alive by the tensors that reference them.
class GradNode {
 public:
  virtual ~GradNode() = default;
  virtual void backward(const TensorPtr& grad) = 0;
  virtual const char* op_name() const = 0;
  std::vector<TensorPtr> inputs;
  std::vector<std::string> input_names;
};

using GradNodePtr = std::shared_ptr<GradNode>;

class Tensor : public std::enable_shared_from_this<Tensor> {
 public:
  Tensor(const ShapeVec& shape, DType dtype, bool requires_grad = false);
  Tensor(const ShapeVec& shape, const ShapeVec& strides, std::int64_t offset,
         const StoragePtr& storage, bool requires_grad = false);
  ~Tensor();

  // ---- factories -------------------------------------------------------
  static TensorPtr empty(const ShapeVec& shape, DType dtype = DType::Float32,
                         bool requires_grad = false);
  static TensorPtr zeros(const ShapeVec& shape, DType dtype = DType::Float32,
                         bool requires_grad = false);
  static TensorPtr ones(const ShapeVec& shape, DType dtype = DType::Float32,
                        bool requires_grad = false);
  static TensorPtr full(const ShapeVec& shape, double value,
                        DType dtype = DType::Float32,
                        bool requires_grad = false);
  static TensorPtr from_buffer(const ShapeVec& shape, DType dtype,
                               const void* data, bool requires_grad = false);
  static TensorPtr arange(std::int64_t n, DType dtype = DType::Float32);

  // ---- metadata --------------------------------------------------------
  const ShapeVec& shape() const noexcept { return shape_; }
  const ShapeVec& strides() const noexcept { return strides_; }
  std::int64_t ndim() const noexcept { return static_cast<std::int64_t>(shape_.size()); }
  std::int64_t size(std::int64_t dim) const;
  std::int64_t numel() const noexcept { return numel_; }
  DType dtype() const noexcept { return dtype_; }
  std::size_t nbytes() const noexcept { return static_cast<std::size_t>(numel_) * dtype_size(dtype_); }
  std::int64_t storage_offset() const noexcept { return offset_; }
  bool is_contiguous() const noexcept { return contiguous_; }
  bool is_view() const noexcept { return view_of_ != nullptr; }
  const StoragePtr& storage() const noexcept { return storage_; }
  void* raw_data() noexcept;
  const void* raw_data() const noexcept;

  // ---- autograd state --------------------------------------------------
  bool requires_grad() const noexcept { return requires_grad_; }
  void set_requires_grad(bool value) noexcept { requires_grad_ = value; }
  bool has_grad() const noexcept { return static_cast<bool>(grad_); }
  const TensorPtr& grad() const noexcept { return grad_; }
  void set_grad(const TensorPtr& g) noexcept { grad_ = g; }
  void zero_grad();
  GradNode* grad_fn() const noexcept { return grad_fn_.get(); }
  void set_grad_fn(const GradNodePtr& fn) noexcept { grad_fn_ = fn; }
  bool is_leaf() const noexcept { return grad_fn_ == nullptr; }

  // ---- gradients -------------------------------------------------------
  void accumulate_grad(const TensorPtr& contribution);
  // In-place updates used by optimizers and state-dict loading.
  void copy_from(const TensorPtr& src);
  void fill_(double value);
  void mul_(double factor);
  void add_scaled_(const TensorPtr& other, double scale);
  void backward();
  void backward(const TensorPtr& seed);

  // ---- layout operations (mostly zero-copy) ----------------------------
  TensorPtr contiguous() const;
  TensorPtr clone() const;
  TensorPtr detach() const;
  TensorPtr reshape(const ShapeVec& new_shape) const;
  TensorPtr flatten() const;
  TensorPtr squeeze(std::int64_t dim) const;
  TensorPtr unsqueeze(std::int64_t dim) const;
  TensorPtr transpose(std::int64_t dim0, std::int64_t dim1) const;
  TensorPtr permute(const ShapeVec& order) const;
  TensorPtr narrow(std::int64_t dim, std::int64_t start, std::int64_t length) const;
  TensorPtr slice_rows(std::int64_t start, std::int64_t stop) const;  // dim 0
  TensorPtr to(DType dtype) const;
  TensorPtr with_requires_grad(bool flag) const;

  // ---- numeric helpers -------------------------------------------------
  double item() const;
  std::vector<float> to_float_vector() const;
  std::vector<double> to_double_vector() const;

  template <typename T>
  T* typed_data() {
    return static_cast<T*>(raw_data());
  }
  template <typename T>
  const T* typed_data() const {
    return static_cast<const T*>(raw_data());
  }

  std::string repr() const;
  std::string describe() const;

  // Internal: the storage the tensor logically derives from (views chain up).
  const TensorPtr& base() const noexcept { return view_of_; }
  void set_base(const TensorPtr& base) { view_of_ = base; }
  bool owns_storage() const noexcept { return view_of_ == nullptr; }

 private:
  void recompute_contiguous();
  std::shared_ptr<GradNode> grad_fn_;
  std::shared_ptr<Tensor> view_of_;

  ShapeVec shape_;
  ShapeVec strides_;
  std::int64_t offset_{0};
  std::int64_t numel_{0};
  DType dtype_{DType::Float32};
  StoragePtr storage_;
  bool requires_grad_{false};
  bool contiguous_{true};
  TensorPtr grad_;
};

// ---- shape utilities ---------------------------------------------------
ShapeVec compute_strides(const ShapeVec& shape);
ShapeVec broadcast_shapes(const ShapeVec& a, const ShapeVec& b);
std::int64_t shape_numel(const ShapeVec& shape);
std::string shape_str(const ShapeVec& shape);

// ---- global engine controls -------------------------------------------
void set_num_threads(int n);
int num_threads();
int hardware_threads();
void set_autograd_enabled(bool enabled);
bool autograd_enabled();
// Total number of graph nodes built since process start (used by Studio).
std::int64_t graph_node_count();

}  // namespace cortex
