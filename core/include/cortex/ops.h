// CORTEX — differentiable operations.
//
// Every function here builds a Tensor and, when autograd is enabled and an
// input needs a gradient, attaches the matching GradNode.
#pragma once

#include <cstdint>
#include <vector>

#include "cortex/tensor.h"

namespace cortex {

// element-wise
TensorPtr add(const TensorPtr& a, const TensorPtr& b);
TensorPtr sub(const TensorPtr& a, const TensorPtr& b);
TensorPtr mul(const TensorPtr& a, const TensorPtr& b);
TensorPtr div(const TensorPtr& a, const TensorPtr& b);
TensorPtr add_scalar(const TensorPtr& a, double v);
TensorPtr sub_scalar(const TensorPtr& a, double v);
TensorPtr rsub_scalar(const TensorPtr& a, double v);  // v - a
TensorPtr mul_scalar(const TensorPtr& a, double v);
TensorPtr pow_scalar(const TensorPtr& a, double exponent);

// element-wise unary
TensorPtr neg(const TensorPtr& a);
TensorPtr exp(const TensorPtr& a);
TensorPtr log(const TensorPtr& a);
TensorPtr sqrt(const TensorPtr& a);

// activations
TensorPtr relu(const TensorPtr& a);
TensorPtr gelu(const TensorPtr& a);
TensorPtr sigmoid(const TensorPtr& a);
TensorPtr tanh_op(const TensorPtr& a);

// linear algebra
TensorPtr matmul(const TensorPtr& a, const TensorPtr& b);
// a: [..., M, K], b: [..., K, N]; leading dimensions must match exactly.
TensorPtr batched_matmul(const TensorPtr& a, const TensorPtr& b);

// reductions
TensorPtr sum(const TensorPtr& a);
TensorPtr sum(const TensorPtr& a, std::int64_t dim, bool keepdim = false);
TensorPtr mean(const TensorPtr& a);
TensorPtr mean(const TensorPtr& a, std::int64_t dim, bool keepdim = false);
TensorPtr variance(const TensorPtr& a, std::int64_t dim, bool keepdim = false);
double max_value(const TensorPtr& a);

// neural building blocks
TensorPtr softmax(const TensorPtr& a, std::int64_t dim = -1);
TensorPtr log_softmax(const TensorPtr& a, std::int64_t dim = -1);
TensorPtr layer_norm(const TensorPtr& x, const TensorPtr& weight,
                     const TensorPtr& bias, double eps = 1e-5);
TensorPtr cross_entropy(const TensorPtr& logits, const std::vector<std::int64_t>& targets);
TensorPtr embedding(const TensorPtr& weight, const std::vector<std::int64_t>& indices);
TensorPtr index_select(const TensorPtr& x, const std::vector<std::int64_t>& indices);
TensorPtr conv2d(const TensorPtr& x, const TensorPtr& weight,
                 const TensorPtr* bias, std::int64_t stride, std::int64_t padding);

// No-grad helpers used for reporting and Studio telemetry.
std::vector<int64_t> argmax_rows(const TensorPtr& a);  // [N, C] -> N indices
std::vector<double> to_doubles(const TensorPtr& a);

}  // namespace cortex
