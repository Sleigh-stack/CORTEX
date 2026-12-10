#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <vector>

#include "cortex/ops.h"
#include "cortex/tensor.h"

using namespace cortex;

namespace {

TensorPtr dconst(const std::vector<double>& values, const ShapeVec& shape) {
  return Tensor::from_buffer(shape, DType::Float64, values.data(), true);
}

// Central-difference check for a scalar-valued function of one tensor.
void expect_gradient(const std::function<TensorPtr()>& fn, const TensorPtr& input,
                     double eps = 1e-6, double tol = 1e-4) {
  input->zero_grad();
  auto out = fn();
  out->backward();
  ASSERT_TRUE(input->has_grad());
  const auto analytic = input->grad()->to_double_vector();
  const auto base = input->to_double_vector();
  std::vector<double> values = base;
  for (std::size_t i = 0; i < values.size(); ++i) {
    const double original = values[i];
    values[i] = original + eps;
    input->copy_from(Tensor::from_buffer(input->shape(), DType::Float64, values.data()));
    const double plus = fn()->item();
    values[i] = original - eps;
    input->copy_from(Tensor::from_buffer(input->shape(), DType::Float64, values.data()));
    const double minus = fn()->item();
    values[i] = original;
    input->copy_from(Tensor::from_buffer(input->shape(), DType::Float64, values.data()));
    const double numeric = (plus - minus) / (2 * eps);
    EXPECT_NEAR(analytic[i], numeric, tol) << "element " << i;
  }
}

}  // namespace

TEST(Autograd, AddAndMulGradients) {
  auto x = dconst({1.0, 2.0, 3.0, 4.0}, {2, 2});
  expect_gradient([&]() { return sum(mul(x, x)); }, x);
}

TEST(Autograd, MatmulGradient) {
  auto a = dconst({1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, {2, 3});
  auto b = dconst({0.5, -0.5, 0.25, 0.75, -0.25, 0.1}, {3, 2});
  expect_gradient([&]() { return sum(matmul(a, b)); }, a);
  expect_gradient([&]() { return sum(matmul(a, b)); }, b);
}

TEST(Autograd, TransposeViewGradient) {
  auto x = dconst({1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, {2, 3});
  expect_gradient([&]() { return sum(mul(x->transpose(0, 1), x->transpose(0, 1))); }, x);
}

TEST(Autograd, SliceGradientOnlyTouchesSelectedRegion) {
  auto x = dconst({1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, {2, 3});
  auto loss = sum(mul(x->narrow(1, 1, 2), x->narrow(1, 1, 2)));
  loss->backward();
  const auto g = x->grad()->to_double_vector();
  EXPECT_DOUBLE_EQ(g[0], 0.0);
  EXPECT_DOUBLE_EQ(g[1], 4.0);
  EXPECT_DOUBLE_EQ(g[2], 6.0);
  EXPECT_DOUBLE_EQ(g[3], 0.0);
  EXPECT_DOUBLE_EQ(g[4], 10.0);
  EXPECT_DOUBLE_EQ(g[5], 12.0);
}

TEST(Autograd, SoftmaxAndCrossEntropy) {
  auto logits = dconst({0.5, -0.2, 0.9, 0.1}, {2, 2});
  expect_gradient([&]() { return cross_entropy(logits, {1, 0}); }, logits);
}

TEST(Autograd, LayerNormAndGelu) {
  auto x = dconst({0.3, -0.4, 1.2, 0.9, -1.1, 0.2, 0.5, -0.7}, {2, 4});
  auto w = dconst({1.0, 1.0, 1.0, 1.0}, {4});
  auto b = dconst({0.0, 0.0, 0.0, 0.0}, {4});
  expect_gradient([&]() { return sum(mul(layer_norm(x, w, b), gelu(x))); }, x, 1e-6, 2e-3);
}

TEST(Autograd, GradientsAccumulateAndReset) {
  auto x = dconst({1.0, 2.0}, {2});
  sum(mul(x, x))->backward();
  const auto first = x->grad()->to_double_vector();
  sum(mul(x, x))->backward();
  const auto second = x->grad()->to_double_vector();
  EXPECT_NEAR(second[0], first[0] * 2.0, 1e-12);
  x->zero_grad();
  EXPECT_FALSE(x->has_grad());
}

TEST(Autograd, DetachBreaksTheGraph) {
  auto x = dconst({1.0, 2.0}, {2});
  auto y = x->detach();
  EXPECT_FALSE(y->requires_grad());
  EXPECT_EQ(y->grad_fn(), nullptr);
}

TEST(Autograd, GraphNodesAreRecorded) {
  const auto before = graph_node_count();
  auto x = dconst({1.0, 2.0}, {2});
  auto y = sum(mul(x, x));
  EXPECT_GT(graph_node_count(), before);
  EXPECT_STREQ(y->grad_fn()->op_name(), "SumDimBackward");
}
