#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "cortex/ops.h"
#include "cortex/tensor.h"
#include "test_helpers.h"

using namespace cortex;

TEST(Ops, SoftmaxSumsToOne) {
  auto x = Tensor::from_buffer({2, 3}, DType::Float32, floats({1, 2, 3, 0, 0, 0}).data());
  auto y = softmax(x, 1)->to_float_vector();
  EXPECT_NEAR(y[0] + y[1] + y[2], 1.0f, 1e-6);
  EXPECT_NEAR(y[3] + y[4] + y[5], 1.0f, 1e-6);
  EXPECT_GT(y[2], y[0]);
}

TEST(Ops, LogSoftmaxIsStableForLargeInputs) {
  auto x = Tensor::from_buffer({1, 3}, DType::Float32, floats({1000.0f, 1001.0f, 1002.0f}).data());
  auto y = log_softmax(x, 1)->to_float_vector();
  for (float v : y) EXPECT_TRUE(std::isfinite(v));
  EXPECT_NEAR(std::exp(y[0]) + std::exp(y[1]) + std::exp(y[2]), 1.0, 1e-5);
}

TEST(Ops, CrossEntropyMatchesClosedForm) {
  auto logits = Tensor::from_buffer({2, 2}, DType::Float64, doubles({0.0, 0.0, 0.0, 0.0}).data());
  auto loss = cross_entropy(logits, {0, 0});
  EXPECT_NEAR(loss->item(), std::log(2.0), 1e-12);
}

TEST(Ops, EmbeddedRowsComeFromTheWeightTable) {
  auto weight = Tensor::from_buffer({3, 2}, DType::Float32, floats({0, 1, 2, 3, 4, 5}).data());
  auto out = embedding(weight, {2, 0})->to_float_vector();
  EXPECT_FLOAT_EQ(out[0], 4.0f);
  EXPECT_FLOAT_EQ(out[1], 5.0f);
  EXPECT_FLOAT_EQ(out[2], 0.0f);
  EXPECT_FLOAT_EQ(out[3], 1.0f);
}

TEST(Ops, IndexSelectGathersRows) {
  auto t = Tensor::arange(6);
  t = t->reshape({3, 2});
  auto picked = index_select(t, {2, 1, 2});
  ASSERT_EQ(picked->shape(), (ShapeVec{3, 2}));
  auto v = picked->to_float_vector();
  EXPECT_FLOAT_EQ(v[0], 4.0f);
  EXPECT_FLOAT_EQ(v[2], 2.0f);
}

TEST(Ops, ConvolutionMatchesHandComputation) {
  // 3x3 input of ones, 2x2 kernel of ones, no padding, stride 1 -> all outputs 4.
  auto input = Tensor::ones({1, 1, 3, 3});
  auto kernel = Tensor::ones({1, 1, 2, 2});
  auto out = conv2d(input, kernel, nullptr, 1, 0);
  ASSERT_EQ(out->shape(), (ShapeVec{1, 1, 2, 2}));
  for (float v : out->to_float_vector()) EXPECT_FLOAT_EQ(v, 4.0f);
}

TEST(Ops, ConvolutionWithStrideAndPadding) {
  auto input = Tensor::ones({1, 1, 4, 4});
  auto kernel = Tensor::ones({1, 1, 3, 3});
  auto out = conv2d(input, kernel, nullptr, 2, 1);
  ASSERT_EQ(out->shape(), (ShapeVec{1, 1, 2, 2}));
  auto values = out->to_float_vector();
  EXPECT_FLOAT_EQ(values[0], 4.0f);  // top-left sees only a 2x2 valid region
  EXPECT_FLOAT_EQ(values[3], 9.0f);
}

TEST(Ops, LayerNormNormalisesRows) {
  auto x = Tensor::from_buffer({2, 3}, DType::Float64, doubles({1, 2, 3, 2, 4, 6}).data());
  auto w = Tensor::ones({3}, DType::Float64);
  auto b = Tensor::zeros({3}, DType::Float64);
  auto y = layer_norm(x, w, b);
  auto values = y->to_double_vector();
  EXPECT_NEAR(values[0] + values[1] + values[2], 0.0, 1e-9);
  EXPECT_NEAR(values[3] + values[4] + values[5], 0.0, 1e-9);
}

TEST(Ops, ArgmaxRowsFindsLargestLogit) {
  auto logits = Tensor::from_buffer({2, 3}, DType::Float32, floats({0.1f, 0.9f, 0.2f, 5.0f, 1.0f, 2.0f}).data());
  auto best = argmax_rows(logits);
  ASSERT_EQ(best.size(), 2u);
  EXPECT_EQ(best[0], 1);
  EXPECT_EQ(best[1], 0);
}

TEST(Ops, ReductionsMatchReference) {
  auto x = Tensor::from_buffer({2, 3}, DType::Float64, doubles({1, 2, 3, 4, 5, 6}).data());
  EXPECT_DOUBLE_EQ(sum(x)->item(), 21.0);
  EXPECT_DOUBLE_EQ(mean(x)->item(), 3.5);
  auto col = sum(x, 0, false)->to_double_vector();
  EXPECT_DOUBLE_EQ(col[0], 5.0);
  EXPECT_DOUBLE_EQ(col[2], 9.0);
  EXPECT_DOUBLE_EQ(max_value(x), 6.0);
}
