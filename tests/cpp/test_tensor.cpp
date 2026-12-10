#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "cortex/ops.h"
#include "cortex/tensor.h"
#include "test_helpers.h"

using namespace cortex;

TEST(Tensor, ShapeAndStrides) {
  auto t = Tensor::zeros({2, 3, 4});
  EXPECT_EQ(t->ndim(), 3);
  EXPECT_EQ(t->numel(), 24);
  EXPECT_EQ(t->strides(), (ShapeVec{12, 4, 1}));
  EXPECT_TRUE(t->is_contiguous());
  EXPECT_EQ(t->dtype(), DType::Float32);
}

TEST(Tensor, FromBufferCopiesValues) {
  const float data[6] = {1, 2, 3, 4, 5, 6};
  auto t = Tensor::from_buffer({2, 3}, DType::Float32, data);
  ASSERT_EQ(t->numel(), 6);
  EXPECT_FLOAT_EQ(t->typed_data<float>()[5], 6.0f);
  EXPECT_NE(t->raw_data(), static_cast<const void*>(data));
}

TEST(Tensor, TransposeIsAZeroCopyView) {
  auto t = Tensor::arange(6);
  t = t->reshape({2, 3});
  auto view = t->transpose(0, 1);
  EXPECT_EQ(view->shape(), (ShapeVec{3, 2}));
  EXPECT_EQ(view->strides(), (ShapeVec{1, 3}));
  EXPECT_TRUE(view->is_view());
  EXPECT_FALSE(view->is_contiguous());
  EXPECT_EQ(view->storage(), t->storage());
  auto dense = view->contiguous();
  EXPECT_TRUE(dense->is_contiguous());
  EXPECT_FLOAT_EQ(dense->typed_data<float>()[0], 0.0f);
  EXPECT_FLOAT_EQ(dense->typed_data<float>()[1], 3.0f);
  EXPECT_FLOAT_EQ(dense->typed_data<float>()[4], 2.0f);
}

TEST(Tensor, SliceRespectsStorageOffset) {
  auto t = Tensor::arange(12);
  t = t->reshape({3, 4});
  auto rows = t->slice_rows(1, 3);
  EXPECT_EQ(rows->shape(), (ShapeVec{2, 4}));
  EXPECT_EQ(rows->storage_offset(), 4);
  auto dense = rows->contiguous();
  EXPECT_FLOAT_EQ(dense->typed_data<float>()[0], 4.0f);
  EXPECT_FLOAT_EQ(dense->typed_data<float>()[3], 7.0f);
}

TEST(Tensor, ReshapeValidatesElementCount) {
  auto t = Tensor::zeros({2, 3});
  EXPECT_THROW(t->reshape({4, 2}), std::invalid_argument);
  EXPECT_EQ(t->reshape({-1})->shape(), (ShapeVec{6}));
}

TEST(Tensor, BroadcastingShapes) {
  EXPECT_EQ(broadcast_shapes({2, 3}, {3}), (ShapeVec{2, 3}));
  EXPECT_EQ(broadcast_shapes({2, 1}, {1, 4}), (ShapeVec{2, 4}));
  EXPECT_THROW(broadcast_shapes({2, 3}, {4}), std::invalid_argument);
}

TEST(Tensor, ElementwiseBroadcastMatchesValues) {
  auto a = Tensor::from_buffer({2, 3}, DType::Float32, floats({0, 1, 2, 3, 4, 5}).data());
  auto b = Tensor::from_buffer({3}, DType::Float32, floats({10, 20, 30}).data());
  auto c = add(a, b);
  ASSERT_EQ(c->shape(), (ShapeVec{2, 3}));
  auto values = c->to_float_vector();
  EXPECT_FLOAT_EQ(values[0], 10.0f);
  EXPECT_FLOAT_EQ(values[1], 21.0f);
  EXPECT_FLOAT_EQ(values[5], 35.0f);
}

TEST(Tensor, MatmulMatchesHandComputation) {
  auto a = Tensor::from_buffer({2, 2}, DType::Float32, floats({1, 2, 3, 4}).data());
  auto b = Tensor::from_buffer({2, 2}, DType::Float32, floats({5, 6, 7, 8}).data());
  auto c = matmul(a, b);
  auto v = c->to_float_vector();
  EXPECT_FLOAT_EQ(v[0], 19.0f);
  EXPECT_FLOAT_EQ(v[1], 22.0f);
  EXPECT_FLOAT_EQ(v[2], 43.0f);
  EXPECT_FLOAT_EQ(v[3], 50.0f);
}

TEST(Tensor, MemoryIsReleased) {
  const std::size_t before = memory_stats().allocated_bytes;
  {
    auto big = Tensor::zeros({128, 128});
    EXPECT_GE(memory_stats().allocated_bytes, before + 128 * 128 * 4);
  }
  EXPECT_LE(memory_stats().allocated_bytes, before + 64);
}
