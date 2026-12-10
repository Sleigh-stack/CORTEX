#pragma once

#include <initializer_list>
#include <vector>

// MSVC rejects C99 compound literals such as (float[]){1, 2, 3}, so test data is
// materialised through these helpers instead. The pointer stays valid for the full
// expression, which is all from_buffer needs: it copies on construction.
inline std::vector<float> floats(std::initializer_list<float> values) {
  return std::vector<float>(values);
}

inline std::vector<double> doubles(std::initializer_list<double> values) {
  return std::vector<double>(values);
}
