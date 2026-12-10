cmake_minimum_required(VERSION 3.20)

project(CORTEX VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(CORTEX_BUILD_PYTHON "Build the pybind11 extension" ON)
option(CORTEX_BUILD_TESTS "Build the C++ test suite" ON)
option(CORTEX_BUILD_BENCH "Build the native benchmark driver" ON)

if(MSVC)
  add_compile_options(/O2 /W3 /permissive-)
else()
  add_compile_options(-O3 -Wall -Wextra -Wno-unused-parameter)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-march=native CORTEX_HAS_MARCH_NATIVE)
  if(CORTEX_HAS_MARCH_NATIVE)
    add_compile_options(-march=native)
  endif()
  check_cxx_compiler_flag(-ffast-math CORTEX_HAS_FAST_MATH)
  # No -ffast-math: gradient checks depend on IEEE semantics.
endif()

add_subdirectory(core)

if(CORTEX_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(CORTEX_BUILD_PYTHON)
  add_subdirectory(bindings)
endif()
