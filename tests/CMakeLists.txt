include(FetchContent)

set(GTEST_VERSION 1.15.2)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v${GTEST_VERSION}.zip
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(cortex_tests
  cpp/test_tensor.cpp
  cpp/test_autograd.cpp
  cpp/test_ops.cpp
)
target_link_libraries(cortex_tests PRIVATE cortex_core GTest::gtest_main)
target_include_directories(cortex_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../core/src)

include(GoogleTest)
gtest_discover_tests(cortex_tests)
