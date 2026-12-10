add_library(cortex_core STATIC
  src/memory.cpp
  src/tensor.cpp
  src/engine.cpp
  src/ops.cpp
  src/conv.cpp
)

target_include_directories(cortex_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_include_directories(cortex_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

find_package(Threads REQUIRED)
target_link_libraries(cortex_core PUBLIC Threads::Threads)

if(MSVC)
  target_compile_options(cortex_core PRIVATE /W4)
else()
  target_compile_options(cortex_core PRIVATE -Wshadow)
  # Keep the runtime self-contained for the Python extension on Windows.
  if(MINGW)
  endif()
endif()

set_target_properties(cortex_core PROPERTIES OUTPUT_NAME cortex_core)

install(TARGETS cortex_core
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
  ARCHIVE DESTINATION lib
)
install(DIRECTORY include/cortex DESTINATION include)
