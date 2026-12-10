set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_C MODULE module.cpp)
target_link_libraries(_C PRIVATE cortex_core)

if(MINGW)
  # Ship a self-contained extension: no separate libstdc++/libgcc DLLs needed.
  target_link_options(_C PRIVATE -static-libgcc -static-libstdc++ -static)
endif()

set_target_properties(_C PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../python/cortex"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../python/cortex"
)
