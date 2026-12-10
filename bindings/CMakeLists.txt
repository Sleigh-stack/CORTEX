set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_C MODULE module.cpp)
target_link_libraries(_C PRIVATE cortex_core)

if(MINGW)
  # Ship a self-contained extension: no separate libstdc++/libgcc DLLs needed.
  target_link_options(_C PRIVATE -static-libgcc -static-libstdc++ -static)
endif()

# The extension must land in python/cortex so it can be imported without an install
# step. Multi-config generators (Visual Studio) append a per-config subdirectory, so
# the directory is set for every configuration as well as the base property.
set(CORTEX_MODULE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../python/cortex")
set_target_properties(_C PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CORTEX_MODULE_DIR}"
  RUNTIME_OUTPUT_DIRECTORY "${CORTEX_MODULE_DIR}"
)
foreach(config "" _DEBUG _RELEASE _RELWITHDEBINFO _MINSIZEREL)
  set_target_properties(_C PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY${config} "${CORTEX_MODULE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY${config} "${CORTEX_MODULE_DIR}"
  )
endforeach()
