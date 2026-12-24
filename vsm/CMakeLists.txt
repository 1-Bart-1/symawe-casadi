cmake_minimum_required(VERSION 3.24)
project(vortex_step_method VERSION 1.0.0 LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(VSM_ARCH native CACHE STRING "Processor to compile for, as the compiler's -march takes it")

include(cmake/dependencies.cmake)
include(cmake/kernels.cmake)

add_library(vsm_core STATIC
  engine/compiled_network.cpp engine/elimination.cpp engine/network.cpp cpp/circulation.cpp
  cpp/instances.cpp cpp/loads.cpp cpp/panels.cpp cpp/sections.cpp cpp/vortex_wing.cpp)
target_include_directories(vsm_core PUBLIC engine cpp include)
target_compile_definitions(vsm_core PRIVATE VSM_VERSION="${vortex_step_method_VERSION}")
target_compile_features(vsm_core PUBLIC cxx_std_20 c_std_11)
target_compile_options(vsm_core PUBLIC -march=${VSM_ARCH} -fopenmp-simd)
target_link_libraries(vsm_core PUBLIC Eigen3::Eigen m)
add_compiled_kernels(vsm_core kernels/vortices.cpp)

# the library the Python and Julia packages load
add_library(vortex_step_method SHARED $<TARGET_OBJECTS:vsm_core>)
target_link_libraries(vortex_step_method PRIVATE Eigen3::Eigen m)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_options(vortex_step_method PRIVATE -static-libstdc++ -static-libgcc)
endif()

install(TARGETS vortex_step_method LIBRARY DESTINATION VSM COMPONENT python)
install(TARGETS vortex_step_method LIBRARY DESTINATION lib COMPONENT library)
install(FILES include/vortex_step_method.h DESTINATION include COMPONENT library)

option(VSM_TESTS "Build the tests" OFF)
if(VSM_TESTS)
  enable_testing()
  add_executable(test_derivatives tests/cpp/test_derivatives.cpp)
  target_link_libraries(test_derivatives PRIVATE vsm_core)
  add_test(NAME derivatives COMMAND test_derivatives)
endif()
