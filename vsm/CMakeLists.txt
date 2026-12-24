cmake_minimum_required(VERSION 3.24)
project(vortex_step_method LANGUAGES C CXX)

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
  engine/compiled_network.cpp engine/elimination.cpp engine/network.cpp cpp/vortex_wing.cpp)
target_include_directories(vsm_core PUBLIC engine cpp)
target_compile_features(vsm_core PUBLIC cxx_std_20 c_std_11)
target_compile_options(vsm_core PUBLIC -march=${VSM_ARCH} -fopenmp-simd)
target_link_libraries(vsm_core PUBLIC Eigen3::Eigen m)
add_compiled_kernels(vsm_core kernels/vortices.cpp)
