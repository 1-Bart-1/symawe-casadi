cmake_minimum_required(VERSION 3.24)
project(symawe_casadi VERSION 0.1.0 LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(SYMAWE_ARCH native CACHE STRING "Processor to compile for, as the compiler's -march takes it")

include(cmake/dependencies.cmake)
include(cmake/kernels.cmake)

add_library(symawe_core STATIC
  cpp/compiled_network.cpp cpp/document.cpp cpp/elimination.cpp cpp/factorization.cpp
  cpp/integrator.cpp cpp/model.cpp cpp/network.cpp cpp/read_structure.cpp cpp/sha256.cpp
  cpp/system.cpp cpp/vortex_wing.cpp cpp/wiring.cpp cpp/write_structure.cpp)
target_include_directories(symawe_core PUBLIC cpp)
target_compile_features(symawe_core PUBLIC cxx_std_20 c_std_11)
target_compile_options(symawe_core PUBLIC -march=${SYMAWE_ARCH} -fopenmp-simd)
target_link_libraries(symawe_core PUBLIC Eigen3::Eigen PRIVATE ryml::ryml m)
symawe_add_kernels(symawe_core
  kernels/lines.cpp kernels/wing.cpp kernels/bodies.cpp kernels/vortices.cpp)

add_library(symawe_casadi SHARED cpp/interface.cpp)
target_include_directories(symawe_casadi PUBLIC include)
target_link_libraries(symawe_casadi PRIVATE symawe_core)
target_link_options(symawe_casadi PRIVATE LINKER:--exclude-libs,ALL LINKER:--no-undefined)

install(TARGETS symawe_casadi LIBRARY DESTINATION symawe_casadi COMPONENT python)
install(TARGETS symawe_casadi LIBRARY DESTINATION lib COMPONENT library)
install(FILES include/symawe_casadi.h DESTINATION include COMPONENT library)

if(PROJECT_IS_TOP_LEVEL)
  option(SYMAWE_TESTS "Build the tests of the C++ library and the kernel example" OFF)
endif()
if(SYMAWE_TESTS)
  enable_testing()
  add_subdirectory(scripts/kernel_mwe)
  add_subdirectory(tests/cpp)
endif()
