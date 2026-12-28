cmake_minimum_required(VERSION 3.24)
project(vortex_step_method VERSION 6.3.1 LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(VSM_ARCH native CACHE STRING
  "Processor to compile for, as the compiler's -march takes it; empty for a target without one")
set(VSM_KERNEL_SOURCES "" CACHE PATH "Folder of kernel code generated before, for a cross build")

set(VORTEX_STEP_METHOD_LIBRARY "" CACHE FILEPATH "The library compiled before, to package as it is")
if(VORTEX_STEP_METHOD_LIBRARY)
  add_custom_target(vortex_step_method)
  install(FILES ${VORTEX_STEP_METHOD_LIBRARY} DESTINATION VSM COMPONENT vsm_python)
  install(DIRECTORY data/neuralfoil DESTINATION VSM COMPONENT vsm_python)
  return()
endif()

include(cmake/dependencies.cmake)
include(cmake/kernels.cmake)
include(cmake/library.cmake)

# the library carries the network of LeadingFoil
set(network_file ${CMAKE_CURRENT_SOURCE_DIR}/data/leadingfoil/network_large.npz)
file(READ ${network_file} leadingfoil_network HEX)
string(REGEX REPLACE "(..)" "0x\\1," leadingfoil_network "${leadingfoil_network}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${network_file})
configure_file(cpp/airfoil/leadingfoil_network.cpp.in leadingfoil_network.cpp @ONLY)

add_library(vsm_core STATIC ${CMAKE_CURRENT_BINARY_DIR}/leadingfoil_network.cpp
  engine/compiled_network.cpp engine/elimination.cpp engine/network.cpp cpp/circulation.cpp
  cpp/instances.cpp cpp/loads.cpp cpp/panels.cpp cpp/sections.cpp cpp/stability.cpp
  cpp/surface_mesh.cpp cpp/vortex_wing.cpp cpp/wing.cpp cpp/wings_solved.cpp
  cpp/airfoil/arrow.cpp cpp/airfoil/interface.cpp cpp/airfoil/kulfan.cpp cpp/airfoil/leadingfoil.cpp
  cpp/airfoil/live_polars.cpp cpp/airfoil/neuralfoil.cpp cpp/airfoil/npz.cpp
  cpp/airfoil/polar_files.cpp cpp/airfoil/section_aero.cpp cpp/airfoil/shrink_wrap.cpp
  cpp/airfoil/surface_pressure.cpp)
target_include_directories(vsm_core PUBLIC engine cpp include PRIVATE cpp/airfoil)
target_compile_definitions(vsm_core PRIVATE VSM_VERSION="${vortex_step_method_VERSION}")
target_compile_features(vsm_core PUBLIC cxx_std_20 c_std_11)
target_compile_options(vsm_core PUBLIC
  $<$<BOOL:${VSM_ARCH}>:-march=${VSM_ARCH}> -fopenmp-simd)
if(WIN32) # GCC there does not align the stack for what it moves as aligned
  target_compile_options(vsm_core PUBLIC -Wa,-muse-unaligned-vector-move)
endif()
target_link_libraries(vsm_core PUBLIC Eigen3::Eigen m)
# Eigen sums a product in blocks of these cache sizes [bytes], not of those of the core it is on
target_compile_definitions(vsm_core PUBLIC EIGEN_NO_CPUID EIGEN_DEFAULT_L1_CACHE_SIZE=32768
  EIGEN_DEFAULT_L2_CACHE_SIZE=262144 EIGEN_DEFAULT_L3_CACHE_SIZE=2097152)
add_compiled_kernels(vsm_core kernels/vortices.cpp)

# the library the C++, Python and Julia packages call
add_library(vortex_step_method SHARED $<TARGET_OBJECTS:vsm_core>)
add_library(vortex_step_method::vortex_step_method ALIAS vortex_step_method)
target_include_directories(vortex_step_method INTERFACE include)
target_compile_features(vortex_step_method INTERFACE cxx_std_20)
target_link_libraries(vortex_step_method PRIVATE Eigen3::Eigen m)
self_contained(vortex_step_method vsm_)

install(TARGETS vortex_step_method LIBRARY DESTINATION VSM COMPONENT vsm_python
  RUNTIME DESTINATION VSM COMPONENT vsm_python)
install(DIRECTORY data/neuralfoil DESTINATION VSM COMPONENT vsm_python)
install(TARGETS vortex_step_method LIBRARY DESTINATION lib COMPONENT vsm_library
  RUNTIME DESTINATION bin COMPONENT vsm_library)
install(DIRECTORY data/neuralfoil DESTINATION share/vortex_step_method COMPONENT vsm_library)
install(FILES cmake/vortex_step_methodConfig.cmake DESTINATION share/vortex_step_method/cmake
  COMPONENT vsm_library)
install(FILES include/vortex_step_method.h include/vortex_step_method.hpp include/vsm_airfoil.h
  DESTINATION include COMPONENT vsm_library)

option(VSM_TESTS "Build the tests" OFF)
if(VSM_TESTS)
  enable_testing()
  add_subdirectory(tests/interface)
  foreach(name far_kernels vortex_wing) # of what the library has inside
    add_executable(test_${name} tests/cpp/test_${name}.cpp)
    target_link_libraries(test_${name} PRIVATE vsm_core)
    add_test(NAME ${name} COMMAND test_${name})
  endforeach()
endif()
