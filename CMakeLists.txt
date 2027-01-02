cmake_minimum_required(VERSION 3.24)
project(symawe_casadi LANGUAGES C CXX)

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

# install_package(<component> <folder>)
#
# Install what `find_package(symawe_casadi)` gives a library of laws of one's own, into a folder.
function(install_package component folder)
  install(FILES cmake/symawe_casadiConfig.cmake vsm/cmake/dependencies.cmake
    vsm/cmake/kernels.cmake DESTINATION ${folder}/cmake COMPONENT ${component})
  install(FILES vsm/engine/generate.cpp vsm/engine/kernel.cpp vsm/engine/kernel.hpp
    vsm/engine/compiled_kernel.h DESTINATION ${folder}/engine COMPONENT ${component})
  install(FILES kernels/components.hpp DESTINATION ${folder}/kernels COMPONENT ${component})
endfunction()
install_package(python symawe_casadi)
install(FILES include/symawe_casadi.h include/symawe_casadi.hpp
  DESTINATION symawe_casadi/include COMPONENT python)

set(SYMAWE_CASADI_LIBRARY "" CACHE FILEPATH "The library compiled before, to package as it is")
if(SYMAWE_CASADI_LIBRARY)
  add_custom_target(symawe_casadi)
  install(FILES ${SYMAWE_CASADI_LIBRARY} DESTINATION symawe_casadi COMPONENT python)
  install(DIRECTORY vsm/data/neuralfoil DESTINATION symawe_casadi COMPONENT python)
  return()
endif()

include(cmake/dependencies.cmake)
add_subdirectory(vsm)

# the library carries the definitions of its documents
foreach(definition structure_schema structure_columns settings_schema)
  set(file ${CMAKE_CURRENT_SOURCE_DIR}/schema/${definition}.yml)
  file(READ ${file} ${definition})
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${file})
endforeach()
configure_file(cpp/definitions.cpp.in definitions.cpp @ONLY)

add_library(symawe_core STATIC ${CMAKE_CURRENT_BINARY_DIR}/definitions.cpp
  cpp/bdf.cpp cpp/convert_settings.cpp cpp/document.cpp cpp/equilibrium.cpp cpp/euler.cpp
  cpp/factorization.cpp cpp/history.cpp cpp/integrator.cpp cpp/laws.cpp cpp/live_sections.cpp
  cpp/mesh.cpp cpp/model.cpp cpp/panels.cpp cpp/place_tethers.cpp cpp/properties.cpp
  cpp/read_settings.cpp cpp/read_structure.cpp cpp/run.cpp cpp/schema.cpp cpp/sha256.cpp
  cpp/system.cpp cpp/transforms.cpp cpp/tube_laws.cpp cpp/wiring.cpp cpp/write_structure.cpp)
target_include_directories(symawe_core PUBLIC cpp)
find_package(Threads REQUIRED) # a model may solve its aerodynamics on a thread of its own
target_link_libraries(symawe_core PUBLIC vsm_core Threads::Threads PRIVATE ryml::ryml)
add_compiled_kernels(symawe_core kernels/lines.cpp kernels/fabric.cpp kernels/wing.cpp kernels/bodies.cpp)

add_library(symawe_casadi SHARED cpp/interface.cpp)
add_library(symawe_casadi::symawe_casadi ALIAS symawe_casadi)
target_include_directories(symawe_casadi PUBLIC include)
target_compile_features(symawe_casadi INTERFACE cxx_std_20)
target_link_libraries(symawe_casadi PRIVATE symawe_core)
self_contained(symawe_casadi symawe_)

install(TARGETS symawe_casadi LIBRARY DESTINATION symawe_casadi COMPONENT python
  RUNTIME DESTINATION symawe_casadi COMPONENT python)
install(TARGETS symawe_casadi LIBRARY DESTINATION lib COMPONENT library
  RUNTIME DESTINATION bin COMPONENT library)
install(DIRECTORY vsm/data/neuralfoil DESTINATION symawe_casadi COMPONENT python)
install(DIRECTORY vsm/data/neuralfoil DESTINATION share/symawe_casadi COMPONENT library)
install(FILES include/symawe_casadi.h include/symawe_casadi.hpp DESTINATION include
  COMPONENT library)
install_package(library share/symawe_casadi)

if(PROJECT_IS_TOP_LEVEL)
  option(SYMAWE_TESTS "Build the tests of the C++ library and the kernel example" OFF)
endif()
if(SYMAWE_TESTS)
  enable_testing()
  add_subdirectory(scripts/kernel_mwe)
  add_subdirectory(tests/cpp)
  add_subdirectory(tests/interface)
endif()
