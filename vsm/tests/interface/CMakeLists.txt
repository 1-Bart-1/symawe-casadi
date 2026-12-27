# The tests of the library through its C and C++ interface. They are built with the library, and
# alone on one that is installed, on any system that it is for:
#
#     cmake -S vsm/tests/interface -B build -DCMAKE_PREFIX_PATH=<where it is installed>
cmake_minimum_required(VERSION 3.24)
project(vortex_step_method_interface_tests LANGUAGES C CXX)

get_filename_component(vsm ${CMAKE_CURRENT_SOURCE_DIR}/../.. ABSOLUTE)
if(NOT TARGET vortex_step_method)
  find_package(vortex_step_method REQUIRED)
  add_library(vortex_step_method ALIAS vortex_step_method::vortex_step_method)
  set(VSM_KERNEL_SOURCES none) # of what the library is built with, Eigen alone
  include(${vsm}/cmake/dependencies.cmake)
  enable_testing()
endif()

# Run a program with the arguments after it, which finds the library on Windows' path.
function(add_program_test name program)
  add_test(NAME ${name} COMMAND ${program} ${ARGN})
  if(WIN32)
    set_tests_properties(${name} PROPERTIES ENVIRONMENT_MODIFICATION
      "PATH=path_list_prepend:$<TARGET_FILE_DIR:vortex_step_method>")
  endif()
endfunction()

function(add_interface_test name)
  add_executable(test_${name} ${ARGN})
  target_link_libraries(test_${name} PRIVATE vortex_step_method)
  add_program_test(${name} test_${name} ${${name}_arguments})
endfunction()

add_interface_test(headers test_headers.c)
foreach(name derivatives package polars sections wing wings_solved)
  add_interface_test(${name} test_${name}.cpp)
endforeach()
target_compile_definitions(test_package PRIVATE VSM_DATA="${vsm}/data")
# with matrices of Eigen and the arrays of numpy's files
foreach(name loops panels solved_wings verification vortices)
  add_interface_test(${name} test_${name}.cpp ${vsm}/cpp/airfoil/npz.cpp)
  target_include_directories(test_${name} PRIVATE ${vsm}/cpp)
  target_link_libraries(test_${name} PRIVATE Eigen3::Eigen)
  target_compile_definitions(test_${name} PRIVATE VSM_DATA="${vsm}/data" VSM_TESTS="${vsm}/tests")
endforeach()
set(airfoil_arguments ${vsm}/data/neuralfoil ${vsm}/reference)
add_interface_test(airfoil test_airfoil.cpp ${vsm}/cpp/airfoil/npz.cpp)
target_include_directories(test_airfoil PRIVATE ${vsm}/cpp)
target_link_libraries(test_airfoil PRIVATE Eigen3::Eigen)

# the example as a user builds it
if(NOT vortex_step_method_DIR)
  set(vortex_step_method_DIR ${vsm}/cmake)
endif()
add_subdirectory(${vsm}/examples/cpp example)
add_program_test(example wing)
