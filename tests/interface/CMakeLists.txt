# The tests of the library through its C and C++ interface. They are built with the library, and
# alone on one that is installed, on any system that it is for:
#
#     cmake -S tests/interface -B build -DCMAKE_PREFIX_PATH=<where it is installed>
cmake_minimum_required(VERSION 3.24)
project(symawe_casadi_interface_tests LANGUAGES C CXX)

get_filename_component(root ${CMAKE_CURRENT_SOURCE_DIR}/../.. ABSOLUTE)
if(NOT TARGET symawe_casadi)
  find_package(symawe_casadi REQUIRED)
  add_library(symawe_casadi ALIAS symawe_casadi::symawe_casadi)
  enable_testing()
endif()

set(v3 ${root}/tests/data/v3)
set(conditions ${CMAKE_CURRENT_BINARY_DIR}/v3_conditions.json)
execute_process(COMMAND gzip -dc ${v3}/v3_conditions.json.gz OUTPUT_FILE ${conditions}
  COMMAND_ERROR_IS_FATAL ANY)

function(add_interface_test name)
  add_executable(test_${name} test_${name}.cpp)
  target_link_libraries(test_${name} PRIVATE symawe_casadi)
  add_test(NAME ${name} COMMAND test_${name} ${ARGN})
  if(WIN32) # finds the library on this path
    set_tests_properties(${name} PROPERTIES ENVIRONMENT_MODIFICATION
      "PATH=path_list_prepend:$<TARGET_FILE_DIR:symawe_casadi>")
  endif()
endfunction()

add_interface_test(package ${v3} ${conditions} ${CMAKE_CURRENT_BINARY_DIR})

# a kite on the laws of the example, flown as a program of a user's own does
set(symawe_casadi_DIR ${root}/cmake)
add_subdirectory(${root}/examples/own_laws own_laws)
add_interface_test(own_laws ${v3} ${conditions})
target_link_libraries(test_own_laws PRIVATE own_laws)
