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
  set(VSM_KERNELS_ALONE OFF) # Eigen as well as what kernels are built with
  include(${root}/vsm/cmake/dependencies.cmake)
  include(${root}/cmake/dependencies.cmake)
endif()
include(FetchContent)
FetchContent_Declare(nlohmann_json
  URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
  URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
  SYSTEM EXCLUDE_FROM_ALL FIND_PACKAGE_ARGS 3.11)
FetchContent_MakeAvailable(nlohmann_json)

set(v3 ${root}/tests/data/v3)
set(unpacked ${CMAKE_CURRENT_BINARY_DIR})
foreach(file v3/v3_conditions v3/v3_flight agreement/v3_past_stall)
  get_filename_component(name ${file} NAME)
  execute_process(COMMAND gzip -dc ${root}/tests/data/${file}.json.gz
    OUTPUT_FILE ${unpacked}/${name}.json COMMAND_ERROR_IS_FATAL ANY)
endforeach()

# Run a program with the arguments after it, which finds the library on Windows' path.
function(add_program_test name program)
  add_test(NAME ${name} COMMAND ${program} ${ARGN})
  if(WIN32)
    set_tests_properties(${name} PROPERTIES ENVIRONMENT_MODIFICATION
      "PATH=path_list_prepend:$<TARGET_FILE_DIR:symawe_casadi>")
  endif()
endfunction()

function(add_interface_test name)
  add_executable(test_kite_${name} test_${name}.cpp)
  target_link_libraries(test_kite_${name} PRIVATE symawe_casadi)
  add_program_test(${name} test_kite_${name} ${ARGN})
endfunction()

add_interface_test(package ${v3} ${unpacked}/v3_conditions.json ${unpacked})

foreach(name aerodynamics crosswind flaps live_polars mechanics mesh outputs parameters pressure
    right_hand_side systems transforms tubes)
  add_interface_test(${name})
  target_link_libraries(test_kite_${name} PRIVATE Eigen3::Eigen ryml::ryml
    nlohmann_json::nlohmann_json)
  target_compile_definitions(test_kite_${name} PRIVATE ROOT="${root}" V3_FOLDER="${v3}"
    UNPACKED="${unpacked}")
endforeach()

# the examples as a user builds them, and a kite flown on the laws of one
if(NOT symawe_casadi_DIR)
  set(symawe_casadi_DIR ${root}/cmake)
endif()
add_subdirectory(${root}/examples/cpp example)
add_program_test(example fly_kite ${root}/examples/data/2plate_kite/system.yaml
  ${root}/vsm/data/neuralfoil)
add_subdirectory(${root}/examples/own_laws own_laws)
add_interface_test(own_laws ${v3} ${unpacked}/v3_conditions.json)
target_link_libraries(test_kite_own_laws PRIVATE own_laws)
