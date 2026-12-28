set(kernels ${PROJECT_SOURCE_DIR}/kernels)
set(example ${PROJECT_SOURCE_DIR}/scripts/kernel_mwe)
add_executable(test_equations test_equations.cpp ${PROJECT_SOURCE_DIR}/vsm/engine/kernel.cpp
  ${kernels}/lines.cpp ${kernels}/wing.cpp ${kernels}/bodies.cpp ${example}/link.cpp)
target_include_directories(test_equations PRIVATE ${kernels} ${PROJECT_SOURCE_DIR}/vsm/engine
  ${example})
target_link_libraries(test_equations PRIVATE chain_kernels casadi::casadi)

set(v3 ${PROJECT_SOURCE_DIR}/tests/data/v3)
set(conditions ${CMAKE_CURRENT_BINARY_DIR}/v3_conditions.json)
execute_process(COMMAND gzip -dc ${v3}/v3_conditions.json.gz OUTPUT_FILE ${conditions}
  COMMAND_ERROR_IS_FATAL ANY)
add_test(NAME equations COMMAND test_equations ${v3} ${conditions}
                          ${PROJECT_SOURCE_DIR}/vsm/data/neuralfoil)

# the handover between a model's stepping and its solving thread, the model and its integrator
# compiled anew with ThreadSanitizer where the compiler has it
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_FLAGS -fsanitize=thread)
check_cxx_source_compiles("int main() { return 0; }" SYMAWE_HAS_THREAD_SANITIZER)
unset(CMAKE_REQUIRED_FLAGS)
add_executable(test_aero_thread test_aero_thread.cpp ${PROJECT_SOURCE_DIR}/cpp/model.cpp
  ${PROJECT_SOURCE_DIR}/cpp/integrator.cpp ${PROJECT_SOURCE_DIR}/cpp/bdf.cpp
  ${PROJECT_SOURCE_DIR}/cpp/history.cpp)
target_link_libraries(test_aero_thread PRIVATE symawe_core)
if(SYMAWE_HAS_THREAD_SANITIZER)
  target_compile_options(test_aero_thread PRIVATE -fsanitize=thread -g)
  target_link_options(test_aero_thread PRIVATE -fsanitize=thread)
endif()
add_test(NAME aero_thread COMMAND test_aero_thread ${v3} ${conditions})

# what a rate, a Jacobian and a step of the V3 cost; the memory they ask for is counted where the
# linker can wrap the allocator
add_executable(test_step_work test_step_work.cpp)
target_link_libraries(test_step_work PRIVATE symawe_core)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_compile_definitions(test_step_work PRIVATE COUNTS_ALLOCATIONS)
  target_link_options(test_step_work PRIVATE
    LINKER:--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=aligned_alloc,--wrap=posix_memalign)
endif()
add_test(NAME step_work COMMAND test_step_work ${v3} ${conditions})

# a kite on the laws of the example, flown as a program of a user's own does
set(symawe_casadi_DIR ${PROJECT_SOURCE_DIR}/cmake)
add_subdirectory(${PROJECT_SOURCE_DIR}/examples/own_laws own_laws)
add_executable(test_own_laws test_own_laws.cpp)
target_link_libraries(test_own_laws PRIVATE symawe_casadi own_laws)
add_test(NAME own_laws COMMAND test_own_laws ${v3} ${conditions})

# the example built as a user builds it, with the package that the library archive holds
add_test(NAME installed_package COMMAND ${CMAKE_COMMAND} -Dbuild=${PROJECT_BINARY_DIR}
  -Dexample=${PROJECT_SOURCE_DIR}/examples/own_laws -Dprefix=${CMAKE_CURRENT_BINARY_DIR}/installed
  -P ${CMAKE_CURRENT_SOURCE_DIR}/installed_package.cmake)
