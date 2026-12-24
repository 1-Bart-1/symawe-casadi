set(kernels ${PROJECT_SOURCE_DIR}/kernels)
set(example ${PROJECT_SOURCE_DIR}/scripts/kernel_mwe)
add_executable(test_equations test_equations.cpp ${PROJECT_SOURCE_DIR}/vsm/engine/kernel.cpp ${kernels}/lines.cpp
  ${kernels}/wing.cpp ${kernels}/bodies.cpp ${example}/link.cpp)
target_include_directories(test_equations PRIVATE ${kernels} ${PROJECT_SOURCE_DIR}/vsm/engine ${example})
target_link_libraries(test_equations PRIVATE chain_kernels casadi::casadi)

set(v3 ${PROJECT_SOURCE_DIR}/tests/data/v3)
set(conditions ${CMAKE_CURRENT_BINARY_DIR}/v3_conditions.json)
execute_process(COMMAND gzip -dc ${v3}/v3_conditions.json.gz OUTPUT_FILE ${conditions}
  COMMAND_ERROR_IS_FATAL ANY)
add_test(NAME equations COMMAND test_equations ${v3} ${conditions}
                          ${PROJECT_SOURCE_DIR}/vsm/data/neuralfoil)
