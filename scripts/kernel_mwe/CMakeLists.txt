add_library(chain_kernels STATIC)
target_link_libraries(chain_kernels PUBLIC symawe_core)
add_compiled_kernels(chain_kernels link.cpp)

add_executable(chain chain.cpp)
target_link_libraries(chain PRIVATE chain_kernels)
