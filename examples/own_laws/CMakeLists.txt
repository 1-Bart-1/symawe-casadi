# A library of laws of one's own. Copy the folder, point SYMAWE_CASADI at a checkout of
# symawe_casadi, and build:
#
#     cmake -S . -B build -DSYMAWE_CASADI=<checkout> && cmake --build build
cmake_minimum_required(VERSION 3.24)
project(own_laws LANGUAGES C CXX)

set(SYMAWE_CASADI ${CMAKE_CURRENT_SOURCE_DIR}/../.. CACHE PATH "A checkout of symawe_casadi")
include(${SYMAWE_CASADI}/cmake/laws.cmake)

add_library(own_laws SHARED laws.c)
add_compiled_kernels(own_laws winch_laws.cpp line_laws.cpp tube_laws.cpp aero_laws.cpp)
target_link_libraries(own_laws PRIVATE symawe_laws)
