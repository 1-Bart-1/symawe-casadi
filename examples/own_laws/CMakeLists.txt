# A library of laws of one's own. Copy the folder and build it with the package of symawe_casadi
# that is installed, the folder that `cmake_dir()` of the Python or Julia package names or the
# `cmake` folder of a checkout:
#
#     cmake -S . -B build -Dsymawe_casadi_DIR=<folder> && cmake --build build
cmake_minimum_required(VERSION 3.24)
project(own_laws LANGUAGES C CXX)

find_package(symawe_casadi REQUIRED)

add_library(own_laws SHARED laws.c)
add_compiled_kernels(own_laws winch_laws.cpp line_laws.cpp tube_laws.cpp aero_laws.cpp)
target_link_libraries(own_laws PRIVATE symawe_casadi::laws)
