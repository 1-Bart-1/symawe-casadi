# A program on the Vortex-Step-Method. Copy the folder and build it with the library that is
# installed, of which `share/vortex_step_method/cmake` is a folder:
#
#     cmake -S . -B build -DCMAKE_PREFIX_PATH=<where it is installed> && cmake --build build
cmake_minimum_required(VERSION 3.24)
project(wing LANGUAGES CXX)

find_package(vortex_step_method REQUIRED)

add_executable(wing wing.cpp)
target_link_libraries(wing PRIVATE vortex_step_method::vortex_step_method)
