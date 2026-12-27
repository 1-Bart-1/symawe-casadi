# A program that flies a kite. Copy the folder and build it with the library that is installed,
# of which `share/symawe_casadi/cmake` is a folder:
#
#     cmake -S . -B build -DCMAKE_PREFIX_PATH=<where it is installed> && cmake --build build
cmake_minimum_required(VERSION 3.24)
project(fly_kite LANGUAGES CXX)

find_package(symawe_casadi REQUIRED COMPONENTS library)

add_executable(fly_kite fly_kite.cpp)
target_link_libraries(fly_kite PRIVATE symawe_casadi::symawe_casadi)
