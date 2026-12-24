# What the library is built with, each taken from the system where it is installed. CasADi only
# generates code: nothing of it is linked into the library.
include(FetchContent)

FetchContent_Declare(ryml
  URL https://github.com/biojppm/rapidyaml/releases/download/v0.10.0/rapidyaml-0.10.0-src.tgz
  URL_HASH SHA256=54eb1050789809a26c780f80857b7668a5b3123405d6514a65d733e4292c690b
  SYSTEM EXCLUDE_FROM_ALL FIND_PACKAGE_ARGS)
# only its headers are used, so its own build is left alone
FetchContent_Declare(Eigen3
  URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
  URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
  SOURCE_SUBDIR no_build SYSTEM FIND_PACKAGE_ARGS 3.4)
FetchContent_MakeAvailable(ryml Eigen3)
if(NOT TARGET Eigen3::Eigen)
  add_library(Eigen3::Eigen INTERFACE IMPORTED GLOBAL)
  target_include_directories(Eigen3::Eigen INTERFACE ${eigen3_SOURCE_DIR})
endif()

find_package(casadi 3.7 QUIET CONFIG)
if(NOT casadi_FOUND)
  set(wheel https://files.pythonhosted.org/packages)
  if(CMAKE_SYSTEM_NAME STREQUAL Linux AND CMAKE_SYSTEM_PROCESSOR STREQUAL x86_64)
    string(APPEND wheel /38/40/43316b36a96786a53c36c52f38eaf88bd5cadb3ce445b931d14cabbcab26)
    set(wheel_hash 118df1a9ae944a80989849ea5cfa76c20b28e95d6f568c9f989e8c16a66ab1db)
  elseif(CMAKE_SYSTEM_NAME STREQUAL Linux AND CMAKE_SYSTEM_PROCESSOR STREQUAL aarch64)
    string(APPEND wheel /05/3e/0fc39562e254e2d6e68e471287ebed5d3982f863851bcad87cb18627a291)
    set(wheel_hash 7fd78bd8285ad0e75c0fdb7d5c66407976dd5abceefaec03e7174cd504b48e0e)
  else()
    message(FATAL_ERROR "install CasADi's C++ library: none is downloaded for this system")
  endif()
  string(APPEND wheel /casadi-3.8.2-cp311-abi3-manylinux_2_28_${CMAKE_SYSTEM_PROCESSOR}.whl)
  FetchContent_Declare(casadi URL ${wheel} URL_HASH SHA256=${wheel_hash}
    DOWNLOAD_NAME casadi.zip SOURCE_SUBDIR no_build)
  FetchContent_MakeAvailable(casadi)
  find_package(casadi REQUIRED CONFIG
    PATHS ${casadi_SOURCE_DIR}/casadi/cmake NO_DEFAULT_PATH)
endif()
