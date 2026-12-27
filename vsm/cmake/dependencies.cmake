# What the library is built with, each taken from the system where it is installed. CasADi only
# generates code: nothing of it is linked into the library.
include(FetchContent)
# a project that includes this one uses them too
set(CMAKE_FIND_PACKAGE_TARGETS_GLOBAL ON)

# only its headers are used, so its own build is left alone; kernels alone do without it
if(NOT VSM_KERNELS_ALONE)
  FetchContent_Declare(Eigen3
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
    SOURCE_SUBDIR no_build SYSTEM FIND_PACKAGE_ARGS 3.4)
  FetchContent_MakeAvailable(Eigen3)
  if(NOT TARGET Eigen3::Eigen)
    add_library(Eigen3::Eigen INTERFACE IMPORTED GLOBAL)
    target_include_directories(Eigen3::Eigen INTERFACE ${eigen3_SOURCE_DIR})
  endif()
endif()

if(VSM_KERNEL_SOURCES)
  return()
endif()
find_package(casadi 3.7 QUIET CONFIG)
if(NOT casadi_FOUND)
  set(system ${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR})
  if(system STREQUAL Linux-x86_64)
    set(wheel 38/40/43316b36a96786a53c36c52f38eaf88bd5cadb3ce445b931d14cabbcab26)
    string(APPEND wheel /casadi-3.8.2-cp311-abi3-manylinux_2_28_x86_64.whl)
    set(wheel_hash 118df1a9ae944a80989849ea5cfa76c20b28e95d6f568c9f989e8c16a66ab1db)
  elseif(system STREQUAL Linux-aarch64)
    set(wheel 05/3e/0fc39562e254e2d6e68e471287ebed5d3982f863851bcad87cb18627a291)
    string(APPEND wheel /casadi-3.8.2-cp311-abi3-manylinux_2_28_aarch64.whl)
    set(wheel_hash 7fd78bd8285ad0e75c0fdb7d5c66407976dd5abceefaec03e7174cd504b48e0e)
  elseif(system STREQUAL Darwin-arm64)
    set(wheel df/e3/620f1c4159119fba62ddb49c5a214450ad9d4b5a3ef45959a0cb3768180e)
    string(APPEND wheel /casadi-3.8.2-cp311-abi3-macosx_11_0_arm64.whl)
    set(wheel_hash 7bd66af729e7984789142888607acfbdc1fe12f034a46b249faee3cffe759c1d)
  elseif(system STREQUAL Darwin-x86_64)
    set(wheel e3/07/ccd0be6e2f5849e7943f71006006bbcba383460adc72e120c293a7c14c75)
    string(APPEND wheel /casadi-3.8.2-cp311-abi3-macosx_11_0_x86_64.macosx_11_0_intel.whl)
    set(wheel_hash cb55c3fd2a0bf3289f71e26e967448a0e5941d732a2d86d964533876767b56d5)
  elseif(system STREQUAL Windows-AMD64) # built with MinGW, so for GCC alone
    set(wheel 47/0a/6acf4ff5ee0039db2a5d69200937ce0500a5fafc94f5c220e8b20b1fd840)
    string(APPEND wheel /casadi-3.8.2-cp311-abi3-win_amd64.whl)
    set(wheel_hash 337365cf40448d368d12cf0b6561604274f8d2a979ef7c0b672086d64188c221)
  else()
    message(FATAL_ERROR "install CasADi's C++ library: none is downloaded for ${system}")
  endif()
  set(wheel https://files.pythonhosted.org/packages/${wheel})
  FetchContent_Declare(casadi URL ${wheel} URL_HASH SHA256=${wheel_hash}
    DOWNLOAD_NAME casadi.zip SOURCE_SUBDIR no_build)
  FetchContent_MakeAvailable(casadi)
  find_package(casadi REQUIRED CONFIG
    PATHS ${casadi_SOURCE_DIR}/casadi/cmake NO_DEFAULT_PATH)
endif()
