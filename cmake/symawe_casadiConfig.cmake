# The package of symawe_casadi, in a checkout as where it is installed. For a library of laws of
# one's own it has `add_compiled_kernels`, which compiles the kernels that a file defines, and
# the target `symawe_casadi::laws`, which lets what links it include `symawe_casadi.h` for the
# list of its laws; examples/own_laws uses both. For a program it has the library itself, where
# that is installed, as `symawe_casadi::symawe_casadi`.
get_filename_component(symawe_casadi_root ${CMAKE_CURRENT_LIST_DIR}/.. ABSOLUTE)
set(symawe_casadi_engine ${symawe_casadi_root}/engine)
set(symawe_casadi_cmake ${CMAKE_CURRENT_LIST_DIR})
if(EXISTS ${symawe_casadi_root}/vsm/engine) # a checkout
  set(symawe_casadi_engine ${symawe_casadi_root}/vsm/engine)
  set(symawe_casadi_cmake ${symawe_casadi_root}/vsm/cmake)
endif()
# beside the package in a wheel, under the prefix of an archive
find_path(symawe_casadi_INCLUDE_DIR symawe_casadi.h REQUIRED NO_DEFAULT_PATH
  PATHS ${symawe_casadi_root}/include ${symawe_casadi_root}/../../include)
find_library(symawe_casadi_LIBRARY symawe_casadi NO_DEFAULT_PATH
  PATHS ${symawe_casadi_root} ${symawe_casadi_root}/../../lib)

if(NOT TARGET kernel_generator)
  set(VSM_KERNELS_ALONE ON)
  include(${symawe_casadi_cmake}/dependencies.cmake)
  include(${symawe_casadi_cmake}/kernels.cmake)
endif()
# kernels may use the physics of the library's own
target_include_directories(kernel_generator PUBLIC ${symawe_casadi_root}/kernels)

if(NOT TARGET symawe_casadi::laws)
  add_library(symawe_casadi::laws INTERFACE IMPORTED)
  target_include_directories(symawe_casadi::laws INTERFACE
    ${symawe_casadi_INCLUDE_DIR} ${symawe_casadi_engine})
endif()
if(symawe_casadi_LIBRARY AND NOT TARGET symawe_casadi::symawe_casadi)
  add_library(symawe_casadi::symawe_casadi SHARED IMPORTED)
  set_target_properties(symawe_casadi::symawe_casadi PROPERTIES
    IMPORTED_LOCATION ${symawe_casadi_LIBRARY}
    INTERFACE_INCLUDE_DIRECTORIES ${symawe_casadi_INCLUDE_DIR})
endif()
