# The package of symawe_casadi, in a checkout as where it is installed. For a library of laws of
# one's own it has `add_compiled_kernels`, which compiles the kernels that a file defines, and
# the target `symawe_casadi::laws`, which lets what links it include `symawe_casadi.h` for the
# list of its laws; examples/own_laws uses both. For a program it has the library itself with its
# C++ and C headers, where that is installed, as `symawe_casadi::symawe_casadi`, and the folder of
# NeuralFoil's networks as `symawe_casadi_NETWORKS`; a program without laws of its own asks for no
# more by `find_package(symawe_casadi COMPONENTS library)`.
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
find_file(symawe_casadi_LIBRARY libsymawe_casadi${CMAKE_SHARED_LIBRARY_SUFFIX} NO_DEFAULT_PATH
  PATHS ${symawe_casadi_root} ${symawe_casadi_root}/../../lib ${symawe_casadi_root}/../../bin)
set(symawe_casadi_NETWORKS ${symawe_casadi_root}/neuralfoil)
if(symawe_casadi_LIBRARY AND NOT TARGET symawe_casadi::symawe_casadi)
  add_library(symawe_casadi::symawe_casadi SHARED IMPORTED)
  set_target_properties(symawe_casadi::symawe_casadi PROPERTIES
    IMPORTED_LOCATION ${symawe_casadi_LIBRARY}
    IMPORTED_IMPLIB ${symawe_casadi_LIBRARY} # MinGW links the library itself
    INTERFACE_COMPILE_FEATURES cxx_std_20
    INTERFACE_INCLUDE_DIRECTORIES ${symawe_casadi_INCLUDE_DIR})
endif()
if(symawe_casadi_FIND_COMPONENTS STREQUAL "library")
  if(NOT TARGET symawe_casadi::symawe_casadi)
    set(symawe_casadi_FOUND OFF)
  endif()
  return()
endif()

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
