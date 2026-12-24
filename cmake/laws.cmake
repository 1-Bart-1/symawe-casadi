# For a library of laws of one's own, built apart from this one: `add_compiled_kernels`, which
# compiles the kernels that a file defines, and the target `symawe_laws`, which lets what links
# it include `symawe_casadi.h` for the list of its laws. examples/own_laws uses both.
set(symawe_casadi_root ${CMAKE_CURRENT_LIST_DIR}/..)
if(NOT TARGET kernel_generator)
  set(VSM_KERNELS_ALONE ON)
  include(${symawe_casadi_root}/vsm/cmake/dependencies.cmake)
  include(${symawe_casadi_root}/vsm/cmake/kernels.cmake)
endif()
# kernels may use the physics of the library's own
target_include_directories(kernel_generator PUBLIC ${symawe_casadi_root}/kernels)

add_library(symawe_laws INTERFACE)
target_include_directories(symawe_laws INTERFACE
  ${symawe_casadi_root}/include ${symawe_casadi_root}/vsm/engine)
