# The package of the Vortex-Step-Method where it is installed: the target
# `vortex_step_method::vortex_step_method` is the library with its C++ and C headers. The networks
# of NeuralFoil are in the folder `vortex_step_method_NETWORKS`.
if(TARGET vortex_step_method::vortex_step_method) # part of this build
  return()
endif()
get_filename_component(vortex_step_method_NETWORKS ${CMAKE_CURRENT_LIST_DIR}/../neuralfoil ABSOLUTE)
get_filename_component(vortex_step_method_prefix ${CMAKE_CURRENT_LIST_DIR}/../../.. ABSOLUTE)
find_library(vortex_step_method_LIBRARY NO_DEFAULT_PATH REQUIRED PATHS
  ${vortex_step_method_prefix}/lib ${vortex_step_method_prefix}/bin
  NAMES vortex_step_method libvortex_step_method.dll)
add_library(vortex_step_method::vortex_step_method SHARED IMPORTED)
set_target_properties(vortex_step_method::vortex_step_method PROPERTIES
  IMPORTED_LOCATION ${vortex_step_method_LIBRARY}
  IMPORTED_IMPLIB ${vortex_step_method_LIBRARY} # MinGW links the library itself
  INTERFACE_COMPILE_FEATURES cxx_std_20
  INTERFACE_INCLUDE_DIRECTORIES ${vortex_step_method_prefix}/include)
